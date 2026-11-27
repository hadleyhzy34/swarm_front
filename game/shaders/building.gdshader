shader_type spatial;
render_mode diffuse_burley;

// Village buildings and bridges (docs/01_milestones/01_ENVIRONMENT_ART.md, phase 4), darkened by fog of war.
// Meshes are unit-sized kit pieces built by static_world.gd and scaled per instance; everything that must
// keep its real size (texture density, windows, plinth, weathering) is computed here in metres.
//
// Each building's look (materials, colours, windows, weathering: building_looks.gd) is one row of look_tex;
// INSTANCE_CUSTOM.w is that row.
// part 0 walls   : INSTANCE_CUSTOM = (size x, mesh height incl. sink, size z, look row)
// part 1 roof    : INSTANCE_CUSTOM = (length along ridge, roof height, span, look row); UV.x = face tag
// part 2 chimney : INSTANCE_CUSTOM = (size x, height, size z, look row)
// part 3 bridge  : plain mesh in metres; UV.x = material slice, UV.y = baked AO
// Instance COLOR (parts 0-2): r = damage 0..1 (ready for a sim damage state), g = wall height / 20.
// Colour constants are linear (an sRGB 0.5 grey is 0.21 here).

uniform int part = 0;
uniform sampler2DArray albedo_height : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2DArray normal_rough_ao : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D fog_tex : filter_linear, repeat_disable;
uniform vec2 world_size = vec2(320.0, 320.0);
uniform float base_sink = 1.2;   // walls start this far below the lowest footprint corner (slopes)
uniform float water_level = 0.0;
uniform sampler2D look_tex : filter_nearest;   // BuildingLooks.pack(): 7 texels per building

const int PLASTER = 0;
const int BRICK = 1;
const int STONE = 2;
const int CLAY = 3;
const int SLATE = 4;
const int WOOD = 5;
const float tile_m[6] = {2.5, 1.3, 2.0, 3.0, 2.5, 1.0};

// Roof face tags (UV.x of the roof meshes).
const float TAG_ROOF = 0.0;
const float TAG_TRIM = 1.0;
const float TAG_GABLE = 2.0;

varying vec3 world_pos;
varying vec3 lp;          // position in the piece's local frame, metres
varying flat vec3 ln;     // face normal in that metric frame
varying flat vec3 lt;     // face tangent (image right) in that frame; image up = cross(ln, lt)
varying flat vec4 info;
varying flat vec4 icol;
varying flat float tag;
varying flat float look_row;  // this building's row in look_tex (see building_looks.gd)
varying vec3 wt;          // world tangent frame
varying vec3 wb;
varying vec3 wn;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}
float fbm(vec2 p) { return noise(p) * 0.55 + noise(p * 2.13 + 7.7) * 0.3 + noise(p * 4.7 + 3.1) * 0.15; }

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	vec3 scale = vec3(1.0);
	tag = 0.0;
	look_row = 0.0;
	if (part == 3) {
		info = vec4(0.0);
		icol = vec4(0.0);
		tag = UV.x;
	} else {
		info = INSTANCE_CUSTOM;
		icol = COLOR;
		scale = info.xyz;
		tag = UV.x;
		look_row = info.w;
	}
	lp = VERTEX * scale;
	if (part == 0) {
		lp.y -= base_sink;
	}
	vec3 n = normalize(NORMAL / scale);
	// Tangent frame in metres: walls and other vertical faces get image-up = world up; sloped faces
	// get image-up = up the slope; flat tops run their texture rows across the local x axis.
	vec3 t;
	if (abs(n.y) > 0.97) {
		t = n.y > 0.0 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 0.0, -1.0);
	} else {
		t = normalize(vec3(n.z, 0.0, -n.x));
	}
	ln = n;
	lt = t;
	mat3 rot = mat3(normalize(MODEL_MATRIX[0].xyz), normalize(MODEL_MATRIX[1].xyz), normalize(MODEL_MATRIX[2].xyz));
	wn = rot * n;
	wt = rot * t;
	wb = cross(wn, wt);
}

struct Surf {
	vec3 albedo;
	vec3 nts;     // tangent-space normal (x right, y up, z out)
	float rough;
	float ao;
	float spec;
};

Surf sample_mat(int slice, vec2 uv_m, vec2 dx, vec2 dy) {
	float k = 1.0 / tile_m[slice];
	vec3 c = vec3(uv_m * k, float(slice));
	vec4 a = textureGrad(albedo_height, c, dx * k, dy * k);
	vec4 n = textureGrad(normal_rough_ao, c, dx * k, dy * k);
	Surf s;
	s.albedo = a.rgb;
	vec2 nxy = n.rg * 2.0 - 1.0;
	s.nts = vec3(nxy, sqrt(max(1.0 - dot(nxy, nxy), 0.0)));
	s.rough = n.b;
	s.ao = n.a;
	s.spec = 0.4;
	return s;
}

Surf mix_surf(Surf a, Surf b, float t) {
	Surf r;
	r.albedo = mix(a.albedo, b.albedo, t);
	r.nts = normalize(mix(a.nts, b.nts, t));
	r.rough = mix(a.rough, b.rough, t);
	r.ao = mix(a.ao, b.ao, t);
	r.spec = mix(a.spec, b.spec, t);
	return r;
}

// A building's look, unpacked from look_tex (building_looks.gd::pack).
struct Look {
	vec4 wall;     // colour (linear multiplier), material slice
	vec4 roof;     // colour, slice
	vec4 shutter;  // colour, has shutters
	vec4 frame;    // window frame colour, plaster loss 0..1
	vec4 door;     // colour, kind (0 house, 1 barn, 2 church)
	vec4 win;      // column spacing, storey height, window width, window height (metres)
	vec4 wear;     // grime, moss, noise seed, -
};

// Façade: wall material plus procedural windows, door, shutters, plinth and weathering.
// u: metres along the façade from its left edge; v: metres above the lowest ground corner;
// L: façade length; H: wall height; front: the façade that gets the door; gable: attic triangle.
Surf facade(vec2 uvm, vec2 dx, vec2 dy, float u, float v, float L, float H, bool front, bool gable, Look lo, float damage) {
	float seed = lo.wear.z;
	int kind = int(lo.door.w + 0.5);
	int wall = int(lo.wall.w + 0.5);
	Surf brick = sample_mat(BRICK, uvm, dx, dy);
	Surf s;
	if (wall != PLASTER) {
		s = wall == BRICK ? brick : sample_mat(wall, uvm, dx, dy);
		s.albedo *= lo.wall.rgb * (wall == WOOD ? 1.8 : 1.0);   // the plank scan is dark: weathered boards are lighter
	} else {
		s = sample_mat(PLASTER, uvm, dx, dy);
		s.albedo *= lo.wall.rgb;
		// Plaster loss: at corners, near the ground, and in patches; how much is part of the look, plus damage.
		float edge = min(u, L - u);
		float loss_n = fbm(uvm * vec2(1.1, 0.9) + seed * 31.0);
		float loss = max(1.0 - smoothstep(0.05, 0.35, edge), 1.0 - smoothstep(0.6, 1.1, v)) * 0.35 + loss_n * 0.75;
		float thresh = 0.95 - lo.frame.w * 0.3 - damage * 0.35;
		float reveal = smoothstep(thresh, thresh + 0.03, loss);
		s = mix_surf(s, brick, reveal);
		s.albedo *= 1.0 - 0.15 * smoothstep(thresh - 0.06, thresh, loss) * (1.0 - reveal);  // dirty rim
	}

	// Stone plinth (higher under timber barns).
	float plinth_top = (wall == WOOD ? 0.8 : 0.55) + (noise(vec2(u * 3.0, seed)) - 0.5) * 0.04;
	if (v < plinth_top && !gable) {
		s = sample_mat(STONE, uvm, dx, dy);
		s.albedo *= vec3(0.75, 0.73, 0.70);
	}

	// Openings: storeys and window columns at the look's rhythm, fitted to this façade.
	float storeys = max(1.0, floor((H - 0.4) / lo.win.y));
	float storey_h = (H - 0.5) / storeys;
	float cols = max(1.0, floor(L / lo.win.x));
	float spacing = L / cols;
	float col = clamp(floor(u / spacing), 0.0, cols - 1.0);
	float du = u - (col + 0.5) * spacing;
	float si = floor((v - 0.5) / storey_h);
	float dv = v - 0.5 - si * storey_h;
	float win_w = lo.win.z;
	float win_h = min(lo.win.w, storey_h * (kind == 2 ? 0.62 : 0.5));
	float win_b = storey_h * (kind == 2 ? 0.22 : 0.33);
	bool in_storeys = !gable && v > 0.5 && si < storeys;
	float door_col = floor(fract(seed * 11.7) * cols);
	bool is_door = front && si < 0.5 && col == door_col && in_storeys;
	float door_hw = kind == 1 ? 1.4 : (kind == 2 ? 0.75 : 0.55);          // barns: big double doors
	float door_h = kind == 1 ? min(3.2, storey_h * 0.9) : (kind == 2 ? 2.8 : 2.1);
	bool arched = kind == 2;                                                // churches: round-headed openings
	bool round_window = false;
	if (gable) {
		// One small attic window centred in the gable (a round one on a church).
		in_storeys = kind != 1;
		du = u - L * 0.5;
		dv = v - H;
		win_w = 0.6;
		win_h = 0.75;
		win_b = 0.5;
		round_window = kind == 2;
	}
	vec3 frame_col = lo.frame.rgb;
	bool shutters = lo.shutter.w > 0.5 && !gable;
	float win_id = hash(vec2(col + seed * 13.0, si + (gable ? 7.0 : 0.0)));
	if (in_storeys) {
		float ow = is_door ? door_hw : win_w * 0.5;   // half width of the opening
		float ob = is_door ? 0.0 : win_b;             // bottom
		float ot = is_door ? door_h : win_b + win_h;  // top
		float ax = abs(du);
		bool inside = ax < ow && dv > ob && dv < ot;
		if (arched && dv > ot - ow) inside = inside && length(vec2(du, dv - (ot - ow))) < ow;
		if (round_window) inside = length(vec2(du, dv - ob - win_h * 0.5)) < win_h * 0.5;
		// Sill (windows) or step (door): light stone ledge just below the opening.
		if (!is_door && ax < ow + 0.07 && dv > ob - 0.07 && dv <= ob) {
			s.albedo = vec3(0.36, 0.34, 0.31) * (0.85 + 0.3 * noise(vec2(u * 9.0, v * 3.0)));
			s.nts = normalize(vec3(0.0, -0.5, 1.0));   // tilted down-out: catches light on its top edge
			s.rough = 0.8;
		}
		// Shutters, hinged open beside the window.
		bool closed = shutters && win_id < 0.18;
		if (shutters && !is_door && !closed && ax >= ow + 0.03 && ax < ow * 2.0 + 0.03 && dv > ob && dv < ot) {
			float planks = fract((ax - ow) / (ow + 0.0) * 4.0);
			s.albedo = lo.shutter.rgb * (0.85 + 0.15 * noise(vec2(u * 20.0, v * 2.0)));
			s.nts = normalize(vec3((planks - 0.5) * 0.3, 0.0, 1.0));
			s.rough = 0.7;
			s.ao *= 0.9;
		}
		if (inside) {
			float fw = 0.07;
			bool frame = ax > ow - fw || dv < ob + fw || dv > ot - fw;
			if (arched && dv > ot - ow) frame = length(vec2(du, dv - (ot - ow))) > ow - fw;
			if (round_window) frame = length(vec2(du, dv - ob - win_h * 0.5)) > win_h * 0.5 - fw;
			bool mullion = !is_door && (ax < 0.03 || abs(dv - (ob + win_h * 0.68)) < 0.03);
			// Recess: the frame sits 15 cm in, so the top and one side of the opening are in shadow.
			float rec = smoothstep(ot - 0.22, ot, dv) * 0.6 + (1.0 - smoothstep(0.0, 0.18, ow - du)) * 0.3;
			if (is_door) {
				float boards = fract((du + ow) * (kind == 1 ? 3.0 : 6.0));
				s.albedo = lo.door.rgb * (0.9 + 0.2 * noise(vec2(u * 30.0, v)));
				if (kind == 1 && abs(du) < 0.04) s.albedo *= 0.3;   // the gap between the two barn doors
				s.nts = normalize(vec3((boards - 0.5) * 0.25, 0.0, 1.0));
				s.rough = 0.75;
				s.spec = 0.3;
			} else if (closed) {
				float boards = fract((du + ow) * 6.0);
				s.albedo = lo.shutter.rgb * 0.9;
				s.nts = normalize(vec3((boards - 0.5) * 0.25, 0.0, 1.0));
				s.rough = 0.7;
			} else if (frame || mullion) {
				s.albedo = frame_col;
				s.nts = vec3(0.0, 0.0, 1.0);
				s.rough = 0.6;
			} else {
				// Glass: dark interior, a curtain in some windows, sky reflections (low roughness).
				bool broken = damage > 0.0 && win_id < damage * 0.9;
				float curtain = step(0.5, fract(win_id * 9.1)) * smoothstep(ot - win_h * 0.45, ot - win_h * 0.3, dv);
				s.albedo = mix(vec3(0.025, 0.03, 0.035), vec3(0.2, 0.15, 0.1), curtain * 0.6);
				s.nts = vec3(0.0, 0.0, 1.0);
				s.rough = broken ? 0.9 : 0.06;
				s.spec = broken ? 0.1 : 0.6;
				if (broken) s.albedo = vec3(0.01);
			}
			s.ao *= 1.0 - rec;
		}
	}

	// Weathering: splash-back grime at the base, rain streaks under the windows, shade under the eaves.
	float grime = (1.0 - smoothstep(0.0, 1.1, v + (noise(vec2(u * 2.0, 0.0)) - 0.5) * 0.4)) * 0.6 * lo.wear.x;
	s.albedo *= mix(vec3(1.0), vec3(0.45, 0.40, 0.32), grime);
	if (!gable && in_storeys && abs(du) < win_w * 0.5 + 0.05 && dv < win_b && !is_door) {
		float streak = noise(vec2(u * 18.0, v * 0.6)) * smoothstep(win_b - 1.2, win_b, dv);
		s.albedo *= 1.0 - 0.35 * streak * lo.wear.x;
	}
	if (!gable) {
		s.ao *= mix(1.0, 0.55, smoothstep(H - 0.7, H, v));
	}
	// Damage: soot spreading up from the windows and the roof line.
	if (damage > 0.0) {
		float soot = smoothstep(1.0 - damage, 1.0, fbm(vec2(u, v) * 0.45 + seed * 17.0) + smoothstep(H - 2.0, H, v) * 0.3);
		s.albedo *= mix(1.0, 0.18, soot);
	}
	return s;
}

void fragment() {
	float fog = texture(fog_tex, world_pos.xz / world_size).r;
	vec3 n = ln;
	vec3 t = lt;
	vec3 b = cross(n, t);
	vec2 uvm = vec2(dot(lp, t), -dot(lp, b));   // image up = b
	vec2 dx = dFdx(uvm);
	vec2 dy = dFdy(uvm);
	Look lo;
	if (part != 3) {
		int row = int(look_row + 0.5);
		lo = Look(texelFetch(look_tex, ivec2(0, row), 0), texelFetch(look_tex, ivec2(1, row), 0), texelFetch(look_tex, ivec2(2, row), 0),
				texelFetch(look_tex, ivec2(3, row), 0), texelFetch(look_tex, ivec2(4, row), 0), texelFetch(look_tex, ivec2(5, row), 0),
				texelFetch(look_tex, ivec2(6, row), 0));
	}
	float seed = lo.wear.z;
	float damage = icol.r;
	float H = icol.g * 20.0;
	Surf s;

	if (part == 0 || (part == 1 && tag > TAG_GABLE - 0.5)) {
		// Façade (walls, or a gable triangle in the roof frame where y = 0 is the wall top).
		bool gable = part == 1;
		float L = gable ? info.z : (abs(n.x) > 0.5 ? info.z : info.x);
		float u = dot(lp, t) + L * 0.5;
		float v = gable ? lp.y + H : lp.y;
		bool front = !gable && (fract(seed * 4.1) < 0.5 ? n.z > 0.5 : n.z < -0.5);
		vec2 fuv = vec2(u, -v);
		s = facade(fuv, dx, dy, u, v, L, gable ? H : info.y - base_sink, front, gable, lo, damage);
	} else if (part == 1 && tag < TAG_TRIM - 0.5) {
		// Roof tiles: rows along the eaves, moss near the eaves, streaks down the slope, darker ridge.
		s = sample_mat(int(lo.roof.w + 0.5), uvm, dx, dy);
		float rows = floor(uvm.y / 0.3);
		float tilev = hash(vec2(floor(uvm.x / 0.22), rows) + seed);
		s.albedo *= lo.roof.rgb;
		s.albedo *= 0.9 + 0.2 * tilev;
		float from_eave = lp.y + info.y * 0.15;   // metres above the eave line (eave is ~0.14 * height below 0)
		float moss = smoothstep(0.55, 0.85, fbm(uvm * 0.9 + seed * 9.0)) * (1.0 - smoothstep(0.0, 1.6, from_eave)) * lo.wear.y;
		s.albedo = mix(s.albedo, vec3(0.05, 0.07, 0.02), moss * 0.7);
		float streak = noise(vec2(uvm.x * 2.5, uvm.y * 0.15 + seed * 5.0));
		s.albedo *= 0.88 + 0.16 * streak;
		s.albedo *= mix(1.0, 0.75, smoothstep(info.y - 0.3, info.y - 0.1, lp.y));  // ridge tiles
		s.rough = mix(max(s.rough, 0.75), 0.95, moss);  // weathered tiles: no glossy sky sheen
		s.spec = 0.3;
		if (damage > 0.0) {
			float holes = smoothstep(1.0 - damage * 0.6, 1.02 - damage * 0.6, fbm(uvm * 0.35 + seed * 3.0));
			// Missing tiles: dark battens and the attic beneath.
			float batten = step(0.75, fract(uvm.y / 0.3));
			s.albedo = mix(s.albedo, mix(vec3(0.01), vec3(0.05, 0.03, 0.02), batten), holes);
			s.rough = mix(s.rough, 1.0, holes);
		}
	} else if (part == 1 || part == 2) {
		if (part == 2) {
			// Chimney: brick with a sooty top.
			s = sample_mat(BRICK, uvm, dx, dy);
			s.albedo *= mix(1.0, 0.25, smoothstep(info.y - 0.5, info.y, lp.y));
			if (n.y > 0.5) s.albedo = vec3(0.02);
		} else {
			// Fascia, barge boards and soffits: dark painted wood.
			s = sample_mat(WOOD, uvm, dx, dy);
			s.albedo *= vec3(0.7, 0.62, 0.55);
			s.ao *= n.y < -0.3 ? 0.55 : 1.0;
		}
	} else {
		// Bridge: material slice and baked AO per face; wet and green at the waterline.
		int slice = int(tag + 0.5);
		s = sample_mat(slice, uvm, dx, dy);
		s.albedo *= slice == WOOD ? vec3(0.85, 0.8, 0.75) : vec3(0.8, 0.78, 0.74);
		s.ao *= UV.y;
		if (n.y > 0.9) {
			// Deck: dust and mud carried on from the roads, heaviest in the wheel tracks.
			float dust = 0.35 + 0.4 * fbm(lp.xz * 0.8);
			s.albedo = mix(s.albedo, vec3(0.16, 0.12, 0.08), dust);
			s.rough = mix(s.rough, 0.95, dust);
		}
		float wl = world_pos.y - water_level;
		float wet = 1.0 - smoothstep(0.05, 0.45, wl);
		s.albedo *= mix(1.0, 0.55, wet);
		s.albedo = mix(s.albedo, vec3(0.03, 0.045, 0.015), (1.0 - smoothstep(0.0, 0.25, abs(wl - 0.08))) * 0.6);
		s.rough = mix(s.rough, 0.35, wet);
	}

	vec3 nw = normalize(normalize(wt) * s.nts.x + normalize(wb) * s.nts.y + normalize(wn) * s.nts.z);
	NORMAL = normalize((VIEW_MATRIX * vec4(nw, 0.0)).xyz);
	ALBEDO = s.albedo * mix(0.07, 1.0, fog);
	ROUGHNESS = s.rough;
	AO = s.ao;
	AO_LIGHT_AFFECT = 0.3;
	SPECULAR = s.spec;
}
