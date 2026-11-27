shader_type spatial;
render_mode diffuse_burley;

// Layered PBR ground (docs/01_milestones/01_ENVIRONMENT_ART.md, phases 2-5), darkened by fog of war.
// Layers (array slices): 0 grass, 1 meadow grass, 2 stubble field, 3 forest floor, 4 dirt road,
//                        5 bare earth/mud, 6 rock, 7 riverbed, 8 cobbles.
// Slices 0-7 (except 4) are weighted by the splat maps (SimWorld.get_splat_images); roads and cobbles by
// the road field (SimWorld.get_road_image). Texture arrays: tools/build_environment_textures.sh.

#define LAYERS 9

uniform sampler2D splat0 : filter_linear, repeat_disable;  // layers 0..3
uniform sampler2D splat1 : filter_linear, repeat_disable;  // layers 4..7
uniform sampler2DArray albedo_height : source_color, filter_linear_mipmap_anisotropic, repeat_enable;  // RGB albedo, A height
uniform sampler2DArray normal_rough_ao : filter_linear_mipmap_anisotropic, repeat_enable;  // RG normal (GL), B rough, A AO
uniform sampler2D road_tex : filter_linear, repeat_disable;  // R distance to centreline (m), G half width, B village
uniform sampler2D scar_tex : filter_linear, repeat_disable;  // R churned earth, G scorch, B tracks (scar_map.gd)
uniform sampler2D fog_tex : filter_linear, repeat_disable;
uniform vec2 world_size = vec2(320.0, 320.0);
uniform float water_level = 0.0;

// Per layer: metres per texture repeat, and a linear albedo multiplier that evens out the source scans.
// (Constants: Godot does not allow default values on uniform arrays.)
const float tile_m[LAYERS] = {3.2, 3.6, 3.0, 3.0, 3.0, 3.0, 5.0, 2.0, 1.6};
const vec3 tint[LAYERS] = {
	vec3(0.95, 1.0, 0.92), vec3(1.25, 1.1, 0.8), vec3(1.05, 0.8, 0.72), vec3(0.82, 0.80, 0.76),
	vec3(0.68, 0.66, 0.64), vec3(0.62, 0.60, 0.58), vec3(1.0), vec3(0.62, 0.62, 0.62), vec3(0.34, 0.32, 0.29)
};
const int GRASS = 0;
const int MEADOW = 1;
const int FIELD = 2;
const int ROAD = 4;
const int EARTH = 5;
const int COBBLE = 8;
uniform float height_contrast : hint_range(0.0, 1.0) = 0.5;  // how far a layer's high spots push into its neighbours
uniform float blend_sharpness : hint_range(0.01, 0.5) = 0.12;
uniform float normal_strength : hint_range(0.0, 2.0) = 1.0;
uniform float macro_strength : hint_range(0.0, 1.0) = 0.35;
// Beyond this range each layer fades toward its average colour, which hides tiling at overview zoom.
uniform vec2 far_fade_m = vec2(70.0, 220.0);
uniform float furrow_period_m = 0.8;
// Dirt road cross-section: two wheel ruts (gauge = distance between them), a crown, a grass centre strip.
uniform float rut_gauge_m = 1.7;
uniform float rut_width_m = 0.2;
uniform float rut_depth_m = 0.1;

varying vec3 world_pos;
varying vec3 world_normal;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}

// Texture coordinates for layer i with its two anti-tiling offsets and their cross-fade weight.
// k: the per-pixel anti-tiling noise (0..8); each layer gets its own offsets from it.
void layer_uv(int i, vec2 xz, float k, out vec2 uv, out vec2 offa, out vec2 offb, out float t) {
	uv = xz / tile_m[i];
	float ia = floor(k) + float(i) * 17.0;
	float fade = smoothstep(0.4, 0.6, fract(k));
	bool only_b = fade >= 0.999;  // past the band: copy B alone, as a single fetch
	offa = sin(vec2(3.0, 7.0) * (only_b ? ia + 1.0 : ia)) * 7.31;
	offb = sin(vec2(3.0, 7.0) * (ia + 1.0)) * 7.31;
	t = only_b ? 0.0 : fade;
	if (i == COBBLE) {  // a regular sett pattern: blending offset copies would double the joints
		offa = vec2(0.0);
		t = 0.0;
	}
}

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	world_normal = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	vec2 xz = world_pos.xz;
	float far = smoothstep(far_fade_m.x, far_fade_m.y, length(world_pos - CAMERA_POSITION_WORLD)) * 0.75;
	// Field rows: straight within a ~56 m plot, each plot ploughed along or across a slowly turning
	// base direction, so plot seams read as field boundaries. Rows fade out before they would alias.
	vec2 plot = floor(xz / 56.0 + (vec2(noise(xz * 0.03), noise(xz * 0.03 + 9.1)) - 0.5) * 0.5);
	float row_angle = noise(plot * 0.31) * 1.2 + step(0.5, hash(plot)) * 1.5708;
	vec2 row_dir = vec2(cos(row_angle), sin(row_angle));
	float row_phase = dot(xz, row_dir) * 6.2832 / furrow_period_m;
	float row_amp = 1.0 - smoothstep(0.4, 1.2, fwidth(row_phase));
	// Splat weights. A little noise on the lookup keeps the 0.5 m splat texels from showing.
	vec2 suv = (xz + (vec2(noise(xz * 1.3), noise(xz * 1.3 + 31.7)) - 0.5) * 0.6) / world_size;
	vec4 s0 = texture(splat0, suv);
	vec4 s1 = texture(splat1, suv);
	float w[LAYERS] = {s0.r, s0.g, s0.b, s0.a, 0.0, s1.g, s1.b, s1.a, 0.0};
	// Building contact (phase 4, splat1.r): trodden dirt and a contact shadow along the walls.
	float contact = s1.r;
	float trodden = contact * smoothstep(0.45, 0.75, noise(xz * 1.4 + 8.0) * 0.6 + contact * 0.4) * 0.5;
	for (int i = 0; i < 8; i++) {
		w[i] *= 1.0 - trodden;
	}
	w[EARTH] += trodden;
	vec2 dxz = dFdx(xz);  // derivatives in uniform control flow; uv = xz / tile, so scale per layer
	vec2 dyz = dFdy(xz);
	float px_m = max(length(dxz), length(dyz));  // metres per pixel

	// Roads (phase 3): an analytic cross-section from the distance to the centreline, so edges are
	// straight and smooth regardless of the 2 m cells. Only evaluated near a road.
	vec3 rf = texture(road_tex, xz / world_size).rgb;
	float rut = 0.0;
	float puddle = 0.0;
	vec2 road_slope = vec2(0.0);  // d(height)/d(x, z) of the road profile, for the normal
	if (rf.r < rf.g + 2.5) {
		float rd = rf.r;
		float hw = rf.g;
		float edge_n = (noise(xz * 0.8) - 0.5) * 0.6 + (noise(xz * 3.1) - 0.5) * 0.25;  // ragged edge
		float road = 1.0 - smoothstep(hw - 0.6, hw + 0.2, rd + edge_n);
		road *= smoothstep(water_level - 0.15, water_level + 0.2, world_pos.y);  // ends at the river (decks are props)
		float cobble = smoothstep(0.35, 0.65, rf.b + (noise(xz * 0.4) - 0.5) * 0.3);
		float dirt = road * (1.0 - cobble);
		// Wheel ruts at +-gauge/2, wandering a little; deeper on some stretches than others.
		float s = (rd - rut_gauge_m * 0.5 + (noise(xz * 0.15) - 0.5) * 0.3) / rut_width_m;
		float rut_k = (0.7 + 0.3 * noise(xz * 0.09 + 5.3)) * dirt;
		rut = exp(-s * s) * rut_k;
		// Grass strip between the ruts, on some stretches only.
		float strip = (1.0 - smoothstep(0.12, 0.45, rd + (noise(xz * 1.7) - 0.5) * 0.3))
				* smoothstep(0.4, 0.65, noise(xz * 0.07 + 2.1)) * dirt;
		// Trampled verge just outside the edge: dry, worn grass with patches of bare earth.
		float verge = (1.0 - smoothstep(hw - 0.2, hw + 1.1, rd + edge_n * 1.5)) * (1.0 - road) * 0.8;
		float bare = smoothstep(0.5, 0.75, noise(xz * 0.9 + 3.7)) * 0.6;
		puddle = rut * smoothstep(0.62, 0.72, noise(xz * 0.3 + 17.0));

		for (int i = 0; i < 8; i++) {
			w[i] *= (1.0 - road) * (1.0 - verge);
		}
		w[MEADOW] += verge * (1.0 - bare);
		w[EARTH] += verge * bare;
		w[ROAD] = dirt * (1.0 - strip);
		w[GRASS] += strip;
		w[COBBLE] = road * cobble;

		// Profile slope: ruts are troughs, cobbled streets have a crown. Gradient of rd by central differences
		// (textureLod: no derivatives in this branch). Faded once a rut is narrower than ~2 px.
		float e = 0.25;
		vec2 g = vec2(
				textureLod(road_tex, (xz + vec2(e, 0.0)) / world_size, 0.0).r - textureLod(road_tex, (xz - vec2(e, 0.0)) / world_size, 0.0).r,
				textureLod(road_tex, (xz + vec2(0.0, e)) / world_size, 0.0).r - textureLod(road_tex, (xz - vec2(0.0, e)) / world_size, 0.0).r) / (2.0 * e);
		float dp_dd = rut_depth_m * 2.0 * s / rut_width_m * exp(-s * s) * rut_k   // d/dd of -depth*exp(-s^2)
				- 0.06 * rd / (hw * hw) * road * cobble;                         // crown: -0.03*(rd/hw)^2
		road_slope = g * dp_dd * (1.0 - smoothstep(0.08, 0.2, px_m));
	}

	// Battle scars (phase 5): craters and tracks turn the ground to churned mud; scorch darkens it.
	vec3 scar = clamp(texture(scar_tex, xz / world_size).rgb, 0.0, 1.0);
	float mud = clamp(scar.r * 1.3 + scar.b * 0.9, 0.0, 1.0);
	if (mud > 0.004) {
		for (int i = 0; i < LAYERS; i++) {
			w[i] *= 1.0 - mud;
		}
		w[EARTH] += mud;
		// Crater bowls: the churn amount doubles as depth, so its gradient tilts the normal.
		float e = 0.3;
		vec2 gc = vec2(
				textureLod(scar_tex, (xz + vec2(e, 0.0)) / world_size, 0.0).r - textureLod(scar_tex, (xz - vec2(e, 0.0)) / world_size, 0.0).r,
				textureLod(scar_tex, (xz + vec2(0.0, e)) / world_size, 0.0).r - textureLod(scar_tex, (xz - vec2(0.0, e)) / world_size, 0.0).r) / (2.0 * e);
		road_slope += -gc * 0.6;
	}

	// Pass 1: albedo + height of each layer present, for the height blend.
	// Anti-tiling: two copies with different random offsets, cross-faded along narrow bands of a
	// low-frequency noise field, so no 3 m repeat survives at any zoom (second fetch only in the bands).
	float tile_k = noise(xz * 0.045) * 8.0;
	vec4 alb[LAYERS];
	float score[LAYERS];
	float best = 0.0;
	for (int i = 0; i < LAYERS; i++) {
		score[i] = -1.0;
		if (w[i] < 0.02) {
			continue;
		}
		vec2 uv, offa, offb;
		float t;
		layer_uv(i, xz, tile_k, uv, offa, offb, t);
		vec2 ddx = dxz / tile_m[i];
		vec2 ddy = dyz / tile_m[i];
		vec4 a = textureGrad(albedo_height, vec3(uv + offa, float(i)), ddx, ddy);
		if (t > 0.0) {
			a = mix(a, textureGrad(albedo_height, vec3(uv + offb, float(i)), ddx, ddy), t);
		}
		if (far > 0.0) {
			a.rgb = mix(a.rgb, textureLod(albedo_height, vec3(uv, float(i)), 12.0).rgb, far);
		}
		if (i == FIELD) {
			// Furrows: alternating ridges and shadowed troughs.
			float r = sin(row_phase) * row_amp;
			a.rgb *= 1.0 + 0.1 * r;
			a.a = mix(a.a, r * 0.5 + 0.5, 0.6);
		}
		if (i == ROAD) {
			// Ruts: darker, compacted, and low, so verge grass does not grow into them.
			a.rgb *= 1.0 - 0.15 * rut;
			a.a = mix(a.a, 0.0, rut * 0.7);
		}
		alb[i] = a;
		// Height blend: a layer's high spots (stones, grass tufts) win near transitions.
		score[i] = w[i] + a.a * height_contrast * min(w[i] * 3.0, 1.0);
		best = max(best, score[i]);
	}
	// Pass 2: blend, fetching normal/roughness/AO only for the layers that survived the height blend.
	float cut = best - blend_sharpness;
	vec3 albedo = vec3(0.0);
	vec4 nr = vec4(0.0);
	float total = 0.0;
	for (int i = 0; i < LAYERS; i++) {
		float b = max(score[i] - cut, 0.0);
		if (b <= 0.0) {
			continue;
		}
		vec2 uv, offa, offb;
		float t;
		layer_uv(i, xz, tile_k, uv, offa, offb, t);
		vec2 ddx = dxz / tile_m[i];
		vec2 ddy = dyz / tile_m[i];
		vec4 n = textureGrad(normal_rough_ao, vec3(uv + offa, float(i)), ddx, ddy);
		if (t > 0.0) {
			n = mix(n, textureGrad(normal_rough_ao, vec3(uv + offb, float(i)), ddx, ddy), t);
		}
		if (i == FIELD) {
			// Tangent space is x = +X, y = -Z, so a world slope (dh/dx, dh/dz) tilts the normal by (-dh/dx, +dh/dz).
			vec2 tilt = row_dir * vec2(-1.0, 1.0) * cos(row_phase) * row_amp * 0.2;
			n.rg = clamp(n.rg + tilt * 0.5, 0.0, 1.0);
		}
		albedo += alb[i].rgb * tint[i] * b;
		nr += n * b;
		total += b;
	}
	albedo /= total;
	nr /= total;

	// Macro variation (tens of metres): brightness and a slight dry/lush hue drift.
	float m = noise(xz * 0.021) * 0.65 + noise(xz * 0.083) * 0.35;
	albedo *= 1.0 + (m - 0.5) * macro_strength;
	albedo = mix(albedo, albedo * vec3(1.06, 1.0, 0.86), smoothstep(0.45, 0.8, m) * macro_strength);

	// Wet ground near the waterline: darker and glossier.
	float wet = 1.0 - smoothstep(water_level + 0.05, water_level + 0.7, world_pos.y);
	albedo *= mix(1.0, 0.55, wet);
	float rough = mix(nr.b, 0.3, wet * 0.8);
	// Scars: churned mud is darker and wetter, tracks compacted, scorch black.
	float luma = dot(albedo, vec3(0.3, 0.55, 0.15));
	albedo = mix(albedo, luma * vec3(1.0, 0.88, 0.74), mud * 0.6);   // churned soil: grey-brown, not rust
	albedo *= mix(1.0, 0.6, mud) * (1.0 - 0.25 * scar.b) * mix(1.0, 0.12, scar.g * 0.9);
	rough = mix(rough, 0.55, mud * 0.6);
	rough = mix(rough, 1.0, scar.g);
	// Road profile and puddles in the ruts (flat, dark, glossy: they reflect the sky).
	nr.rg = clamp(nr.rg + vec2(-road_slope.x, road_slope.y) * 0.5, 0.0, 1.0);
	nr.rg = mix(nr.rg, vec2(0.5), puddle);
	albedo *= mix(1.0, 0.55, puddle);
	rough = mix(rough, 0.05, puddle);

	// World-space normal mapping (terrain UVs are world XZ, so no mesh tangents are needed).
	vec2 nxy = (nr.rg * 2.0 - 1.0) * normal_strength;
	vec3 nts = normalize(vec3(nxy, sqrt(max(1.0 - dot(nxy, nxy), 0.0))));
	vec3 N = normalize(world_normal);
	vec3 T = normalize(vec3(1.0, 0.0, 0.0) - N * N.x);
	vec3 B = cross(N, T);  // image "up" (GL green) = -Z
	vec3 nw = normalize(T * nts.x + B * nts.y + N * nts.z);
	NORMAL = normalize((VIEW_MATRIX * vec4(nw, 0.0)).xyz);

	float fog = texture(fog_tex, xz / world_size).r;
	ALBEDO = albedo * mix(0.07, 1.0, fog);
	ROUGHNESS = rough;
	AO = nr.a * (1.0 - 0.5 * contact * contact);
	SPECULAR = 0.35;
}
