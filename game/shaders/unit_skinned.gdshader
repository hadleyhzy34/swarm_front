shader_type spatial;
render_mode diffuse_burley;

// GPU-skinned, per-instance-varied units for MultiMesh (see docs/02_tutorials/04_ADDING_A_UNIT.md).
//
// Mesh vertex data (written by tools/bake_unit.gd):
//   CUSTOM0 = 4 bone columns, CUSTOM1 = 4 weights,
//   CUSTOM2 = (part id, material class, texture layer or -1)
//   COLOR   = linear base-colour factor (rgb) + team tint strength (a); UV + TANGENT kept for textures
// Per instance (written by CrowdAnimator):
//   INSTANCE_CUSTOM.x/.y = frame position of current / previous clip (texture row + fraction)
//   INSTANCE_CUSTOM.z    = weight of the previous clip (crossfade)
//   INSTANCE_CUSTOM.w    = variant bits: 0..7 parts | 8..11 cloth tint | 12..15 wear | 19 team

uniform sampler2D anim_tex : filter_nearest, repeat_disable;
uniform sampler2DArray albedo_tex : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2DArray normal_tex : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform bool use_textures = false;
uniform float normal_strength = 0.6;
// Far LODs: strongest bone only, nearest frame, no crossfade, no normal map (~8x cheaper vertices).
uniform bool cheap_skinning = false;
uniform vec3 team_color_0 : source_color = vec3(0.32, 0.47, 0.82);
uniform vec3 team_color_1 : source_color = vec3(0.80, 0.30, 0.24);
uniform vec3 mud_color : source_color = vec3(0.30, 0.24, 0.17);
uniform vec3 dust_color : source_color = vec3(0.62, 0.57, 0.47);
uniform float variation_enabled = 1.0;  // 0 = every instance looks identical (comparison toggle)

varying vec3 v_rest_pos;      // un-animated object position: mud/fabric patterns stick to the body
varying vec3 v_world_normal;
varying flat uint v_bits;
varying float v_class;
varying float v_layer;

// --- skinning -----------------------------------------------------------------------------
void skin_row(int row, vec4 bi, vec4 bw, vec3 p, vec3 n, vec3 t, vec3 bn, out vec3 op, out vec3 on, out vec3 ot, out vec3 ob) {
	op = vec3(0.0);
	on = vec3(0.0);
	ot = vec3(0.0);
	ob = vec3(0.0);
	vec4 P = vec4(p, 1.0);
	vec4 N = vec4(n, 0.0);
	vec4 T = vec4(t, 0.0);
	vec4 B = vec4(bn, 0.0);
	int nk = cheap_skinning ? 1 : 4;
	for (int k = 0; k < nk; k++) {
		float w = cheap_skinning ? 1.0 : bw[k];
		if (w <= 0.0) {
			continue;
		}
		int b = int(bi[k] + 0.5) * 3;
		vec4 r0 = texelFetch(anim_tex, ivec2(b, row), 0);
		vec4 r1 = texelFetch(anim_tex, ivec2(b + 1, row), 0);
		vec4 r2 = texelFetch(anim_tex, ivec2(b + 2, row), 0);
		op += w * vec3(dot(r0, P), dot(r1, P), dot(r2, P));
		on += w * vec3(dot(r0, N), dot(r1, N), dot(r2, N));
		ot += w * vec3(dot(r0, T), dot(r1, T), dot(r2, T));
		ob += w * vec3(dot(r0, B), dot(r1, B), dot(r2, B));
	}
}

void sample_clip(float fpos, vec4 bi, vec4 bw, vec3 p, vec3 n, vec3 t, vec3 bn, out vec3 op, out vec3 on, out vec3 ot, out vec3 ob) {
	int r0 = int(floor(fpos));
	float f = fpos - float(r0);
	if (cheap_skinning) {
		skin_row(int(floor(fpos + 0.5)), bi, bw, p, n, t, bn, op, on, ot, ob);
		return;
	}
	int r1 = min(r0 + 1, textureSize(anim_tex, 0).y - 1);
	vec3 pa; vec3 na; vec3 ta; vec3 ba;
	vec3 pb; vec3 nb; vec3 tb; vec3 bb;
	skin_row(r0, bi, bw, p, n, t, bn, pa, na, ta, ba);
	skin_row(r1, bi, bw, p, n, t, bn, pb, nb, tb, bb);
	op = mix(pa, pb, f);
	on = mix(na, nb, f);
	ot = mix(ta, tb, f);
	ob = mix(ba, bb, f);
}

void vertex() {
	uint bits = uint(INSTANCE_CUSTOM.w + 0.5);
	v_bits = bits;
	v_class = CUSTOM2.y;
	v_layer = CUSTOM2.z;
	v_rest_pos = VERTEX;
	int part = int(CUSTOM2.x + 0.5);
	if (part > 0 && ((bits >> uint(part - 1)) & 1u) == 0u) {
		// Optional part switched off for this instance: collapse to a degenerate point.
		VERTEX = vec3(0.0);
		NORMAL = vec3(0.0, 1.0, 0.0);
	} else {
		vec3 p; vec3 n; vec3 t; vec3 b;
		sample_clip(INSTANCE_CUSTOM.x, CUSTOM0, CUSTOM1, VERTEX, NORMAL, TANGENT, BINORMAL, p, n, t, b);
		if (INSTANCE_CUSTOM.z > 0.001 && !cheap_skinning) {
			vec3 p2; vec3 n2; vec3 t2; vec3 b2;
			sample_clip(INSTANCE_CUSTOM.y, CUSTOM0, CUSTOM1, VERTEX, NORMAL, TANGENT, BINORMAL, p2, n2, t2, b2);
			p = mix(p, p2, INSTANCE_CUSTOM.z);
			n = mix(n, n2, INSTANCE_CUSTOM.z);
			t = mix(t, t2, INSTANCE_CUSTOM.z);
			b = mix(b, b2, INSTANCE_CUSTOM.z);
		}
		VERTEX = p;
		NORMAL = normalize(n);
		TANGENT = normalize(t);
		BINORMAL = normalize(b);
	}
	v_world_normal = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

// --- variation ----------------------------------------------------------------------------
float hash1(uint n) {
	n = (n << 13u) ^ n;
	n = n * (n * n * 15731u + 789221u) + 1376312589u;
	return float(n & 0x7fffffffu) / 2147483647.0;
}

float noise3(vec3 p) {
	vec3 i = floor(p);
	vec3 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	float n = 0.0;
	for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
		vec3 c = i + vec3(float(x), float(y), float(z));
		float h = fract(sin(dot(c, vec3(127.1, 311.7, 74.7))) * 43758.5453);
		n += h * (x == 1 ? f.x : 1.0 - f.x) * (y == 1 ? f.y : 1.0 - f.y) * (z == 1 ? f.z : 1.0 - f.z);
	}
	return n;
}

void fragment() {
	uint bits = variation_enabled > 0.5 ? v_bits : (v_bits & (0xFFu | (1u << 19u)));
	vec3 base = COLOR.rgb;
	if (use_textures && v_layer >= 0.0) {
		vec3 uvw = vec3(UV, floor(v_layer + 0.5));
		base *= texture(albedo_tex, uvw).rgb;
		if (!cheap_skinning) {
			NORMAL_MAP = texture(normal_tex, uvw).rgb;
			NORMAL_MAP_DEPTH = normal_strength;
		}
	}
	float team_mask = COLOR.a;
	float cls = v_class;  // 0 cloth, 1 skin, 2 hard (metal/wood/leather)

	uint tint = (bits >> 8u) & 15u;
	float wear = float((bits >> 12u) & 15u) / 15.0;

	if (cls < 0.5) {
		// Cloth: small hue/value shifts per soldier (washed-out, newer, different dye lots)
		float h1 = hash1(tint * 3u + 1u) - 0.5;
		float h2 = hash1(tint * 3u + 2u) - 0.5;
		float v = 0.88 + 0.24 * hash1(tint * 3u + 3u);
		base *= vec3(1.0 + 0.16 * h1, 1.0 + 0.10 * h2, 1.0 - 0.16 * h1) * v;
		// Fabric micro-variation (stays on the body because it uses the rest position)
		base *= 0.9 + 0.2 * noise3(v_rest_pos * 38.0);
	}

	vec3 tc = ((bits >> 19u) & 1u) == 1u ? team_color_1 : team_color_0;
	base = mix(base, tc * (0.75 + 0.5 * noise3(v_rest_pos * 20.0)), team_mask);

	// Mud climbs from the boots, dust settles on upward-facing surfaces.
	float mud_edge = 0.32 + 0.35 * wear + 0.08 * (noise3(v_rest_pos * 14.0) - 0.5);
	float mud = (1.0 - smoothstep(mud_edge - 0.08, mud_edge, v_rest_pos.y)) * smoothstep(0.0, 0.15, wear);
	float dust = smoothstep(0.55, 1.0, v_world_normal.y) * wear * 0.45;
	base = mix(base, mud_color, mud * 0.8);
	base = mix(base, dust_color, dust * (1.0 - team_mask * 0.5));

	ALBEDO = base;
	ROUGHNESS = cls > 1.5 ? 0.45 : mix(0.85, 0.95, mud);
	METALLIC = cls > 1.5 ? 0.25 : 0.0;
}
