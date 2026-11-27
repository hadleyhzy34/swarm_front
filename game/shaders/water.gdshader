shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_back;

// River surface (docs/01_milestones/01_ENVIRONMENT_ART.md, phases 2 and 5): two scales of drifting ripples reflecting
// the sky, colour by depth, Fresnel, and foam plus a soft edge where it meets the bank or a pier.
uniform sampler2D fog_tex : filter_linear, repeat_disable;
uniform sampler2D depth_tex : hint_depth_texture, filter_linear_mipmap;
uniform vec2 world_size = vec2(320.0, 320.0);
uniform vec3 shallow_color : source_color = vec3(0.30, 0.34, 0.26);
uniform vec3 deep_color : source_color = vec3(0.10, 0.17, 0.20);
uniform float edge_fade_m = 0.35;   // water thickness over which the bank edge fades in
uniform float deep_m = 1.0;
uniform float foam_m = 0.3;   // water thickness below which foam gathers

varying vec3 world_pos;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}
// Height of two drifting noise layers; its gradient becomes the ripple normal.
float ripples(vec2 p, float t) {
	return noise(p * 0.9 + vec2(t * 0.35, t * 0.12)) * 0.6 + noise(p * 2.3 - vec2(t * 0.2, t * 0.45)) * 0.4;
}

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	float fog = texture(fog_tex, world_pos.xz / world_size).r;
	vec2 p = world_pos.xz;
	float t = TIME;
	float e = 0.15;
	float h = ripples(p, t);
	vec2 grad = vec2(ripples(p + vec2(e, 0.0), t) - h, ripples(p + vec2(0.0, e), t) - h) / e;
	// Fine, faster wavelets on top (flow along +x), so close-ups are not glassy.
	vec2 q = p * 3.7 + vec2(t * 0.9, t * 0.25);
	float hf = noise(q);
	vec2 gf = vec2(noise(q + vec2(0.2, 0.0)) - hf, noise(q + vec2(0.0, 0.2)) - hf) / 0.2;
	grad += gf * 0.25;
	vec3 nw = normalize(vec3(-grad.x * 0.12, 1.0, -grad.y * 0.12));
	NORMAL = normalize((VIEW_MATRIX * vec4(nw, 0.0)).xyz);

	// Thickness of water in front of the riverbed along the view ray.
	float depth = texture(depth_tex, SCREEN_UV).r;
	vec4 behind = INV_PROJECTION_MATRIX * vec4(SCREEN_UV * 2.0 - 1.0, depth, 1.0);
	float thickness = max(VERTEX.z - behind.z / behind.w, 0.0);

	vec3 col = mix(shallow_color, deep_color, smoothstep(0.0, deep_m, thickness));
	// Foam: broken streaks in the shallowest water, drifting with the flow.
	float foam = (1.0 - smoothstep(0.0, foam_m, thickness)) * smoothstep(0.45, 0.7, noise(p * 2.2 + vec2(t * 0.4, 0.0)) * 0.7 + noise(p * 7.0) * 0.3);
	col = mix(col, vec3(0.62, 0.63, 0.60), foam * 0.85);
	// Fresnel: looking down you see into the water, at a grazing angle mostly sky.
	float fres = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 4.0);
	ALBEDO = col * (1.0 - fres * 0.6) * mix(0.08, 1.0, fog);
	ROUGHNESS = mix(0.12, 0.6, foam);
	SPECULAR = mix(0.5, 0.9, fres) * (1.0 - foam);
	ALPHA = mix(0.0, 0.9, smoothstep(0.0, edge_fade_m, thickness)) + foam * 0.3;
}
