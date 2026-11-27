shader_type spatial;
render_mode cull_disabled, diffuse_burley;  // casts no shadows (set on the node)

// Grass clutter (docs/01_milestones/01_ENVIRONMENT_ART.md, phase 5): crossed cards of procedural blades on the grass and
// meadow areas (SimWorld.get_clutter_chunks). Lit with an upward normal so tufts shade like the ground
// they grow from; they shrink away between fade_m.x and fade_m.y and where the ground is scarred.
// Instance: INSTANCE_CUSTOM = (kind 0 green / 1 dry / 2 fern, phase, 0, 0). Mesh UV.y = 0 at the base.

uniform sampler2D fog_tex : filter_linear, repeat_disable;
uniform sampler2D scar_tex : filter_linear, repeat_disable;
uniform vec2 world_size = vec2(320.0, 320.0);
uniform vec2 fade_m = vec2(42.0, 60.0);
uniform float macro_strength = 0.35;   // keep in sync with terrain.gdshader

varying vec3 world_pos;
varying flat float kind;
varying flat float seed;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}

void vertex() {
	kind = INSTANCE_CUSTOM.x;
	seed = INSTANCE_CUSTOM.y;
	vec3 origin = MODEL_MATRIX[3].xyz;
	vec4 scar = textureLod(scar_tex, origin.xz / world_size, 0.0);
	float k = (1.0 - smoothstep(fade_m.x, fade_m.y, distance(origin, CAMERA_POSITION_WORLD)))
			* (1.0 - clamp(scar.r * 1.5 + scar.g + scar.b * 1.5, 0.0, 1.0));
	if (kind > 1.5) {
		VERTEX.xz *= 1.5;   // ferns: wider, lower
		VERTEX.y *= 0.8;
	}
	float tip = UV.y * UV.y;
	VERTEX.xz += vec2(sin(TIME * 2.1 + seed * 40.0 + origin.x * 0.3), cos(TIME * 1.7 + seed * 30.0 + origin.z * 0.3)) * 0.07 * tip;
	VERTEX *= k;
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	NORMAL = vec3(0.0, 1.0, 0.0);  // up, whatever way the card faces (tufts only rotate about y)
}

void fragment() {
	// Blades: 7 per card, each with its own height and lean, tapering to a point.
	float u = UV.x * 7.0;
	float id = floor(u);
	float r = hash(vec2(id, seed * 13.0));
	float h = 0.55 + 0.45 * r;
	float v = UV.y / h;
	float lean = (r - 0.5) * 0.5 * v;
	float width = (kind > 1.5 ? 0.45 : 0.32) * pow(max(1.0 - v, 0.0), 0.7);
	float alpha = (width - abs(fract(u) - 0.5 - lean)) * 8.0 + 0.5;
	alpha *= step(v, 1.0);

	vec3 col;
	// Linear colours a little above the ground's, because SSAO darkens thin blades.
	if (kind < 0.5) col = vec3(0.17, 0.24, 0.045);
	else if (kind < 1.5) col = vec3(0.24, 0.22, 0.06);
	else col = vec3(0.09, 0.15, 0.035);
	col *= mix(0.75, 1.35, UV.y) * (0.85 + 0.3 * r);   // darker at the base, lighter tips
	col = mix(col, col * vec3(1.25, 1.1, 0.7), UV.y * UV.y * 0.5);   // sun-bleached tips
	// Same macro variation as the ground, so tufts sit in their patch of colour.
	vec2 xz = world_pos.xz;
	float m = noise(xz * 0.021) * 0.65 + noise(xz * 0.083) * 0.35;
	col *= 1.0 + (m - 0.5) * macro_strength;

	float fog = texture(fog_tex, xz / world_size).r;
	ALBEDO = col * mix(0.07, 1.0, fog);
	ALPHA = alpha;
	ALPHA_SCISSOR_THRESHOLD = 0.5;
	ALPHA_ANTIALIASING_EDGE = 0.3;
	ALPHA_TEXTURE_COORDINATE = UV * 128.0;
	BACKLIGHT = col * 0.4;
	ROUGHNESS = 0.9;
	SPECULAR = 0.2;
	AO = 1.0;
	AO_LIGHT_AFFECT = 0.0;
}
