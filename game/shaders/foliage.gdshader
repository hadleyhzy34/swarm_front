shader_type spatial;
render_mode cull_disabled, diffuse_burley;

// Trees (docs/01_milestones/01_ENVIRONMENT_ART.md, phase 5): bark cylinders + alpha-cut leaf cards from static_world.gd.
// The leaf shapes are procedural (no texture). Leaves are lit with a "crown" normal pointing out of the
// tree volume, so a crown shades like one soft mass rather than as dozens of flat cards.
// Mesh: UV = card coordinates (bark: around, metres up); UV2.x = kind, UV2.y = baked AO.
// Instance: COLOR = leaf colour; INSTANCE_CUSTOM.x = wind phase.

uniform sampler2D fog_tex : filter_linear, repeat_disable;
uniform vec2 world_size = vec2(320.0, 320.0);
uniform float wind_strength = 1.0;

const float BROADLEAF = 0.0;
const float NEEDLES = 1.0;
const float BARK = 2.0;
const float BIRCH = 3.0;

varying vec3 world_pos;
varying vec3 crown_n;     // view space
varying flat float kind;
varying flat vec3 leaf_col;
varying float ao;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}

void vertex() {
	kind = UV2.x;
	ao = UV2.y;
	leaf_col = COLOR.rgb;
	float phase = INSTANCE_CUSTOM.x * 6.2832;
	// Wind: the whole tree leans (more towards the top), leaves flutter on top of that.
	float h = max(VERTEX.y, 0.0) / 8.0;
	vec2 sway = vec2(sin(TIME * 0.9 + phase), sin(TIME * 0.7 + phase * 1.3)) * 0.10 * h * h * wind_strength;
	VERTEX.xz += sway;
	if (kind < BARK - 0.5) {
		VERTEX += NORMAL * sin(TIME * 4.0 + dot(VERTEX, vec3(3.1, 2.3, 2.7)) + phase) * 0.03 * wind_strength;
	}
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	crown_n = normalize((MODELVIEW_MATRIX * vec4(NORMAL, 0.0)).xyz);
}

void fragment() {
	float fog = texture(fog_tex, world_pos.xz / world_size).r;
	vec2 uv = UV;
	vec3 albedo;
	float alpha = 1.0;
	float rough = 0.85;
	if (kind < NEEDLES - 0.5) {
		// Broadleaf cluster: clumps of leaves, denser in the middle of the card.
		float r = length(uv - 0.5) * 2.0;
		float m = noise(uv * 9.0) * 0.6 + noise(uv * 23.0) * 0.4;
		alpha = m * 1.4 - r * r * 0.7 + 0.08;
		albedo = leaf_col * (0.75 + 0.5 * noise(uv * 31.0));
	} else if (kind < BARK - 0.5) {
		// Conifer bough: u along the branch from the trunk, v across. Clumps of needles, densest along
		// the middle, ragged at the sides and the tip; neighbouring boughs overlap into one skirt.
		float centre = 0.5 - abs(uv.y - 0.5);
		float clump = noise(uv * vec2(9.0, 5.0)) * 0.55 + noise(uv * vec2(27.0, 14.0)) * 0.45;
		alpha = clump * 1.1 + centre * 0.9 - uv.x * 0.4 + 0.05;
		albedo = leaf_col * (0.65 + 0.5 * clump);
	} else if (kind < BIRCH - 0.5) {
		// Bark: furrowed grey-brown.
		float fur = noise(vec2(uv.x * 14.0, uv.y * 1.5));
		albedo = mix(vec3(0.045, 0.035, 0.025), vec3(0.11, 0.09, 0.07), fur);
		rough = 0.95;
	} else {
		// Birch: white bark with dark horizontal marks.
		float mark = step(0.78, noise(vec2(uv.x * 6.0, uv.y * 5.0)));
		albedo = mix(vec3(0.55, 0.53, 0.50), vec3(0.03), mark);
		rough = 0.8;
	}
	if (kind < BARK - 0.5) {
		NORMAL = normalize(crown_n);
		BACKLIGHT = albedo * 0.6;   // light through the leaves
		ALPHA = alpha;
		ALPHA_SCISSOR_THRESHOLD = 0.5;
		ALPHA_ANTIALIASING_EDGE = 0.3;     // alpha to coverage (MSAA): soft card edges
		ALPHA_TEXTURE_COORDINATE = UV * 256.0;
	}
	ALBEDO = albedo * mix(0.07, 1.0, fog);
	AO = ao;
	AO_LIGHT_AFFECT = 0.4;
	ROUGHNESS = rough;
	SPECULAR = 0.25;
}
