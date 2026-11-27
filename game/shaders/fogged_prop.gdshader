shader_type spatial;
render_mode diffuse_burley;

// Static props (trees, buildings, bridges): MultiMesh instance colour, darkened by fog of war.
uniform sampler2D fog_tex : filter_linear, repeat_disable;
uniform vec2 world_size = vec2(320.0, 320.0);
uniform float tint = 1.0;

varying vec3 world_pos;

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	float fog = texture(fog_tex, world_pos.xz / world_size).r;
	ALBEDO = pow(COLOR.rgb, vec3(2.2)) * tint * mix(0.07, 1.0, fog);
	ROUGHNESS = 0.9;
	SPECULAR = 0.15;
}
