extends Node3D
## Unit Lab: test bench for a baked unit (tools/unit_lab.sh <key>).
## Thousands of instances drawn as one MultiMesh per LOD, each with its own animation,
## parts and wear, plus a "hero" instance at the centre for close-up inspection.
##
## Keys: 1/2/3/4 = 500 / 2,000 / 8,000 / 16,000 units   F close-up   O overview   S shadows
##       Z / X = camera distance preset closer / farther (3 m ... 160 m, shows the hero's LOD)
##       T = force LOD (auto / 0 / 1 / 2 / 3)   L = LOD bias   V tint/wear on/off
##       G = hero weapon (unit type)   C = hero clip   K kill 10%   Space pause   R reset
## Args (after --): --unit=soldier --count=N --closeup --dist=M --lod=N --novariation --noshadows
##                  --screenshot=path --frames=N

const RtsCamera := preload("res://scripts/rts_camera.gd")

var asset: UnitAsset
var crowd: SkinnedCrowd
var anim: CrowdAnimator
var cam: RtsCamera
var label: Label
var count := 2000
var hero := -1
var paused := false
var variation := true
var rng := RandomNumberGenerator.new()
var opts := {}
var frame := 0
var c_idle := -1
var c_move := -1
var c_fire := -1
var c_death := -1
var _label_timer := 0.0
var _weapons: Array[int] = []  # part mask per loadout
var _loadouts: Array = []  # unit types using this model: {key, name, parts}
var _anim_us := 0.0
var _sun: DirectionalLight3D
var _lod_bias_steps := [1.0, 0.5, 2.0]
var _lod_bias_i := 0
const DIST_PRESETS := [3.0, 6.0, 12.0, 25.0, 50.0, 100.0, 160.0]
var _dist_i := 3
var _hero_type := 0  # index into _loadouts


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var s := String(a).trim_prefix("--")
		var eq := s.find("=")
		opts[s.substr(0, eq) if eq >= 0 else s] = s.substr(eq + 1) if eq >= 0 else "1"
	var key := String(opts.get("unit", "soldier"))
	count = int(opts.get("count", "2000"))

	asset = load("res://assets/units/%s/%s.unit.res" % [key, key])
	crowd = SkinnedCrowd.new()
	add_child(crowd)
	crowd.setup(asset)
	anim = crowd.anim
	c_idle = anim.find_clip("idle")
	c_move = anim.find_clip("move")
	c_fire = anim.find_clip("fire")
	c_death = anim.find_clip("death")
	# Loadouts = the unit types (res://data/units/*.json) drawn with this model, exactly as in game.
	_loadouts = GameData.load_all().types_using_model(key)
	if _loadouts.is_empty():
		_loadouts = [{"key": "(no unit type uses this model yet)", "name": key, "parts": asset.default_parts}]
	for l in _loadouts:
		_weapons.append(crowd.part_mask(PackedStringArray(l["parts"])))

	_build_environment()
	if opts.has("noshadows"):
		_sun.shadow_enabled = false
	cam = RtsCamera.new()
	cam.min_dist = 2.5
	cam.max_dist = 240.0
	cam.bounds = Rect2(-150, -150, 300, 300)
	cam.edge_scroll = not opts.has("screenshot")
	add_child(cam)

	var layer := CanvasLayer.new()
	add_child(layer)
	label = Label.new()
	label.position = Vector2(14, 10)
	label.add_theme_font_size_override("font_size", 15)
	label.add_theme_color_override("font_color", Color(0.95, 0.93, 0.85))
	label.add_theme_color_override("font_outline_color", Color.BLACK)
	label.add_theme_constant_override("outline_size", 6)
	layer.add_child(label)

	if opts.has("novariation"):
		_set_variation(false)
	if opts.has("lod"):
		crowd.lod_force = int(opts["lod"])
	_populate(count)
	if opts.has("dist"):
		_view_hero(float(opts["dist"]))
	elif opts.has("closeup"):
		_closeup()
	else:
		_overview()


func _build_environment() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	var sky := Sky.new()
	var sm := ProceduralSkyMaterial.new()
	sm.sky_top_color = Color(0.38, 0.5, 0.65)
	sm.sky_horizon_color = Color(0.7, 0.72, 0.7)
	sky.sky_material = sm
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.8
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)
	_sun = DirectionalLight3D.new()
	_sun.rotation = Vector3(deg_to_rad(-48.0), deg_to_rad(-35.0), 0.0)
	_sun.light_energy = 1.2
	_sun.shadow_enabled = true
	_sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	_sun.directional_shadow_max_distance = 120.0
	add_child(_sun)
	var ground := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(400, 400)
	ground.mesh = plane
	var gm := StandardMaterial3D.new()
	gm.albedo_color = Color(0.33, 0.42, 0.24)
	gm.roughness = 1.0
	ground.material_override = gm
	add_child(ground)


func _variant(team: int, unit_type: int) -> int:
	# Fixed loadout per unit type; only a subtle cloth tint / wear differs per soldier.
	var tint := rng.randi_range(0, 15)
	var wear := rng.randi_range(0, 9)
	return _weapons[unit_type] | (tint << 8) | (wear << 12) | ((team & 1) << 19)


func _populate(n: int) -> void:
	count = n
	anim.clear()
	rng.seed = 1944
	hero = anim.add_instance(Vector3.ZERO, PI * 0.25, 1.35, _variant(0, _hero_type))
	anim.play(hero, c_idle, 0.0, true, 1.0, 0.0)
	var side := int(ceil(sqrt(float(n))))
	var spacing := 1.8
	var placed := 0
	var i := 0
	while placed < n:
		var gx := (i % (side + 2)) - (side + 2) / 2
		var gz := (i / (side + 2)) - (side + 2) / 2
		i += 1
		var p := Vector3(gx * spacing + rng.randf_range(-0.4, 0.4), 0.0, gz * spacing + rng.randf_range(-0.4, 0.4))
		if p.length() < 5.0:
			continue  # keep a clearing around the hero
		var team := 0 if p.x < 0.0 else 1
		var heading := (PI if team == 1 else 0.0) + rng.randf_range(-0.5, 0.5)
		var t := rng.randf()
		var unit_type := mini(0 if t < 0.7 else (1 if t < 0.85 else 2), _weapons.size() - 1)
		var idx := anim.add_instance(p, heading, 1.35, _variant(team, unit_type))
		var r := rng.randf()
		if r < 0.15 and p.length() > 22.0:  # walkers stay out of the hero's surroundings
			# Walk forward along the heading; playback rate matched to ground speed (no foot sliding).
			var speed := 2.0
			anim.set_motion(idx, speed, rng.randf_range(-0.25, 0.25))
			anim.play(idx, c_move, 0.0, true, speed / anim.get_move_speed(), rng.randf() * 0.8)
		elif r < 0.40:
			anim.play(idx, c_fire, 0.0, true, 1.0, rng.randf() * 0.6)
		else:
			anim.play(idx, c_idle, 0.0, true, 1.0, rng.randf() * 3.0)
		placed += 1


func _process(dt: float) -> void:
	var t0 := Time.get_ticks_usec()
	if not paused:
		var cap := anim.get_capacity()
		for k in maxi(1, count / 100):
			var j := rng.randi() % cap
			if j != hero and anim.get_clip(j) == c_fire:
				anim.play(j, c_fire, 0.05, true, 1.0, 0.0)
	crowd.advance_and_draw(cam.cam, 0.0 if paused else dt)
	_anim_us = lerpf(_anim_us, float(Time.get_ticks_usec() - t0), 0.05)

	_label_timer -= dt
	if _label_timer <= 0.0:
		_label_timer = 0.25
		var lods := []
		for l in crowd.lod_counts.size():
			lods.append("%d×%s" % [crowd.lod_counts[l], _k(asset.lod_triangles[l] if l < asset.lod_triangles.size() else asset.triangle_count)])
		var hero_d := cam.cam.global_position.distance_to(Vector3(0, 1.2, 0))
		var hl := crowd.lod_for_distance(hero_d)
		var hero_tris: int = asset.lod_triangles[hl] if hl < asset.lod_triangles.size() else asset.triangle_count
		label.text = "UNIT LAB - %s   %d instances, %d visible   LODs [%s]   animator CPU %.2f ms   FPS %d   draw calls %d   triangles %.1fM\nHERO (%s): camera %.1f m  ->  LOD%d (%s tris)%s   |  tint/wear %s   shadows %s (LOD0-%d)   LOD bias %.1f   %s\nZ/X distance   T force LOD   F close-up   O overview   G hero unit type   C hero clip   V tint   K kill 10%%   S shadows   L LOD bias   1-4 count   Space pause   R reset" % [
			asset.resource_path.get_file(), anim.get_active_count(), anim.get_visible_count(), ", ".join(lods),
			_anim_us / 1000.0, Engine.get_frames_per_second(),
			RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME),
			RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_PRIMITIVES_IN_FRAME) / 1.0e6,
			_loadouts[_hero_type]["key"], hero_d, hl, _k(hero_tris), "  [FORCED]" if crowd.lod_force >= 0 else "",
			"ON" if variation else "OFF", "ON" if _sun.shadow_enabled else "OFF", crowd.shadow_lods - 1,
			crowd.lod_bias, "PAUSED" if paused else ""]

	frame += 1
	if opts.has("screenshot") and frame == int(opts.get("frames", "90")):
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_png(String(opts["screenshot"]))
		print("screenshot: ", opts["screenshot"], "  ", label.text.split("\n")[0])
		get_tree().quit()


func _k(tris: int) -> String:
	return "%.1fk" % (tris / 1000.0) if tris >= 1000 else str(tris)


## Frame the hero from `d` metres (camera distance from his chest), keeping the RTS pitch.
func _view_hero(d: float) -> void:
	cam.focus_on(Vector2.ZERO)
	cam.position.y = 1.2
	cam.distance = d
	cam.target_distance = d
	cam.yaw = deg_to_rad(-35.0)
	_dist_i = 0
	while _dist_i < DIST_PRESETS.size() - 1 and DIST_PRESETS[_dist_i] < d:
		_dist_i += 1


func _closeup() -> void:
	cam.focus_on(Vector2.ZERO)
	cam.position.y = 1.15
	cam.distance = 5.2
	cam.target_distance = 5.2
	cam.yaw = deg_to_rad(-35.0)


func _overview() -> void:
	cam.focus_on(Vector2.ZERO)
	cam.position.y = 0.0
	cam.distance = 70.0
	cam.target_distance = 70.0
	cam.yaw = 0.0


func _set_variation(on: bool) -> void:
	variation = on
	crowd.set_shader_param("variation_enabled", 1.0 if on else 0.0)


func _unhandled_input(event: InputEvent) -> void:
	if not (event is InputEventKey and event.pressed and not event.echo):
		return
	match (event as InputEventKey).keycode:
		KEY_1:
			_populate(500)
		KEY_2:
			_populate(2000)
		KEY_3:
			_populate(8000)
		KEY_4:
			_populate(16000)
		KEY_F:
			_closeup()
		KEY_O:
			_overview()
		KEY_V:
			_set_variation(not variation)
		KEY_G:
			_hero_type = (_hero_type + 1) % _weapons.size()
			anim.set_variant(hero, _variant(0, _hero_type))
		KEY_Z:
			_view_hero(DIST_PRESETS[maxi(0, _dist_i - 1)])
		KEY_X:
			_view_hero(DIST_PRESETS[mini(DIST_PRESETS.size() - 1, _dist_i + 1)])
		KEY_T:
			crowd.lod_force = crowd.lod_force + 1
			if crowd.lod_force >= crowd.lod_count():
				crowd.lod_force = -1
		KEY_C:
			var next := (anim.get_clip(hero) + 1) % asset.clips.size()
			anim.play(hero, next, 0.25, true, 1.0, 0.0)
		KEY_K:
			for k in count / 10:
				var j := 1 + rng.randi() % (anim.get_capacity() - 1)
				if anim.get_clip(j) != c_death:
					anim.set_motion(j, 0.0, 0.0)
					anim.play(j, c_death, 0.1, true, 1.0, 0.0)
					anim.set_life(j, 20.0)
		KEY_L:
			_lod_bias_i = (_lod_bias_i + 1) % _lod_bias_steps.size()
			crowd.lod_bias = _lod_bias_steps[_lod_bias_i]
		KEY_S:
			_sun.shadow_enabled = not _sun.shadow_enabled
		KEY_SPACE:
			paused = not paused
		KEY_R:
			_populate(count)
