extends Node3D
## Client entry point. Owns the SimWorld (C++), builds the static scene from it, renders
## dynamic state every frame and turns mouse/keyboard input into Commands.
##
## Command-line (after `--`):  --scenario=res://scenarios/x.json  --seed=N  --reveal  --demo
##                             --time-scale=X  --screenshot=path.png --frames=N  --cam=x,z,dist[,yaw]
##                             --damage-preview (random damage on every house, for the building shader)
##                             --map=key (a file in res://data/maps/, e.g. random, lakeside; see docs/02_tutorials/02_MAPS.md)

const RtsCamera := preload("res://scripts/rts_camera.gd")
const UnitRenderer := preload("res://scripts/unit_renderer.gd")
const Effects := preload("res://scripts/effects.gd")
const Hud := preload("res://scripts/hud.gd")
const TERRAIN_SHADER := preload("res://shaders/terrain.gdshader")
const StaticWorld := preload("res://scripts/static_world.gd")
const ScarMap := preload("res://scripts/scar_map.gd")
const WATER_SHADER := preload("res://shaders/water.gdshader")
const SKY_HDRI := preload("res://assets/environment/sky.exr")
const TERRAIN_ALBEDO := preload("res://assets/terrain/terrain_albedo_height.png")
const TERRAIN_NORMAL := preload("res://assets/terrain/terrain_normal_rough_ao.png")

const PLAYER_TEAM := 0
const DEFAULT_SCENARIO := "res://scenarios/river_crossing.json"
const STRIDE := 8
const CAT_STRUCTURE := 2
const DEFAULT_FACTIONS := ["allies", "wehrmacht"]
const PRODUCE_KEYS := [KEY_Z, KEY_X, KEY_C, KEY_V, KEY_B, KEY_N]

var sim: SimWorld
var camera_rig: RtsCamera
var units_view: UnitRenderer
var effects: Effects
var hud: Hud
var sun: DirectionalLight3D
var scars: ScarMap
var data: GameData
var _categories := PackedInt32Array()
var world_size := Vector2(320, 320)

var _fog_tex: ImageTexture
var _fog_materials: Array[ShaderMaterial] = []
var _fog_timer := 0.0
var _minimap_timer := 0.0
var _hud_timer := 0.0

# Frame snapshot of visible units
var _ids := PackedInt64Array()
var _data := PackedFloat32Array()
var _index := {}  # id -> row

# Selection & input state
var selection := {}  # id -> true
var groups := {}     # int -> Array of ids
var pending_order := ""  # "", "attack_move", "patrol"
var _drag_start := Vector2.ZERO
var _mouse_down := false
var _last_click_time := 0.0
var _last_click_type := -1

# Command-line options
var _opts := {}
var _frame := 0


func _ready() -> void:
	_parse_args()
	sim = SimWorld.new()
	# 1. Unit types + factions are data (docs/02_tutorials/03_UNITS_AND_FACTIONS.md): register before new_game.
	data = GameData.load_all()
	data.register(sim)
	# 2. Scenario: factions per side, controllers, starting units (docs/02_tutorials/01_SCENARIOS.md).
	var sc := Scenario.load_file(String(_opts.get("scenario", DEFAULT_SCENARIO)))
	for t in 2:
		data.apply_faction(sim, t, Scenario.faction_of(sc, t, DEFAULT_FACTIONS[t]))
	var seed := int(_opts.get("seed", str(sc.get("seed", 1944))))
	# 3. Map (docs/02_tutorials/02_MAPS.md): --map=key, else the scenario's "map", else the built-in river crossing.
	var map := Scenario.load_map(sc, String(_opts.get("map", "")))
	if not map.is_empty():
		var errors: PackedStringArray = sim.set_map(map)
		for e in errors:
			push_error("map '%s': %s" % [map.get("name", "?"), e])
	if sc.is_empty():
		sim.new_game(seed, true, true)  # built-in default company, AI on team 1
	else:
		sim.new_game(seed, false, false)
		var n := Scenario.apply(sim, sc)
		print("scenario '%s': %d units" % [sc.get("name", "?"), n])
	for problem in sim.validate_map():
		push_warning("map '%s': %s" % [sim.get_map_info()["name"], problem])
	for t in sim.get_unit_type_count():
		_categories.append(sim.get_unit_type_info(t)["category"])
	sim.set_reveal_map(_opts.has("reveal"))
	if _opts.has("time-scale"):
		sim.set_time_scale(float(_opts["time-scale"]))
	world_size = sim.get_map_info()["world_size"]

	_build_environment()
	_fog_tex = ImageTexture.create_from_image(sim.get_fog_image())
	scars = ScarMap.new()
	add_child(scars)
	scars.setup(world_size)
	_build_terrain()
	_build_props()
	_build_capture_points()

	units_view = UnitRenderer.new()
	units_view.sim = sim
	units_view.data = data
	add_child(units_view)
	effects = Effects.new()
	effects.skinned_types = units_view.skinned_types()
	effects.kinds = units_view.placeholder_kinds()
	scars.kinds = effects.kinds
	add_child(effects)

	camera_rig = RtsCamera.new()
	camera_rig.bounds = Rect2(Vector2.ZERO, world_size)
	camera_rig.height_func = func(p: Vector2) -> float: return sim.height_at(p)
	camera_rig.sun = sun
	add_child(camera_rig)
	var info := sim.get_map_info()
	var hq: Vector2 = info["hq0"]
	camera_rig.focus_on(hq + Vector2(0, -30))
	if _opts.has("cam"):
		var c: PackedStringArray = String(_opts["cam"]).split(",")
		camera_rig.focus_on(Vector2(float(c[0]), float(c[1])))
		if c.size() > 2:
			camera_rig.distance = float(c[2])
			camera_rig.target_distance = camera_rig.distance
		if c.size() > 3:
			camera_rig.yaw = deg_to_rad(float(c[3]))
	if _opts.has("screenshot"):
		camera_rig.edge_scroll = false

	var layer := CanvasLayer.new()
	add_child(layer)
	hud = Hud.new()
	layer.add_child(hud)
	hud.setup(sim, sim.get_team_roster(PLAYER_TEAM))
	hud.produce_requested.connect(func(t: int): sim.cmd_produce(t))
	hud.cancel_production_requested.connect(func(): sim.cmd_cancel_produce())
	hud.minimap_clicked.connect(_on_minimap_clicked)

	if _opts.has("demo"):
		_start_demo()


func _parse_args() -> void:
	for a in OS.get_cmdline_user_args():
		var s := String(a).trim_prefix("--")
		var eq := s.find("=")
		if eq >= 0:
			_opts[s.substr(0, eq)] = s.substr(eq + 1)
		else:
			_opts[s] = "1"


# ------------------------------------------------------------------ scene construction

# Lighting (docs/01_milestones/01_ENVIRONMENT_ART.md, phase 1). Ambient light and reflections come from a real HDRI sky;
# the sun disk is clamped out of the HDRI and the DirectionalLight3D is aimed where it was
# (tools/build_environment_textures.sh prints the angles).
func _build_environment() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	var sky := Sky.new()
	var sky_mat := PanoramaSkyMaterial.new()
	sky_mat.panorama = SKY_HDRI
	sky.sky_material = sky_mat
	sky.radiance_size = Sky.RADIANCE_SIZE_256
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 1.0
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_AGX
	env.tonemap_exposure = 1.12
	# Contact shadows under eaves, between trees, where walls meet the ground.
	env.ssao_enabled = true
	env.ssao_radius = 2.0
	env.ssao_intensity = 2.5
	env.ssao_power = 1.4
	env.ssao_detail = 0.6
	# SSIL (screen-space bounce light) is left off: it is the costliest effect on Apple M1-class GPUs.
	# Distance haze that takes its colour from the sky.
	env.fog_enabled = true
	env.fog_density = 0.0011
	env.fog_aerial_perspective = 0.6
	env.fog_sky_affect = 0.0
	env.fog_light_color = Color(0.62, 0.66, 0.70)
	# Mild grade toward a period-photo look.
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.05
	env.adjustment_contrast = 1.06
	env.adjustment_color_correction = _grade_lut(32)
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	sun = DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-47.9, -34.2, 0.0)
	sun.light_energy = 1.4
	sun.light_color = Color(1.0, 0.95, 0.87)
	sun.shadow_enabled = true
	sun.shadow_blur = 1.5  # cheap uniform softening (an angular-size penumbra costs far more)
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS
	sun.directional_shadow_blend_splits = true
	sun.directional_shadow_max_distance = 200.0  # follows the zoom, see RtsCamera.sun
	add_child(sun)


## Colour-grading LUT (applied after tonemapping): warm highlights, slightly cool shadows, greens a
## little muted, blacks lifted a touch. Kept subtle; set the strength per term below.
func _grade_lut(n: int) -> ImageTexture3D:
	var images: Array[Image] = []
	var bytes := PackedByteArray()
	bytes.resize(n * n * 3)
	for bi in n:
		var i := 0
		for gi in n:
			for ri in n:
				var c := Vector3(ri, gi, bi) / float(n - 1)
				var luma := c.dot(Vector3(0.2126, 0.7152, 0.0722))
				var tone := smoothstep(0.15, 0.85, luma)
				c *= Vector3(0.98, 1.0, 1.035).lerp(Vector3(1.035, 1.0, 0.95), tone)   # split tone
				var green := clampf((c.y - maxf(c.x, c.z)) * 4.0, 0.0, 1.0)
				c = c.lerp(Vector3.ONE * luma, 0.12 * green)                             # mute greens
				c = c * 0.985 + Vector3.ONE * 0.015                                       # lift blacks
				bytes[i] = int(clampf(c.x, 0.0, 1.0) * 255.0 + 0.5)
				bytes[i + 1] = int(clampf(c.y, 0.0, 1.0) * 255.0 + 0.5)
				bytes[i + 2] = int(clampf(c.z, 0.0, 1.0) * 255.0 + 0.5)
				i += 3
		images.append(Image.create_from_data(n, n, false, Image.FORMAT_RGB8, bytes))
	var lut := ImageTexture3D.new()
	lut.create(Image.FORMAT_RGB8, n, n, n, false, images)
	return lut


func _fog_material(shader: Shader) -> ShaderMaterial:
	var m := ShaderMaterial.new()
	m.shader = shader
	m.set_shader_parameter("fog_tex", _fog_tex)
	m.set_shader_parameter("world_size", world_size)
	_fog_materials.append(m)
	return m


func _build_terrain() -> void:
	var mi := MeshInstance3D.new()
	mi.mesh = sim.build_terrain_mesh()
	var mat := _fog_material(TERRAIN_SHADER)
	var splat: Array[Image] = sim.get_splat_images(4)
	mat.set_shader_parameter("splat0", ImageTexture.create_from_image(splat[0]))
	mat.set_shader_parameter("splat1", ImageTexture.create_from_image(splat[1]))
	mat.set_shader_parameter("road_tex", ImageTexture.create_from_image(sim.get_road_image(8)))
	mat.set_shader_parameter("scar_tex", scars.get_texture())
	mat.set_shader_parameter("albedo_height", TERRAIN_ALBEDO)
	mat.set_shader_parameter("normal_rough_ao", TERRAIN_NORMAL)
	mat.set_shader_parameter("water_level", float(sim.get_map_info()["water_level"]))
	mi.material_override = mat
	add_child(mi)

	var water := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = world_size
	water.mesh = plane
	water.position = Vector3(world_size.x * 0.5, float(sim.get_map_info()["water_level"]), world_size.y * 0.5)
	water.material_override = _fog_material(WATER_SHADER)
	water.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(water)


func _build_props() -> void:
	var world := StaticWorld.new()
	world.name = "StaticWorld"
	add_child(world)
	world.build(sim, _fog_material, scars.get_texture(), _opts.has("damage-preview"))


var _cap_flags: Array = []  # [flag MeshInstance3D, ring MeshInstance3D, base y, pole height]

func _build_capture_points() -> void:
	var caps := sim.get_capture_points()
	for i in caps.size() / 6:
		var b := i * 6
		var p := Vector3(caps[b], caps[b + 1], caps[b + 2])
		var r := caps[b + 3]
		var ring := MeshInstance3D.new()
		var torus := TorusMesh.new()
		torus.inner_radius = r - 0.35
		torus.outer_radius = r
		torus.rings = 64
		torus.ring_segments = 4
		ring.mesh = torus
		ring.scale = Vector3(1, 0.15, 1)
		ring.position = p + Vector3(0, 0.15, 0)
		var rm := StandardMaterial3D.new()
		rm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		rm.albedo_color = Color(0.9, 0.9, 0.9, 0.6)
		rm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		ring.material_override = rm
		ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(ring)
		var pole := MeshInstance3D.new()
		var pm := CylinderMesh.new()
		pm.top_radius = 0.1
		pm.bottom_radius = 0.12
		pm.height = 9.0
		pole.mesh = pm
		pole.position = p + Vector3(0, 4.5, 0)
		add_child(pole)
		var flag := MeshInstance3D.new()
		var fm := BoxMesh.new()
		fm.size = Vector3(2.4, 1.4, 0.06)
		flag.mesh = fm
		var flag_mat := StandardMaterial3D.new()
		flag.material_override = flag_mat
		add_child(flag)
		_cap_flags.append([flag, ring, p, 9.0])


func _update_capture_points() -> void:
	var caps := sim.get_capture_points()
	for i in _cap_flags.size():
		var b := i * 6
		var owner := int(caps[b + 4])
		var progress := caps[b + 5]
		var entry: Array = _cap_flags[i]
		var flag: MeshInstance3D = entry[0]
		var ring: MeshInstance3D = entry[1]
		var p: Vector3 = entry[2]
		var col := Color(0.9, 0.9, 0.88)
		if progress > 0.01: col = Color(0.32, 0.47, 0.82)
		elif progress < -0.01: col = Color(0.8, 0.3, 0.24)
		var lift := absf(progress)
		flag.position = p + Vector3(1.3, 1.5 + lift * 6.6, 0)
		(flag.material_override as StandardMaterial3D).albedo_color = col
		var rm := ring.material_override as StandardMaterial3D
		rm.albedo_color = Color(col.r, col.g, col.b, 0.75 if owner >= 0 else 0.45)


# ------------------------------------------------------------------ frame loop

func _process(dt: float) -> void:
	sim.advance(dt)
	var alpha := sim.get_alpha()

	_ids = sim.get_unit_ids()
	_data = sim.get_unit_data(alpha)
	_index.clear()
	for i in _ids.size():
		_index[_ids[i]] = i
	# Drop dead units from selection and groups.
	for id in selection.keys():
		if not _index.has(id):
			selection.erase(id)

	units_view.update_units(sim, alpha, dt, camera_rig.cam)
	units_view.update_overlays(sim, _ids, _data, selection)
	var shots := sim.take_shot_events()
	var deaths := sim.take_death_events()
	effects.add_shots(shots)
	effects.add_deaths(deaths)
	scars.add_shots(shots)
	scars.add_deaths(deaths)
	scars.add_tracks(_ids, _data)
	effects.update_effects(dt)

	_fog_timer -= dt
	if _fog_timer <= 0.0:
		_fog_timer = 0.1
		_fog_tex.update(sim.get_fog_image())
		_update_capture_points()
	_minimap_timer -= dt
	if _minimap_timer <= 0.0:
		_minimap_timer = 0.25
		hud.camera_footprint = _camera_footprint()
		hud.refresh_minimap()
	_hud_timer -= dt
	if _hud_timer <= 0.0:
		_hud_timer = 0.1
		hud.refresh(_selection_summary(), pending_order)

	if sim.get_winner() >= 0 and not sim.is_paused() and not _opts.has("screenshot"):
		sim.set_paused(true)

	_frame += 1
	if _opts.has("screenshot") and _frame == int(_opts.get("frames", "120")):
		_take_screenshot()


func _take_screenshot() -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png(String(_opts["screenshot"]))
	print("screenshot saved: ", _opts["screenshot"], "  tick=", sim.get_tick(), " units=", sim.get_alive_count())
	get_tree().quit()


func _camera_footprint() -> PackedVector2Array:
	var out := PackedVector2Array()
	var size := get_viewport().get_visible_rect().size
	for sp in [Vector2(0, 0), Vector2(size.x, 0), Vector2(size.x, size.y), Vector2(0, size.y)]:
		var g: Variant = screen_to_ground(sp)
		if g == null:
			return PackedVector2Array()
		out.append(g)
	return out


# ------------------------------------------------------------------ picking helpers

func screen_to_ground(sp: Vector2) -> Variant:
	var cam: Camera3D = camera_rig.cam
	var from := cam.project_ray_origin(sp)
	var dir := cam.project_ray_normal(sp)
	if dir.y > -0.01:
		return null
	var h := 0.0
	var p := from
	for i in 4:
		var t := (h - from.y) / dir.y
		p = from + dir * t
		h = sim.height_at(Vector2(p.x, p.z))
	return Vector2(p.x, p.z)


func _row(id: int) -> int:
	return _index.get(id, -1)


func _unit_type(id: int) -> int:
	var r := _row(id)
	return int(_data[r * STRIDE + 6]) if r >= 0 else -1


func _selected_ids(mobile_only := false) -> PackedInt64Array:
	var out := PackedInt64Array()
	for id in selection.keys():
		if mobile_only and _is_structure(_unit_type(id)):
			continue
		out.append(id)
	return out


func _selection_summary() -> String:
	if selection.is_empty():
		return "No units selected."
	var counts := {}
	for id in selection.keys():
		var r := _row(id)
		if r < 0:
			continue
		var t := int(_data[r * STRIDE + 6])
		counts[t] = counts.get(t, 0) + 1
	var parts: Array[String] = []
	for t in counts.keys():
		parts.append("%d× %s" % [counts[t], String(sim.get_unit_type_info(t)["name"])])
	var m := _selection_stance_mode()
	var stance := ("   stance: %s [G]" % STANCE_MODES[m]) if m >= 0 else ""
	return "Selected %d:  %s%s" % [selection.size(), ", ".join(parts), stance]


# ------------------------------------------------------------------ input

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		_handle_mouse_button(event as InputEventMouseButton)
	elif event is InputEventMouseMotion and _mouse_down:
		var mp: Vector2 = (event as InputEventMouseMotion).position
		if mp.distance_to(_drag_start) > 6.0:
			hud.drag_active = true
			hud.drag_rect = Rect2(_drag_start, Vector2.ZERO).expand(mp)
			hud.queue_redraw()
	elif event is InputEventKey and event.pressed and not event.echo:
		_handle_key(event as InputEventKey)


func _handle_mouse_button(mb: InputEventMouseButton) -> void:
	if mb.button_index == MOUSE_BUTTON_LEFT:
		if mb.pressed:
			if pending_order != "":
				var g: Variant = screen_to_ground(mb.position)
				if g != null:
					_issue_pending(g, mb.shift_pressed)
				return
			_mouse_down = true
			_drag_start = mb.position
		elif _mouse_down:
			_mouse_down = false
			if hud.drag_active:
				hud.drag_active = false
				hud.queue_redraw()
				_box_select(hud.drag_rect, mb.shift_pressed)
			else:
				_click_select(mb.position, mb.shift_pressed)
	elif mb.button_index == MOUSE_BUTTON_RIGHT and mb.pressed:
		if pending_order != "":
			_set_pending("")
			return
		var g: Variant = screen_to_ground(mb.position)
		if g != null:
			_right_click(g, mb.shift_pressed)


func _handle_key(k: InputEventKey) -> void:
	var code := k.keycode
	if code >= KEY_1 and code <= KEY_9:
		var n := code - KEY_0
		if k.ctrl_pressed or k.meta_pressed:
			groups[n] = selection.keys()
		elif groups.has(n):
			selection.clear()
			for id in groups[n]:
				if _index.has(id):
					selection[id] = true
		return
	var prod_idx := PRODUCE_KEYS.find(code)
	if prod_idx >= 0:
		sim.cmd_produce(_buildable_type(prod_idx))
		return
	match code:
		KEY_A:
			if not selection.is_empty():
				_set_pending("attack_move")
		KEY_P:
			if not selection.is_empty():
				_set_pending("patrol")
		KEY_S:
			sim.cmd_stop(_selected_ids())
		KEY_G:
			_cycle_stance()
		KEY_H:
			sim.cmd_hold(_selected_ids())
		KEY_ESCAPE:
			if pending_order != "":
				_set_pending("")
			else:
				selection.clear()
		KEY_SPACE:
			sim.set_paused(not sim.is_paused())
		KEY_EQUAL, KEY_PLUS, KEY_KP_ADD:
			sim.set_time_scale(minf(sim.get_time_scale() * 2.0, 8.0))
		KEY_MINUS, KEY_KP_SUBTRACT:
			sim.set_time_scale(maxf(sim.get_time_scale() * 0.5, 0.25))
		KEY_HOME, KEY_BACKSPACE:
			camera_rig.focus_on(sim.get_map_info()["hq0"])
		KEY_F1:
			hud.toggle_help()
		KEY_F2:
			sim.set_reveal_map(not sim.get_reveal_map())
		KEY_F3:
			hud.toggle_perf()


func _buildable_type(button_index: int) -> int:
	var k := 0
	for t in sim.get_team_roster(PLAYER_TEAM):
		if sim.get_unit_type_info(t)["buildable"]:
			if k == button_index:
				return t
			k += 1
	return -1


func _is_structure(t: int) -> bool:
	return t >= 0 and t < _categories.size() and _categories[t] == CAT_STRUCTURE


const STANCE_MODES := ["auto", "stand", "crouch", "prone"]

## Stance mode of the first selected unit (flags bits 4-5), or -1.
func _selection_stance_mode() -> int:
	for id in selection.keys():
		var r := _row(id)
		if r >= 0:
			return (int(_data[r * STRIDE + 7]) >> 4) & 3
	return -1


func _cycle_stance() -> void:
	var m := _selection_stance_mode()
	if m < 0:
		return
	sim.cmd_set_stance(_selected_ids(true), (m + 1) % STANCE_MODES.size())


func _set_pending(o: String) -> void:
	pending_order = o
	Input.set_default_cursor_shape(Input.CURSOR_CROSS if o != "" else Input.CURSOR_ARROW)


func _issue_pending(g: Vector2, queue: bool) -> void:
	var ids := _selected_ids(true)
	var gp := Vector3(g.x, sim.height_at(g), g.y)
	if pending_order == "attack_move":
		sim.cmd_attack_move(ids, g, queue)
		effects.add_marker(gp, Color(1.0, 0.45, 0.3))
	elif pending_order == "patrol":
		sim.cmd_patrol(ids, g, queue)
		effects.add_marker(gp, Color(0.4, 0.8, 1.0))
	if not queue:
		_set_pending("")


func _right_click(g: Vector2, queue: bool) -> void:
	if selection.is_empty():
		return
	var ids := _selected_ids(true)
	var gp := Vector3(g.x, sim.height_at(g), g.y)
	if ids.is_empty():
		# Only the HQ is selected: set the rally point.
		sim.cmd_set_rally(g)
		effects.add_marker(gp, Color(1.0, 0.9, 0.4))
		return
	var target := sim.pick_unit(g, 2.0, 1)
	if target != 0:
		sim.cmd_attack_unit(ids, target, queue)
		effects.add_marker(gp, Color(1.0, 0.3, 0.25))
	else:
		sim.cmd_move(ids, g, queue)
		effects.add_marker(gp, Color(0.5, 1.0, 0.5))


func _click_select(sp: Vector2, additive: bool) -> void:
	var g: Variant = screen_to_ground(sp)
	if g == null:
		return
	var id := sim.pick_unit(g, 1.8, PLAYER_TEAM)
	var now := Time.get_ticks_msec() / 1000.0
	if id == 0:
		if not additive:
			selection.clear()
		return
	var t := _unit_type(id)
	if now - _last_click_time < 0.35 and t == _last_click_type and not _is_structure(t):
		# Double-click: every on-screen unit of this type.
		_box_select(get_viewport().get_visible_rect(), additive, t)
	elif additive:
		if selection.has(id): selection.erase(id)
		else: selection[id] = true
	else:
		selection.clear()
		selection[id] = true
	_last_click_time = now
	_last_click_type = t


func _box_select(rect: Rect2, additive: bool, only_type := -1) -> void:
	if not additive:
		selection.clear()
	var cam: Camera3D = camera_rig.cam
	var found: Array = []
	var any_mobile := false
	for i in _ids.size():
		var b := i * STRIDE
		if int(_data[b + 5]) != PLAYER_TEAM:
			continue
		var t := int(_data[b + 6])
		if only_type >= 0 and t != only_type:
			continue
		var wp := Vector3(_data[b], _data[b + 1] + 1.0, _data[b + 2])
		if cam.is_position_behind(wp):
			continue
		if rect.has_point(cam.unproject_position(wp)):
			found.append([_ids[i], t])
			any_mobile = any_mobile or not _is_structure(t)
	for f in found:
		if any_mobile and _is_structure(f[1]):
			continue  # box selection prefers combat units over the HQ
		selection[f[0]] = true


func _on_minimap_clicked(world_pos: Vector2, button: int) -> void:
	if button == MOUSE_BUTTON_LEFT:
		camera_rig.focus_on(world_pos)
	elif button == MOUSE_BUTTON_RIGHT:
		_right_click(world_pos, Input.is_key_pressed(KEY_SHIFT))


# ------------------------------------------------------------------ demo / screenshot helper

func _start_demo() -> void:
	# Send the whole starting company to the centre bridge so combat happens quickly.
	var ids := PackedInt64Array()
	var all_ids := sim.get_unit_ids()
	var data := sim.get_unit_data(1.0)
	for i in all_ids.size():
		if int(data[i * STRIDE + 5]) == PLAYER_TEAM and not _is_structure(int(data[i * STRIDE + 6])):
			ids.append(all_ids[i])
	sim.cmd_attack_move(ids, world_size * 0.5, false)
	for id in ids:
		selection[id] = true
