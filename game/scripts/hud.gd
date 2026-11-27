extends Control
## In-game HUD: resources, capture points, minimap, production, selection summary,
## help, perf readout, game-over banner, and the drag-selection rectangle.

signal produce_requested(unit_type: int)
signal cancel_production_requested
signal minimap_clicked(world_pos: Vector2, button: int)

const PRODUCE_KEYS := ["Z", "X", "C", "V", "B", "N"]
const MINIMAP_SIZE := 220.0

var sim: SimWorld
var world_size := Vector2(320, 320)
var drag_rect := Rect2()
var drag_active := false
var camera_footprint := PackedVector2Array()  # world-space quad corners

var _top_label: Label
var _sel_label: Label
var _help_label: Label
var _perf_label: Label
var _banner: Label
var _queue_label: Label
var _queue_bar: ProgressBar
var _minimap: TextureRect
var _minimap_tex: ImageTexture
var _buttons: Array[Button] = []
var _type_info: Array = []


## `roster`: unit type ids the player's faction can build (SimWorld.get_team_roster(0)).
func setup(p_sim: SimWorld, roster: PackedInt32Array) -> void:
	sim = p_sim
	world_size = sim.get_map_info()["world_size"]
	_place(self, Control.PRESET_FULL_RECT, 0, 0, 0, 0)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	for t in sim.get_unit_type_count():
		_type_info.append(sim.get_unit_type_info(t))

	# Top bar
	var top := _panel(Vector2(0, 0), Vector2(0, 34))
	_place(top, Control.PRESET_TOP_WIDE, 0, 0, 0, 34)
	_top_label = _label(top, Vector2(12, 6), 16)

	# Minimap (bottom-left)
	var mm_panel := _panel(Vector2.ZERO, Vector2(MINIMAP_SIZE + 12, MINIMAP_SIZE + 12))
	_place(mm_panel, Control.PRESET_BOTTOM_LEFT, 0, -(MINIMAP_SIZE + 12), MINIMAP_SIZE + 12, 0)
	_minimap = TextureRect.new()
	_minimap.position = Vector2(6, 6)
	_minimap.size = Vector2(MINIMAP_SIZE, MINIMAP_SIZE)
	_minimap.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_minimap.stretch_mode = TextureRect.STRETCH_SCALE
	_minimap.texture_filter = CanvasItem.TEXTURE_FILTER_NEAREST
	_minimap.mouse_filter = Control.MOUSE_FILTER_STOP
	_minimap.gui_input.connect(_on_minimap_input)
	_minimap.draw.connect(_draw_minimap_overlay)
	mm_panel.add_child(_minimap)

	# Selection summary (bottom centre)
	var sel_panel := _panel(Vector2.ZERO, Vector2(520, 70))
	_place(sel_panel, Control.PRESET_CENTER_BOTTOM, -260, -70, 260, 0)
	_sel_label = _label(sel_panel, Vector2(12, 8), 14)
	_sel_label.size = Vector2(496, 56)
	_sel_label.autowrap_mode = TextServer.AUTOWRAP_WORD

	# Production (bottom right)
	var prod := _panel(Vector2.ZERO, Vector2(400, 150))
	_place(prod, Control.PRESET_BOTTOM_RIGHT, -400, -150, 0, 0)
	var title := _label(prod, Vector2(10, 6), 14)
	title.text = "HQ production  (right-click queue to cancel)"
	var grid := GridContainer.new()
	grid.columns = 3
	grid.position = Vector2(8, 28)
	grid.add_theme_constant_override("h_separation", 6)
	grid.add_theme_constant_override("v_separation", 6)
	prod.add_child(grid)
	var bi := 0
	for t in roster:
		var info: Dictionary = _type_info[t]
		if not info["buildable"] or bi >= PRODUCE_KEYS.size():
			continue
		var b := Button.new()
		b.custom_minimum_size = Vector2(124, 42)
		b.add_theme_font_size_override("font_size", 12)
		var fuel: float = info["cost_fuel"]
		b.text = "%s [%s]\n%d MP%s" % [info["name"], PRODUCE_KEYS[bi], int(info["cost_manpower"]), (" / %d F" % int(fuel)) if fuel > 0.0 else ""]
		var armour := "soft" if float(info["armor_front"]) <= 0.0 else "armour %d/%d mm" % [int(info["armor_front"]), int(info["armor_rear"])]
		b.tooltip_text = "%s · pen %d mm · range %dm · sight %dm · %.1f m/s · build %ds" % [armour, int(info["penetration"]), int(info["range"]), int(info["sight"]), float(info["speed"]), int(info["build_time"])]
		b.focus_mode = Control.FOCUS_NONE
		b.pressed.connect(func(): produce_requested.emit(t))
		b.set_meta("unit_type", t)
		grid.add_child(b)
		_buttons.append(b)
		bi += 1
	_queue_bar = ProgressBar.new()
	_queue_bar.position = Vector2(10, 126)
	_queue_bar.size = Vector2(120, 16)
	_queue_bar.max_value = 1.0
	_queue_bar.show_percentage = false
	prod.add_child(_queue_bar)
	_queue_label = _label(prod, Vector2(138, 124), 12)
	_queue_label.mouse_filter = Control.MOUSE_FILTER_STOP
	_queue_label.size = Vector2(250, 20)
	_queue_label.gui_input.connect(func(ev: InputEvent):
		if ev is InputEventMouseButton and ev.pressed and ev.button_index == MOUSE_BUTTON_RIGHT:
			cancel_production_requested.emit())

	# Help (top right)
	var help := _panel(Vector2.ZERO, Vector2(300, 250))
	_place(help, Control.PRESET_TOP_RIGHT, -300, 40, 0, 290)
	_help_label = _label(help, Vector2(10, 8), 12)
	_help_label.text = """LMB / drag   select (Shift add, dbl-click type)
RMB          move · on enemy: attack · HQ: rally
Shift+RMB    queue waypoint
A + LMB      attack-move      P + LMB  patrol
S stop  H hold  G stance  Esc cancel
Ctrl+1..9 set group   1..9 recall group
Z X C V B N  produce   Home  jump to HQ
Zoom: wheel · pinch · 2-finger scroll · PgUp/PgDn\nPan: arrows/edge · ⌥+2-finger · Q/E rotate
Space pause   +/- game speed   F1 help
F2 reveal map (debug)   F3 perf"""

	_perf_label = _label(self, Vector2(250, 42), 12)
	_perf_label.visible = false

	_banner = Label.new()
	_place(_banner, Control.PRESET_CENTER, -300, -120, 300, -40)
	_banner.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_banner.add_theme_font_size_override("font_size", 48)
	_banner.add_theme_color_override("font_outline_color", Color.BLACK)
	_banner.add_theme_constant_override("outline_size", 8)
	_banner.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_banner)

	_minimap_tex = ImageTexture.create_from_image(sim.get_minimap_image())
	_minimap.texture = _minimap_tex


func _place(c: Control, preset: int, l: float, t: float, r: float, b: float) -> void:
	c.set_anchors_preset(preset)
	c.offset_left = l
	c.offset_top = t
	c.offset_right = r
	c.offset_bottom = b


func _panel(pos: Vector2, size: Vector2) -> Panel:
	var p := Panel.new()
	p.position = pos
	p.size = size
	p.mouse_filter = Control.MOUSE_FILTER_STOP
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.06, 0.07, 0.06, 0.78)
	sb.border_color = Color(0.45, 0.42, 0.3, 0.6)
	sb.set_border_width_all(1)
	sb.set_corner_radius_all(3)
	p.add_theme_stylebox_override("panel", sb)
	add_child(p)
	return p


func _label(parent: Control, pos: Vector2, font_size: int) -> Label:
	var l := Label.new()
	l.position = pos
	l.add_theme_font_size_override("font_size", font_size)
	l.add_theme_color_override("font_color", Color(0.93, 0.9, 0.8))
	l.mouse_filter = Control.MOUSE_FILTER_IGNORE
	parent.add_child(l)
	return l


# ------------------------------------------------------------------ updates

func refresh_minimap() -> void:
	_minimap_tex.update(sim.get_minimap_image())
	_minimap.queue_redraw()


func refresh(selection_summary: String, pending_order: String) -> void:
	var ti: Dictionary = sim.get_team_info(0)
	var mp: float = ti["manpower"]
	var fuel: float = ti["fuel"]
	var caps := sim.get_capture_points()
	var owned := [0, 0, 0]
	for i in caps.size() / 6:
		var o := int(caps[i * 6 + 4])
		owned[o + 1 if o >= 0 else 0] += 1
	var t := int(sim.get_game_time())
	var speed := "" if is_equal_approx(sim.get_time_scale(), 1.0) else "   speed x%.1f" % sim.get_time_scale()
	_top_label.text = "Manpower %d (+%.1f/s)    Fuel %d (+%.1f/s)    Points: you %d · enemy %d · neutral %d    %02d:%02d%s" % [
		int(mp), float(ti["income_manpower"]), int(fuel), float(ti["income_fuel"]), owned[1], owned[2], owned[0], t / 60, t % 60, speed]

	for b in _buttons:
		var info: Dictionary = _type_info[b.get_meta("unit_type")]
		b.disabled = mp < float(info["cost_manpower"]) or fuel < float(info["cost_fuel"]) or not ti["hq_alive"]

	var q: PackedInt32Array = ti["queue"]
	if q.is_empty():
		_queue_label.text = "Queue empty"
		_queue_bar.value = 0.0
	else:
		var names: Array[String] = []
		for ut in q:
			names.append(String(_type_info[ut]["name"]))
		_queue_label.text = ", ".join(names)
		_queue_bar.value = ti["queue_progress"]

	var order_hint := ""
	if pending_order != "":
		order_hint = "\n>> click target for %s (RMB/Esc cancel)" % pending_order.replace("_", "-").to_upper()
	_sel_label.text = selection_summary + order_hint

	var w := sim.get_winner()
	if w == 0:
		_banner.text = "VICTORY"
		_banner.add_theme_color_override("font_color", Color(0.5, 0.8, 1.0))
	elif w == 1:
		_banner.text = "DEFEAT"
		_banner.add_theme_color_override("font_color", Color(1.0, 0.45, 0.35))
	elif sim.is_paused():
		_banner.text = "PAUSED"
		_banner.add_theme_color_override("font_color", Color(0.95, 0.9, 0.7))
	else:
		_banner.text = ""

	if _perf_label.visible:
		_perf_label.text = "FPS %d   sim %.2f ms/tick   units %d   tick %d" % [Engine.get_frames_per_second(), sim.get_last_tick_ms(), sim.get_alive_count(), sim.get_tick()]
	queue_redraw()


func toggle_help() -> void:
	_help_label.get_parent().visible = not _help_label.get_parent().visible


func toggle_perf() -> void:
	_perf_label.visible = not _perf_label.visible


func _draw() -> void:
	if drag_active:
		draw_rect(drag_rect, Color(0.5, 1.0, 0.5, 0.12), true)
		draw_rect(drag_rect, Color(0.5, 1.0, 0.5, 0.8), false, 1.5)


func _draw_minimap_overlay() -> void:
	if camera_footprint.size() == 4:
		var pts := PackedVector2Array()
		for p in camera_footprint:
			pts.append(p / world_size * MINIMAP_SIZE)
		pts.append(pts[0])
		_minimap.draw_polyline(pts, Color(1, 1, 1, 0.8), 1.2)


func _on_minimap_input(ev: InputEvent) -> void:
	var pos := Vector2.ZERO
	var button := 0
	if ev is InputEventMouseButton and ev.pressed:
		pos = ev.position
		button = ev.button_index
	elif ev is InputEventMouseMotion and (ev.button_mask & MOUSE_BUTTON_MASK_LEFT) != 0:
		pos = ev.position
		button = MOUSE_BUTTON_LEFT
	else:
		return
	if button == MOUSE_BUTTON_LEFT or button == MOUSE_BUTTON_RIGHT:
		minimap_clicked.emit(pos / MINIMAP_SIZE * world_size, button)
		_minimap.accept_event()
