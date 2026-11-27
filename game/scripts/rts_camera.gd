extends Node3D
## RTS camera rig. The rig sits on the ground focus point; the camera orbits it.
## Pan: arrows / screen edges / middle-drag / Option + two-finger scroll (trackpad)
## Zoom: mouse wheel / pinch / two-finger scroll up-down (trackpad) / Page Up, Page Down
## Rotate: Q / E

var min_dist := 22.0
var max_dist := 260.0
const EDGE_MARGIN := 6.0

var cam: Camera3D
var bounds := Rect2(0, 0, 320, 320)
var distance := 95.0
var target_distance := 95.0
var yaw := 0.0
var edge_scroll := true
var height_func: Callable  # (Vector2) -> float, ground height under the focus
var sun: DirectionalLight3D  # optional: its shadow range follows the zoom so shadows stay sharp up close

var _middle_drag := false
# Godot can deliver the same gesture twice in a frame (seen on 4.7); it already merges a frame's
# gestures into one event, so apply at most one pinch and one scroll gesture per frame.
var _magnify_frame := -1
var _pan_frame := -1


func _ready() -> void:
	cam = Camera3D.new()
	cam.fov = 42.0
	cam.near = 0.5
	cam.far = 3000.0
	add_child(cam)
	_apply()


func focus_on(p: Vector2) -> void:
	position.x = clampf(p.x, bounds.position.x, bounds.end.x)
	position.z = clampf(p.y, bounds.position.y, bounds.end.y)
	_apply()


func _process(dt: float) -> void:
	var move := Vector2.ZERO
	if Input.is_key_pressed(KEY_LEFT): move.x -= 1.0
	if Input.is_key_pressed(KEY_RIGHT): move.x += 1.0
	if Input.is_key_pressed(KEY_UP): move.y -= 1.0
	if Input.is_key_pressed(KEY_DOWN): move.y += 1.0
	if edge_scroll and DisplayServer.window_is_focused():
		var vp := get_viewport()
		var mp := vp.get_mouse_position()
		var size := vp.get_visible_rect().size
		if mp.x >= 0.0 and mp.y >= 0.0 and mp.x <= size.x and mp.y <= size.y:
			if mp.x < EDGE_MARGIN: move.x -= 1.0
			elif mp.x > size.x - EDGE_MARGIN: move.x += 1.0
			if mp.y < EDGE_MARGIN: move.y -= 1.0
			elif mp.y > size.y - EDGE_MARGIN: move.y += 1.0
	if Input.is_key_pressed(KEY_Q): yaw += 1.6 * dt
	if Input.is_key_pressed(KEY_E): yaw -= 1.6 * dt
	if Input.is_key_pressed(KEY_PAGEUP): _zoom(1.0 - 1.8 * dt)   # zoom in
	if Input.is_key_pressed(KEY_PAGEDOWN): _zoom(1.0 + 1.8 * dt)  # zoom out

	if move != Vector2.ZERO:
		_pan(move.normalized() * distance * 1.1 * dt)
	distance = lerpf(distance, target_distance, clampf(dt * 10.0, 0.0, 1.0))
	_apply()


func _pan(screen_delta: Vector2) -> void:
	var right := Vector3(cos(yaw), 0.0, -sin(yaw))
	var fwd := Vector3(-sin(yaw), 0.0, -cos(yaw))
	var d := right * screen_delta.x - fwd * screen_delta.y
	position.x = clampf(position.x + d.x, bounds.position.x, bounds.end.x)
	position.z = clampf(position.z + d.z, bounds.position.y, bounds.end.y)


func _apply() -> void:
	if height_func.is_valid():
		position.y = lerpf(position.y, height_func.call(Vector2(position.x, position.z)), 0.2)
	# Lower, more cinematic pitch when zoomed in; steeper overview when zoomed out.
	var t := clampf((distance - min_dist) / (max_dist - min_dist), 0.0, 1.0)
	var pitch := deg_to_rad(lerpf(38.0, 64.0, t))
	rotation = Vector3(0.0, yaw, 0.0)
	if cam:
		cam.position = Vector3(0.0, sin(pitch) * distance, cos(pitch) * distance)
		cam.rotation = Vector3(-pitch, 0.0, 0.0)
	if sun:
		sun.directional_shadow_max_distance = distance * 1.6 + 30.0


func _zoom(factor: float) -> void:
	target_distance = clampf(target_distance * factor, min_dist, max_dist)


func _unhandled_input(event: InputEvent) -> void:
	# macOS trackpads / Magic Mouse send gestures instead of wheel clicks.
	if event is InputEventMagnifyGesture:  # pinch: spread fingers = zoom in
		if _magnify_frame == Engine.get_process_frames():
			return
		_magnify_frame = Engine.get_process_frames()
		_zoom(1.0 / maxf(0.05, (event as InputEventMagnifyGesture).factor))
		return
	if event is InputEventPanGesture:  # two-finger scroll
		var pg := event as InputEventPanGesture
		if _pan_frame == Engine.get_process_frames():
			return
		_pan_frame = Engine.get_process_frames()
		if pg.alt_pressed:
			_pan(pg.delta * distance * 0.01)  # Option + two fingers: move the camera
		else:
			_zoom(1.0 + clampf(pg.delta.y, -5.0, 5.0) * 0.04)  # up/down = zoom
		return
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed:
			_zoom(0.88)
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed:
			_zoom(1.12)
		elif mb.button_index == MOUSE_BUTTON_MIDDLE:
			_middle_drag = mb.pressed
	elif event is InputEventMouseMotion and _middle_drag:
		var mm := event as InputEventMouseMotion
		_pan(-mm.relative * distance * 0.0022)
