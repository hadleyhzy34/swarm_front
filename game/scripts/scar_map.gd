extends SubViewport
## Persistent battle scars (docs/01_milestones/01_ENVIRONMENT_ART.md, phase 5): a 2048² texture over the whole map that
## shell impacts, burning wrecks and vehicle tracks are stamped into and that is never cleared.
##   R: churned earth (craters)   G: scorch   B: compacted tracks
## Stamps are drawn on the GPU: each new mark is a sprite with additive blending, rendered once into the
## uncleared viewport and freed straight after. The terrain and grass shaders read get_texture().
## Purely cosmetic: driven by the same events as effects.gd, so it only marks what the player saw.

const SIZE := 2048
const W_ROCKET := 2
const W_TANK := 3
const W_HOWITZER := 4

## Placeholder kind per unit type (0-2 infantry, 3 medium tank, 4 heavy tank, 5 artillery, 6 HQ).
var kinds := PackedInt32Array()

var _px_per_m := 1.0
var _canvas: Node2D
var _add := CanvasItemMaterial.new()
var _splat: ImageTexture
var _white: ImageTexture
var _live: Array[Node] = []
var _last_pos := {}   # unit id -> Vector2 where its last track segment ended


func setup(world_size: Vector2) -> void:
	size = Vector2i(SIZE, SIZE)
	transparent_bg = true                 # clears to 0 once, then accumulates
	disable_3d = true
	render_target_clear_mode = SubViewport.CLEAR_MODE_ONCE
	render_target_update_mode = SubViewport.UPDATE_ONCE
	_px_per_m = float(SIZE) / world_size.x
	_canvas = Node2D.new()
	_canvas.scale = Vector2(_px_per_m, _px_per_m)
	add_child(_canvas)
	_add.blend_mode = CanvasItemMaterial.BLEND_MODE_ADD
	_splat = _make_splat(128)
	var img := Image.create_empty(4, 4, false, Image.FORMAT_RGBA8)
	img.fill(Color.WHITE)
	_white = ImageTexture.create_from_image(img)
	RenderingServer.frame_post_draw.connect(_free_drawn)


## Shell and rocket impacts make craters and scorch. (Events: see SimWorld.take_shot_events.)
func add_shots(ev: PackedFloat32Array) -> void:
	for i in ev.size() / 8:
		var b := i * 8
		var p := Vector2(ev[b + 3], ev[b + 5])
		match int(ev[b + 6]):
			W_HOWITZER:
				_stamp(p, 3.2, Color(0.9, 0.0, 0.0))
				_stamp(p, 4.5, Color(0.0, 0.55, 0.0))
			W_TANK, W_ROCKET:
				_stamp(p, 1.4, Color(0.6, 0.0, 0.0))
				_stamp(p, 2.0, Color(0.0, 0.4, 0.0))


## Destroyed vehicles leave a burnt patch.
func add_deaths(ev: PackedFloat32Array) -> void:
	for i in ev.size() / 6:
		var b := i * 6
		var t := int(ev[b + 4])
		var k := kinds[t] if t < kinds.size() else 0
		if k >= 3:
			_stamp(Vector2(ev[b], ev[b + 2]), 5.0 if k != 5 else 3.0, Color(0.25, 0.8, 0.0))


## Tracked and wheeled vehicles press two lines into the ground as they move.
## ids/data: SimWorld.get_unit_ids() / get_unit_data() (stride 8: x, y, z, heading, hp, team, type, flags).
func add_tracks(ids: PackedInt64Array, data: PackedFloat32Array) -> void:
	var seen := {}
	for i in ids.size():
		var b := i * 8
		var t := int(data[b + 6])
		var k := kinds[t] if t < kinds.size() else 0
		if k < 3 or k > 5:
			continue
		var id := ids[i]
		seen[id] = true
		var p := Vector2(data[b], data[b + 2])
		if not _last_pos.has(id):
			_last_pos[id] = p
			continue
		var a: Vector2 = _last_pos[id]
		if a.distance_to(p) < 0.6:
			continue
		var dir := (p - a).normalized()
		var side := Vector2(-dir.y, dir.x)
		var gauge := 1.25 if k != 5 else 0.85
		var width := 0.55 if k != 5 else 0.25
		for s in [-1.0, 1.0]:
			var off: Vector2 = side * gauge * s
			_segment(a + off, p + off, width, Color(0.0, 0.0, 0.22))
		_last_pos[id] = p
	for id in _last_pos.keys():
		if not seen.has(id):
			_last_pos.erase(id)


func _stamp(p: Vector2, radius: float, col: Color) -> void:
	var s := Sprite2D.new()
	s.texture = _splat
	s.material = _add
	s.modulate = col
	s.position = p
	s.rotation = randf() * TAU
	s.scale = Vector2.ONE * (radius * 2.0 / _splat.get_width())
	_draw(s)


func _segment(a: Vector2, b: Vector2, width: float, col: Color) -> void:
	var s := Sprite2D.new()
	s.texture = _white
	s.material = _add
	s.modulate = col
	s.position = (a + b) * 0.5
	s.rotation = (b - a).angle()
	s.scale = Vector2(a.distance_to(b) + width * 0.5, width) / 4.0
	_draw(s)


func _draw(s: Node2D) -> void:
	_canvas.add_child(s)
	_live.append(s)
	render_target_update_mode = SubViewport.UPDATE_ONCE


## Stamps are in the texture after one draw; remove them so they are not added again.
func _free_drawn() -> void:
	for s in _live:
		s.queue_free()
	_live.clear()


## Soft radial splat with a ragged edge (white; the sprite's modulate picks the channels).
func _make_splat(n: int) -> ImageTexture:
	var img := Image.create_empty(n, n, false, Image.FORMAT_RGBA8)
	var noise := FastNoiseLite.new()
	noise.frequency = 0.08
	for y in n:
		for x in n:
			var d := Vector2(x + 0.5 - n * 0.5, y + 0.5 - n * 0.5) / (n * 0.5)
			var r := d.length() + (noise.get_noise_2d(x, y)) * 0.35
			var a := clampf(1.0 - smoothstep(0.35, 1.0, r), 0.0, 1.0)
			img.set_pixel(x, y, Color(1, 1, 1, a))
	return ImageTexture.create_from_image(img)
