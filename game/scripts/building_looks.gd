class_name BuildingLooks
extends RefCounted
## Gives every building its own look (docs/02_tutorials/02_MAPS.md, "Building styles").
##
## A style (game/data/building_styles/<name>.json) says what a kind of building *can* look like: weighted
## wall and roof materials, colour palettes, roof shapes, pitch, chimneys, shutters, window rhythm and how
## weathered it is. Each building rolls a concrete look from its style with its own seed (unique per map, from
## the sim), so the same map always looks the same and no two buildings are identical. A look that comes out
## too close to a neighbour's (within NEIGHBOUR_M) is re-rolled, so a street never repeats.
## Annexes copy their main building's look; a church tower gets the style's tower roof.

const DIR := "res://data/building_styles/"
const NEIGHBOUR_M := 30.0
const MIN_DIFFERENCE := 0.5
const MAX_REROLLS := 8
const TEXELS := 7   # per building in the look texture (layout: pack())

# Texture-array slices of building.gdshader.
const SLICE := {"plaster": 0, "brick": 1, "stone": 2, "clay": 3, "slate": 4, "wood": 5}
const KIND := {"house": 0, "barn": 1, "church": 2}

var styles := {}       # name -> Dictionary
var errors: Array[String] = []


static func load_all() -> BuildingLooks:
	var bl := BuildingLooks.new()
	for f in DirAccess.get_files_at(DIR):
		if not f.ends_with(".json"):
			continue
		var d = JSON.parse_string(FileAccess.get_file_as_string(DIR + f))
		if d is Dictionary:
			bl.styles[f.get_basename()] = d
		else:
			bl.errors.append("%s: not a JSON object" % f)
	return bl


## buildings: Array of {pos: Vector2, style: String, seed: int, group: int, role: int} in prop order
## (group = index of the main building in that same array). Returns one look Dictionary per building.
func resolve(buildings: Array) -> Array:
	var looks: Array = []
	looks.resize(buildings.size())
	var placed: Array[int] = []   # main buildings resolved so far
	for i in buildings.size():
		var b: Dictionary = buildings[i]
		if int(b.role) != 0:
			continue
		var style := _style(String(b.style))
		var look := {}
		for attempt in MAX_REROLLS:
			look = roll(style, int(b.seed), attempt)
			if not _clashes(look, b.pos, placed, buildings, looks):
				break
		look["style"] = String(b.style)
		looks[i] = look
		placed.append(i)
	for i in buildings.size():   # annexes and towers follow their main building
		var b: Dictionary = buildings[i]
		if int(b.role) == 0:
			continue
		var main: Dictionary = looks[int(b.group)] if looks[int(b.group)] != null else roll(_style(String(b.style)), int(b.seed), 0)
		var look := main.duplicate()
		look.chimneys = 0
		if int(b.role) == 2:   # tower
			var style := _style(String(b.style))
			look.roof_shape = String(style.get("tower_roof", "pyramid"))
			var tp: Array = style.get("tower_pitch", [2.0, 2.6])
			look.pitch = lerpf(float(tp[0]), float(tp[1]), fposmod(float(b.seed) * 0.000137, 1.0))
		else:
			look.pitch = float(main.pitch) * 0.9
		looks[i] = look
	return looks


## One concrete look from a style. Deterministic in (style, seed, attempt).
func roll(style: Dictionary, seed: int, attempt: int) -> Dictionary:
	var rng := RandomNumberGenerator.new()
	rng.seed = hash([seed, attempt])
	var wall := _weighted(rng, style.get("walls", {"plaster": 1.0}))
	var roof := _weighted(rng, style.get("roof", {"clay": 1.0}))
	var jitter := float(style.get("color_jitter", 0.05))
	var look := {
		"kind": String(style.get("kind", "house")),
		"wall": wall,
		"wall_color": _colour(rng, style.get(wall + "_colors", ["#ffffff"]), jitter),
		"roof": roof,
		"roof_color": _colour(rng, style.get(roof + "_colors", ["#ffffff"]), jitter * 0.6),
		"roof_shape": _weighted(rng, style.get("roof_shapes", {"gable": 1.0})),
		"pitch": _range(rng, style.get("pitch", [0.4, 0.55])),
		"chimneys": _int_range(rng, style.get("chimneys", [0, 2])),
		"shutters": rng.randf() < float(style.get("shutters", 0.5)),
		"shutter_color": _colour(rng, style.get("shutter_colors", ["#3f5a42"]), jitter),
		"frame_color": _colour(rng, style.get("frame_colors", ["#ece9e1"]), jitter * 0.5),
		"door_color": _colour(rng, style.get("door_colors", ["#4a3020"]), jitter),
		"window_spacing": _range(rng, style.get("window_spacing", [2.1, 2.7])),
		"storey_height": _range(rng, style.get("storey_height", [2.5, 2.9])),
		"window_w": _range(rng, style.get("window_size", [[0.8, 1.0], [1.0, 1.3]])[0]),
		"window_h": _range(rng, style.get("window_size", [[0.8, 1.0], [1.0, 1.3]])[1]),
		"plaster_loss": _range(rng, style.get("plaster_loss", [0.1, 0.6])),
		"grime": _range(rng, style.get("grime", [0.2, 0.8])),
		"moss": _range(rng, style.get("moss", [0.0, 0.8])),
		"noise": rng.randf(),
	}
	return look


## How different two looks are to the eye (0 = identical). Material changes count most, then colours.
func difference(a: Dictionary, b: Dictionary) -> float:
	var d := 0.0
	d += 1.0 if a.wall != b.wall else 0.0
	d += _rgb_dist(a.wall_color, b.wall_color) * 4.0
	d += 0.6 if a.roof != b.roof else 0.0
	d += _rgb_dist(a.roof_color, b.roof_color) * 2.0
	d += 0.4 if a.roof_shape != b.roof_shape else 0.0
	d += 0.4 if a.shutters != b.shutters else (_rgb_dist(a.shutter_color, b.shutter_color) * 2.0 if a.shutters else 0.0)
	d += absf(float(a.window_spacing) - float(b.window_spacing)) * 0.5
	return d


## A short text fingerprint of what you can see of a look (not its noise seed), for uniqueness checks
## (tools/check_maps.sh).
func signature(look: Dictionary) -> String:
	var c: Color = look.wall_color
	var r: Color = look.roof_color
	var sh: Color = look.shutter_color
	return "%s %.3f,%.3f,%.3f %s %.3f,%.3f,%.3f %s %.2f %d %s %.2f,%.2f,%.2f %.2f" % [look.wall, c.r, c.g, c.b, look.roof, r.r, r.g, r.b,
		look.roof_shape, look.pitch, look.chimneys, look.shutters, sh.r, sh.g, sh.b, look.window_spacing]


## Look table for building.gdshader: one row per building, TEXELS RGBA-float texels (all colours linear):
##   0 wall colour, wall slice   1 roof colour, roof slice   2 shutter colour, has shutters
##   3 frame colour, plaster loss   4 door colour, kind   5 window spacing, storey height, window w, window h
##   6 grime, moss, noise seed, -
func pack(looks: Array) -> ImageTexture:
	var img := Image.create_empty(TEXELS, maxi(1, looks.size()), false, Image.FORMAT_RGBAF)
	for i in looks.size():
		var l: Dictionary = looks[i]
		var row := [
			_with_a(l.wall_color, SLICE.get(l.wall, 0)),
			_with_a(l.roof_color, SLICE.get(l.roof, 3)),
			_with_a(l.shutter_color, 1.0 if l.shutters else 0.0),
			_with_a(l.frame_color, l.plaster_loss),
			_with_a(l.door_color, KIND.get(l.kind, 0)),
			Color(l.window_spacing, l.storey_height, l.window_w, l.window_h),
			Color(l.grime, l.moss, l.noise, 0.0),
		]
		for k in TEXELS:
			img.set_pixel(k, i, row[k])
	return ImageTexture.create_from_image(img)


func _style(name: String) -> Dictionary:
	if styles.has(name):
		return styles[name]
	if not ("unknown style '%s'" % name) in errors:
		errors.append("unknown style '%s' (no %s%s.json): using 'village'" % [name, DIR, name])
	return styles.get("village", {})


func _clashes(look: Dictionary, pos: Vector2, placed: Array[int], buildings: Array, looks: Array) -> bool:
	for j in placed:
		if (buildings[j].pos as Vector2).distance_to(pos) < NEIGHBOUR_M and difference(look, looks[j]) < MIN_DIFFERENCE:
			return true
	return false


func _weighted(rng: RandomNumberGenerator, weights: Dictionary) -> String:
	var total := 0.0
	for k in weights:
		total += float(weights[k])
	var x := rng.randf() * total
	for k in weights:
		x -= float(weights[k])
		if x <= 0.0:
			return String(k)
	return String(weights.keys()[0])


## A palette colour (sRGB hex) nudged in hue/saturation/value, returned linear.
func _colour(rng: RandomNumberGenerator, palette: Array, jitter: float) -> Color:
	var c := Color.html(String(palette[rng.randi_range(0, palette.size() - 1)]))
	c = Color.from_hsv(fposmod(c.h + rng.randf_range(-jitter, jitter) * 0.3, 1.0), clampf(c.s + rng.randf_range(-jitter, jitter), 0.0, 1.0),
		clampf(c.v + rng.randf_range(-jitter, jitter), 0.0, 1.0))
	return c.srgb_to_linear()


func _range(rng: RandomNumberGenerator, r: Array) -> float:
	return rng.randf_range(float(r[0]), float(r[1]))


func _int_range(rng: RandomNumberGenerator, r: Array) -> int:
	return rng.randi_range(int(r[0]), int(r[1]))


func _rgb_dist(a: Color, b: Color) -> float:
	return absf(a.r - b.r) + absf(a.g - b.g) + absf(a.b - b.b)


func _with_a(c: Color, a: float) -> Color:
	return Color(c.r, c.g, c.b, a)
