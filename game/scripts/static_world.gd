extends Node3D
## Static scenery built from the sim's props (docs/01_milestones/01_ENVIRONMENT_ART.md, phases 4-5).
##
## Houses are assembled from a small procedural kit (open wall box, gable roof, hip roof, chimney), one
## MultiMesh per kit piece, each instance scaled to its sim footprint; building.gdshader adds the
## real-size detail (windows, doors, shutters, plinth, weathering). Bridges are built once per bridge from
## SimWorld.get_bridges(). Trees are card trees of four species, grass is chunked clutter (phase 5).
##
## The sim box stays the truth: walls cover exactly the footprint and height of each Building prop.

const BUILDING_SHADER := preload("res://shaders/building.gdshader")
const FOLIAGE_SHADER := preload("res://shaders/foliage.gdshader")
const GRASS_SHADER := preload("res://shaders/grass.gdshader")
const BUILDING_ALBEDO := preload("res://assets/props/building_albedo_height.png")
const BUILDING_NORMAL := preload("res://assets/props/building_normal_rough_ao.png")

const BASE_SINK := 1.2       # walls start this far below the lowest footprint corner (keep in sync with the shader)
const GABLE_OVERHANG := 0.04 # fractions of the roof length / span (kit pieces are unit-sized)
const EAVE_OVERHANG := 0.07
const TRIM := 0.05
const GRASS_FADE_M := Vector2(42.0, 60.0)  # grass shrinks away over this camera distance
const HIP_RIDGE := 0.2       # half length of a hip roof's ridge, fraction of the roof length
# Roof face tags in UV.x (see building.gdshader).
const TAG_ROOF := 0.0
const TAG_TRIM := 1.0
const TAG_GABLE := 2.0
# Building texture array slices.
const STONE := 2
const WOOD := 5

const PROP_STRIDE := 12      # SimWorld.get_props()

var _make_material: Callable  # (Shader) -> ShaderMaterial with fog of war bound (main.gd)
var _water_level := 0.0
var _look_tex: ImageTexture
var looks: Array = []         # resolved building looks, in building order (see buildings_from_props)


## damage_preview: give every house a random damage level (the sim has no damage state yet).
## scar_tex: the battle-scar map (scar_map.gd), so grass disappears from craters and tracks.
func build(sim: Object, make_material: Callable, scar_tex: Texture2D, damage_preview := false) -> void:
	_make_material = make_material
	_water_level = float(sim.get_map_info()["water_level"])
	var buildings := buildings_from_props(sim)
	var lib := BuildingLooks.load_all()
	looks = lib.resolve(buildings)
	for e in lib.errors:
		push_warning("building styles: " + e)
	_look_tex = lib.pack(looks)
	_build_houses(buildings, damage_preview)
	_build_bridges(sim.get_bridges())
	_build_trees(trees_from_props(sim))
	_build_low_cover(sim)
	_build_grass(sim, scar_tex)


## Building props as {pos: Vector2, ground: float, size: Vector3 (x, wall height, z), style, seed, group, role};
## group is an index into the returned array. Shared with game/tools/check_maps.gd.
static func buildings_from_props(sim: Object) -> Array:
	var props: PackedFloat32Array = sim.get_props()
	var styles: PackedStringArray = sim.get_map_info()["styles"]
	var out: Array = []
	var index_of := {}   # prop index -> building index
	for i in props.size() / PROP_STRIDE:
		var b := i * PROP_STRIDE
		if int(props[b]) != 1:
			continue
		index_of[i] = out.size()
		out.append({"pos": Vector2(props[b + 1], props[b + 3]), "ground": props[b + 2],
			"size": Vector3(props[b + 4], props[b + 5], props[b + 6]), "style": styles[int(props[b + 8])],
			"seed": int(props[b + 9]), "group": int(props[b + 10]), "role": int(props[b + 11])})
	for d in out:
		d.group = index_of.get(d.group, out.find(d))
	return out


## Tree props as [position, size, rotation, mix] (mix: the forest's tree style).
static func trees_from_props(sim: Object) -> Array:
	var props: PackedFloat32Array = sim.get_props()
	var styles: PackedStringArray = sim.get_map_info()["styles"]
	var out: Array = []
	for i in props.size() / PROP_STRIDE:
		var b := i * PROP_STRIDE
		if int(props[b]) == 0:
			out.append([Vector3(props[b + 1], props[b + 2], props[b + 3]), Vector3(props[b + 4], props[b + 5], props[b + 6]),
				props[b + 7], styles[int(props[b + 8])]])
	return out


# --- Houses --------------------------------------------------------------------------------------

func _build_houses(houses: Array, damage_preview: bool) -> void:
	var walls := _multimesh(_wall_mesh(), houses.size(), 0)
	var roofs := {"gable": [], "hip": [], "pyramid": []}
	var chimneys: Array = []
	for i in houses.size():
		var h: Dictionary = houses[i]
		var look: Dictionary = looks[i]
		var s: Vector3 = h.size  # footprint x, wall height, footprint z
		var p := Vector3(h.pos.x, h.ground, h.pos.y)
		var damage := fposmod(float(h.seed) * 0.000731, 1.0) if damage_preview else 0.0
		var col := Color(damage, s.y / 20.0, 0.0, 1.0)

		walls.set_instance_transform(i, Transform3D(Basis().scaled(Vector3(s.x, s.y + BASE_SINK, s.z)), p - Vector3(0, BASE_SINK, 0)))
		walls.set_instance_custom_data(i, Color(s.x, s.y + BASE_SINK, s.z, i))
		walls.set_instance_color(i, col)

		# Roof: shape and pitch from the look, ridge along the longer side.
		var along_x := s.x >= s.z
		var length := s.x if along_x else s.z
		var span := s.z if along_x else s.x
		var rh := span * float(look.pitch)
		var basis := Basis() if along_x else Basis(Vector3.UP, PI * 0.5)
		var shape := String(look.roof_shape)
		if not roofs.has(shape):
			shape = "gable"
		var roof_xf := Transform3D(basis * Basis().scaled(Vector3(length, rh, span)), p + Vector3(0, s.y, 0))
		roofs[shape].append([roof_xf, Color(length, rh, span, i), col])

		# Chimneys on the ridge.
		var count := int(look.chimneys)
		var ridge_half := (0.5 if shape == "gable" else HIP_RIDGE) * length
		var k := fposmod(float(h.seed) * 0.00113, 1.0)
		for c in count:
			var along := (0.0 if count == 1 else (-0.6 if c == 0 else 0.6)) * ridge_half + (k - 0.5) * 0.4 * ridge_half
			var side := span * 0.12 * (1.0 if fposmod(k * 7.7, 1.0) < 0.5 else -1.0)
			var hh := rh * 0.55 + 0.9
			var base := p + Vector3(0, s.y, 0) + basis * Vector3(along, rh * 0.45, side)
			chimneys.append([Transform3D(basis * Basis().scaled(Vector3(0.6, hh, 0.6)), base), Color(0.6, hh, 0.6, i), col])

	for group in [[_gable_roof_mesh(), roofs.gable, 1], [_hip_roof_mesh(HIP_RIDGE), roofs.hip, 1],
			[_hip_roof_mesh(0.0), roofs.pyramid, 1], [_chimney_mesh(), chimneys, 2]]:
		var list: Array = group[1]
		if list.is_empty():
			continue
		var mm := _multimesh(group[0], list.size(), group[2])
		for i in list.size():
			mm.set_instance_transform(i, list[i][0])
			mm.set_instance_custom_data(i, list[i][1])
			mm.set_instance_color(i, list[i][2])


func _seed(p: Vector3) -> float:
	return fposmod(sin(p.x * 12.9898 + p.z * 78.233) * 43758.5453, 1.0)


func _multimesh(mesh: Mesh, count: int, part: int) -> MultiMesh:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	mm.use_custom_data = true
	mm.mesh = mesh
	mm.instance_count = count
	var inst := MultiMeshInstance3D.new()
	inst.multimesh = mm
	inst.material_override = _building_material(part)
	add_child(inst)
	return mm


func _building_material(part: int) -> ShaderMaterial:
	var m: ShaderMaterial = _make_material.call(BUILDING_SHADER)
	m.set_shader_parameter("part", part)
	m.set_shader_parameter("albedo_height", BUILDING_ALBEDO)
	m.set_shader_parameter("normal_rough_ao", BUILDING_NORMAL)
	m.set_shader_parameter("base_sink", BASE_SINK)
	m.set_shader_parameter("water_level", _water_level)
	m.set_shader_parameter("look_tex", _look_tex)
	return m


# --- Kit pieces (unit-sized; x/z in [-0.5, 0.5], y up) --------------------------------------------

## Open box: four walls from y = 0 to 1, no top or bottom.
func _wall_mesh() -> ArrayMesh:
	var mb := MeshBuilder.new()
	for n in [Vector3.RIGHT, Vector3.LEFT, Vector3.BACK, Vector3.FORWARD]:
		var side: Vector3 = Vector3(-n.z, 0, n.x) * 0.5
		var c: Vector3 = n * 0.5
		mb.quad(c - side, c + side, c + side + Vector3.UP, c - side + Vector3.UP, n)
	return mb.commit()


## Gable roof, ridge along x at y = 1, wall top at y = 0, with overhangs, trim and gable triangles.
func _gable_roof_mesh() -> ArrayMesh:
	var mb := MeshBuilder.new()
	var l := 0.5 + GABLE_OVERHANG
	var e := 0.5 + EAVE_OVERHANG
	var ye := 1.0 - e / 0.5
	var t := Vector3(0, TRIM, 0)
	for sz in [-1.0, 1.0]:
		var ra := Vector3(-l, 1, 0)
		var rb := Vector3(l, 1, 0)
		var eb := Vector3(l, ye, sz * e)
		var ea := Vector3(-l, ye, sz * e)
		var up := Vector3(0, 1, 2.0 * sz).normalized()
		mb.quad(ra, rb, eb, ea, up, TAG_ROOF)
		mb.quad(ra - t, rb - t, eb - t, ea - t, -up, TAG_TRIM)                                  # soffit
		mb.quad(ea, eb, eb - t, ea - t, Vector3(0, 0, sz), TAG_TRIM)                             # fascia
		for sx in [-1.0, 1.0]:
			var r := Vector3(sx * l, 1, 0)
			var ee := Vector3(sx * l, ye, sz * e)
			mb.quad(r, ee, ee - t, r - t, Vector3(sx, 0, 0), TAG_TRIM)                          # barge board
	for sx in [-1.0, 1.0]:
		mb.tri(Vector3(sx * 0.5, 0, -0.5), Vector3(sx * 0.5, 0, 0.5), Vector3(sx * 0.5, 1.0 - TRIM, 0), Vector3(sx, 0, 0), TAG_GABLE)
	return mb.commit()


## Hip roof: short ridge, four slopes, flat soffit under the eaves. ridge = 0: a pyramid (church towers).
func _hip_roof_mesh(ridge: float) -> ArrayMesh:
	var mb := MeshBuilder.new()
	var l := 0.5 + EAVE_OVERHANG
	var e := 0.5 + EAVE_OVERHANG
	var ye := 1.0 - e / 0.5
	var t := Vector3(0, TRIM, 0)
	var r0 := Vector3(-ridge, 1, 0)
	var r1 := Vector3(ridge, 1, 0)
	for sz in [-1.0, 1.0]:
		mb.quad(r0, r1, Vector3(l, ye, sz * e), Vector3(-l, ye, sz * e), Vector3(0, 1, 2.0 * sz).normalized(), TAG_ROOF)
		mb.quad(Vector3(-l, ye, sz * e), Vector3(l, ye, sz * e), Vector3(l, ye, sz * e) - t, Vector3(-l, ye, sz * e) - t, Vector3(0, 0, sz), TAG_TRIM)
	for sx in [-1.0, 1.0]:
		var r := r1 if sx > 0 else r0
		var n := Vector3(sx * (1.0 - ye), (l - ridge), 0).normalized()
		mb.tri(r, Vector3(sx * l, ye, e), Vector3(sx * l, ye, -e), n, TAG_ROOF)
		mb.quad(Vector3(sx * l, ye, -e), Vector3(sx * l, ye, e), Vector3(sx * l, ye, e) - t, Vector3(sx * l, ye, -e) - t, Vector3(sx, 0, 0), TAG_TRIM)
	mb.quad(Vector3(-l, ye, -e) - t, Vector3(l, ye, -e) - t, Vector3(l, ye, e) - t, Vector3(-l, ye, e) - t, Vector3.DOWN, TAG_TRIM)
	return mb.commit()


func _chimney_mesh() -> ArrayMesh:
	var mb := MeshBuilder.new()
	mb.box(Transform3D(Basis(), Vector3(0, 0.5, 0)), Vector3.ONE, 0.0, 1.0)
	return mb.commit()


# --- Bridges -------------------------------------------------------------------------------------

## One mesh per bridge, in metres, along local +x. Stone (village) or timber.
func _build_bridges(data: PackedFloat32Array) -> void:
	for i in data.size() / 7:
		var b := i * 7
		var a := Vector2(data[b], data[b + 1])
		var e := Vector2(data[b + 2], data[b + 3])
		var hw := data[b + 4]
		var deck := data[b + 5]
		var stone := data[b + 6] > 0.5
		var dir := (e - a).normalized()
		var span := a.distance_to(e) + 1.0  # the run is sampled on cell centres; cover the cell edges
		var mb := MeshBuilder.new()
		if stone:
			_stone_bridge(mb, span, hw, deck)
		else:
			_timber_bridge(mb, span, hw, deck)
		var mi := MeshInstance3D.new()
		mi.mesh = mb.commit()
		var start := a - dir * 0.5
		mi.transform = Transform3D(Basis(Vector3.UP, -atan2(dir.y, dir.x)), Vector3(start.x, 0, start.y))
		mi.material_override = _building_material(3)
		add_child(mi)


func _stone_bridge(mb: MeshBuilder, span: float, hw: float, deck: float) -> void:
	var ext := 1.6  # onto each bank
	var bed := -1.4
	var parapet := 0.35
	var arches := maxi(2, roundi(span / 4.5))
	var pier := 0.9
	var aw := (span - pier * float(arches - 1)) / float(arches)  # arch clear width
	var crown := deck - 0.3
	var spring := -0.5
	var n := 48
	# Underside of the bridge as a function of x: arch curves, piers and abutments reach the bed.
	var under := func(x: float) -> float:
		if x < 0.0 or x > span:
			return bed
		var k := fposmod(x, aw + pier)
		if k > aw:
			return bed
		var r := (k - aw * 0.5) / (aw * 0.5)
		return spring + (crown - spring) * sqrt(maxf(1.0 - r * r, 0.0))
	var x0 := -ext
	var x1 := span + ext
	for side in [-1.0, 1.0]:
		var z: float = side * hw
		var nrm := Vector3(0, 0, side)
		for j in n:
			var xa := lerpf(x0, x1, float(j) / n)
			var xb := lerpf(x0, x1, float(j + 1) / n)
			mb.quad(Vector3(xa, deck, z), Vector3(xb, deck, z), Vector3(xb, under.call(xb), z), Vector3(xa, under.call(xa), z), nrm, STONE, 0.9)
		# Parapet wall.
		mb.box(Transform3D(Basis(), Vector3((x0 + x1) * 0.5, deck + 0.35, z - side * parapet * 0.5)), Vector3(x1 - x0, 0.7, parapet), STONE, 1.0)
		# Cutwaters on the piers.
		for p in arches - 1:
			var px := aw * float(p + 1) + pier * (float(p) + 0.5)
			var tip := Vector3(px, 0.0, z + side * 0.9)
			var l := Vector3(px - pier * 0.5, 0.0, z)
			var r := Vector3(px + pier * 0.5, 0.0, z)
			for pair in [[l, tip], [tip, r]]:
				var p0: Vector3 = pair[0]
				var p1: Vector3 = pair[1]
				var fn := (p1 - p0).cross(Vector3.UP).normalized()
				if fn.dot(Vector3(0, 0, side)) < 0.0:
					fn = -fn
				mb.quad(p0 + Vector3(0, 0.25, 0), p1 + Vector3(0, 0.25, 0), p1 + Vector3(0, bed, 0), p0 + Vector3(0, bed, 0), fn, STONE, 0.85)
			mb.tri(l + Vector3(0, 0.25, 0), tip + Vector3(0, 0.25, 0), r + Vector3(0, 0.25, 0), Vector3.UP, STONE, 1.0)
	# Arch soffits (barrel vaults).
	for j in n:
		var xa := lerpf(0.0, span, float(j) / n)
		var xb := lerpf(0.0, span, float(j + 1) / n)
		var ya: float = under.call(xa)
		var yb: float = under.call(xb)
		if ya <= bed + 0.01 and yb <= bed + 0.01:
			continue
		var tang := Vector3(xb - xa, yb - ya, 0).normalized()
		var nn := Vector3(tang.y, -tang.x, 0)  # facing down / into the arch opening
		mb.quad(Vector3(xa, ya, -hw), Vector3(xb, yb, -hw), Vector3(xb, yb, hw), Vector3(xa, ya, hw), nn, STONE, 0.45)
	# Deck surface between the parapets.
	mb.quad(Vector3(x0, deck, -hw + parapet), Vector3(x1, deck, -hw + parapet), Vector3(x1, deck, hw - parapet), Vector3(x0, deck, hw - parapet), Vector3.UP, STONE, 1.0)


func _timber_bridge(mb: MeshBuilder, span: float, hw: float, deck: float) -> void:
	var ext := 1.2
	var x0 := -ext
	var x1 := span + ext
	var bed := -1.5
	# Plank deck.
	mb.box(Transform3D(Basis(), Vector3((x0 + x1) * 0.5, deck - 0.08, 0)), Vector3(x1 - x0, 0.16, hw * 2.0), WOOD, 1.0)
	# Stringers under the deck.
	for z in [-hw + 0.5, 0.0, hw - 0.5]:
		mb.box(Transform3D(Basis(), Vector3((x0 + x1) * 0.5, deck - 0.34, z)), Vector3(x1 - x0, 0.36, 0.26), WOOD, 0.6)
	# Trestle bents every ~3 m: posts, cap beam, cross bracing.
	var bents := maxi(2, roundi(span / 3.0))
	for k in bents + 1:
		var x := span * float(k) / float(bents)
		var top := deck - 0.52
		for z in [-hw + 0.4, -hw * 0.33, hw * 0.33, hw - 0.4]:
			mb.box(Transform3D(Basis(), Vector3(x, (top + bed) * 0.5, z)), Vector3(0.26, top - bed, 0.26), WOOD, 0.75)
		mb.box(Transform3D(Basis(), Vector3(x, top - 0.12, 0)), Vector3(0.3, 0.24, hw * 2.0 - 0.4), WOOD, 0.7)
		var brace_len := sqrt(pow(hw * 2.0 - 0.8, 2.0) + pow(top - 0.2 - (bed + 0.6), 2.0))
		var ang := atan2(top - 0.2 - (bed + 0.6), hw * 2.0 - 0.8)
		for sgn in [-1.0, 1.0]:
			var bas := Basis(Vector3.RIGHT, sgn * ang)
			mb.box(Transform3D(bas, Vector3(x + 0.18 * sgn, (top - 0.2 + bed + 0.6) * 0.5, 0)), Vector3(0.12, 0.18, brace_len), WOOD, 0.7)
	# Railings: posts every 2 m, top and mid rail.
	for side in [-1.0, 1.0]:
		var z: float = side * (hw - 0.1)
		var posts := maxi(2, roundi((x1 - x0) / 2.0))
		for k in posts + 1:
			var x := lerpf(x0 + 0.1, x1 - 0.1, float(k) / float(posts))
			mb.box(Transform3D(Basis(), Vector3(x, deck + 0.5, z)), Vector3(0.14, 1.0, 0.14), WOOD, 1.0)
		for y in [deck + 0.95, deck + 0.5]:
			mb.box(Transform3D(Basis(), Vector3((x0 + x1) * 0.5, y, z)), Vector3(x1 - x0, 0.1, 0.08), WOOD, 1.0)


# --- Trees and grass (phase 5) --------------------------------------------------------------------

enum { SPRUCE, PINE, OAK, BIRCH }
const LEAF := 0.0
const NEEDLE := 1.0
const BARK := 2.0
const BIRCH_BARK := 3.0
const SPECIES_COLOR := [Color(0.020, 0.042, 0.024), Color(0.032, 0.050, 0.022), Color(0.048, 0.080, 0.020), Color(0.080, 0.105, 0.026)]  # linear

## Forest props become four species of card trees, clumped (conifer stands vs broadleaf groves).
func _build_trees(trees: Array) -> void:
	var meshes := [_spruce_mesh(), _pine_mesh(), _broadleaf_mesh(2.6, 2.2, 5.6, 40, 0.28, 3.0, BARK), _broadleaf_mesh(1.5, 2.3, 5.4, 26, 0.13, 3.4, BIRCH_BARK)]
	var lists := [[], [], [], []]
	for e in trees:
		var p: Vector3 = e[0]
		var r := _seed(p)
		var sp: int
		match String(e[3]):   # the forest's tree mix (map file: terrain.forest_style / areas[].style)
			"conifer":
				sp = SPRUCE if r < 0.7 else PINE
			"broadleaf":
				sp = OAK if r < 0.75 else BIRCH
			"birch":
				sp = BIRCH if r < 0.8 else OAK
			_:   # mixed: conifer stands and broadleaf groves in ~22 m patches
				var stand := fposmod(sin(floor(p.x / 22.0) * 7.31 + floor(p.z / 22.0) * 3.17) * 437.5, 1.0)
				if stand < 0.55:
					sp = SPRUCE if r < 0.7 else (PINE if r < 0.9 else BIRCH)
				elif stand < 0.75:
					sp = PINE if r < 0.6 else SPRUCE
				else:
					sp = OAK if r < 0.65 else (BIRCH if r < 0.85 else SPRUCE)
		lists[sp].append(e)
	for sp in 4:
		var list: Array = lists[sp]
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true
		mm.use_custom_data = true
		mm.mesh = meshes[sp]
		mm.instance_count = list.size()
		var inst := MultiMeshInstance3D.new()
		inst.multimesh = mm
		inst.material_override = _make_material.call(FOLIAGE_SHADER)
		add_child(inst)
		var base: Color = SPECIES_COLOR[sp]
		for i in list.size():
			var e: Array = list[i]
			var s: Vector3 = e[1]
			var k: float = s.y / 7.0 * (0.9 + 0.25 * fposmod(_seed(e[0]) * 13.0, 1.0))
			mm.set_instance_transform(i, Transform3D(Basis(Vector3.UP, e[2]).scaled(Vector3.ONE * k), e[0]))
			var v := 0.8 + 0.4 * fposmod(_seed(e[0]) * 29.0, 1.0)
			mm.set_instance_color(i, Color(base.r * v, base.g * v, base.b * v * 0.9))
			mm.set_instance_custom_data(i, Color(fposmod(_seed(e[0]) * 7.0, 1.0), 0, 0, 0))


# --- Low cover: hedgerows and stone walls (placeholder boxes; the sim uses the same boxes for aimed rays) -------

const PROP_WALL := 3
const PROP_HEDGE := 4
const COVER_SINK := 0.3   # the sim's ray box starts this far below the ground at the wall's lowest end


func _build_low_cover(sim: Object) -> void:
	var props: PackedFloat32Array = sim.get_props()
	var lists := {PROP_WALL: [], PROP_HEDGE: []}
	for i in props.size() / PROP_STRIDE:
		var b := i * PROP_STRIDE
		var kind := int(props[b])
		if lists.has(kind):
			lists[kind].append(b)
	for kind in lists:
		var list: Array = lists[kind]
		if list.is_empty():
			continue
		var mat := StandardMaterial3D.new()
		mat.vertex_color_use_as_albedo = true
		mat.vertex_color_is_srgb = true
		mat.roughness = 1.0 if kind == PROP_HEDGE else 0.9
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true
		mm.mesh = BoxMesh.new()
		mm.instance_count = list.size()
		var inst := MultiMeshInstance3D.new()
		inst.multimesh = mm
		inst.material_override = mat
		add_child(inst)
		for i in list.size():
			var b: int = list[i]
			var g := props[b + 2]
			var size := Vector3(props[b + 4], props[b + 5] + COVER_SINK, props[b + 6])  # length, height, thickness
			var basis := Basis(Vector3.UP, -props[b + 7]).scaled(size)
			var p := Vector3(props[b + 1], g - COVER_SINK + size.y * 0.5, props[b + 3])
			mm.set_instance_transform(i, Transform3D(basis, p))
			var v := 0.85 + 0.3 * _seed(p)
			var col := Color(0.20, 0.30, 0.13) if kind == PROP_HEDGE else Color(0.50, 0.48, 0.44)
			mm.set_instance_color(i, Color(col.r * v, col.g * v, col.b * v))


## Norway spruce: 8 m, tiers of drooping branch cards around a straight trunk.
func _spruce_mesh() -> ArrayMesh:
	var mb := MeshBuilder.new()
	_trunk(mb, 7.6, 0.2, 0.04, BARK)
	var tiers := 13
	for t in tiers:
		var y := lerpf(1.0, 7.3, float(t) / float(tiers - 1))
		var r := 1.9 * pow(1.0 - (y - 1.0) / 6.9, 0.85) + 0.25
		var n := 7 if t < 8 else 5
		for c in n:
			var ang := float(c) / n * TAU + float(t) * 2.4
			# Wide enough at the tip that neighbouring boughs overlap.
			_branch_card(mb, Vector3(0, y, 0), ang, r, r * 0.45, TAU * r / n * 1.25, NEEDLE, 7.6)
	_branch_card(mb, Vector3(0, 7.1, 0), 0.0, 0.0, -1.0, 0.35, NEEDLE, 7.6)  # leader
	return mb.commit()


## Scots pine: tall bare trunk, a flat umbrella crown of needle clumps.
func _pine_mesh() -> ArrayMesh:
	var mb := MeshBuilder.new()
	_trunk(mb, 8.6, 0.22, 0.07, BARK)
	for c in 5:
		var ang := float(c) / 5.0 * TAU + 0.4
		var centre := Vector3(cos(ang) * 0.9, 7.2 + 0.5 * sin(ang * 2.0), sin(ang) * 0.9)
		for k in 6:
			var a2 := float(k) / 6.0 * TAU + ang
			_branch_card(mb, centre, a2, 1.3, 0.25, 1.5, NEEDLE, 8.6, centre - Vector3(cos(ang), 0, sin(ang)) * 0.9 + Vector3(0, -0.6, 0))
	for k in 6:  # top
		_branch_card(mb, Vector3(0, 8.3, 0), float(k) / 6.0 * TAU, 1.2, 0.2, 1.4, NEEDLE, 8.6)
	return mb.commit()


## Deciduous tree (oak / birch): trunk and limbs, a crown of leaf-cluster cards on an ellipsoid.
func _broadleaf_mesh(rx: float, ry: float, cy: float, cards: int, trunk_r: float, trunk_h: float, bark: float) -> ArrayMesh:
	var mb := MeshBuilder.new()
	_trunk(mb, cy + ry * 0.4, trunk_r, trunk_r * 0.3, bark)
	var centre := Vector3(0, cy, 0)
	var rng := RandomNumberGenerator.new()
	rng.seed = cards * 31 + int(rx * 10.0)
	for c in cards:
		# Even-ish points on the ellipsoid (golden spiral), pulled in a little.
		var yy := 1.0 - (float(c) + 0.5) / cards * 1.8
		var rr := sqrt(maxf(1.0 - yy * yy, 0.0))
		var ang := float(c) * 2.39996
		var dir := Vector3(cos(ang) * rr, yy, sin(ang) * rr)
		var p := centre + Vector3(dir.x * rx, dir.y * ry, dir.z * rx) * rng.randf_range(0.55, 0.8)
		var size := rng.randf_range(1.8, 2.5) * (rx / 2.6 * 0.5 + 0.5)
		var nrm := Vector3(dir.x / rx, dir.y / ry, dir.z / rx).normalized()
		var tangent := nrm.cross(Vector3.UP if absf(nrm.y) < 0.9 else Vector3.RIGHT).normalized().rotated(nrm, rng.randf() * TAU)
		var bit := nrm.cross(tangent)
		var h := size * 0.5
		var corners := [p - tangent * h - bit * h, p + tangent * h - bit * h, p + tangent * h + bit * h, p - tangent * h + bit * h]
		var uvs := [Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1)]
		var ao := clampf(0.45 + 0.4 * (yy * 0.5 + 0.5) + 0.15 * rr, 0.3, 1.0)
		var norms: Array = []
		for q in corners:
			var d: Vector3 = q - centre
			norms.append(Vector3(d.x / rx, d.y / ry * 1.2 + 0.25, d.z / rx).normalized())
		mb.card(corners, uvs, norms, LEAF, ao)
	# Limbs into the crown.
	for l in 3:
		var a := float(l) / 3.0 * TAU + 0.5
		var tip := Vector3(cos(a) * rx * 0.5, cy + 0.3, sin(a) * rx * 0.5)
		_limb(mb, Vector3(0, trunk_h, 0), tip, trunk_r * 0.45, bark)
	return mb.commit()


func _trunk(mb: MeshBuilder, h: float, r0: float, r1: float, bark: float) -> void:
	_limb(mb, Vector3(0, -0.3, 0), Vector3(0, h, 0), r0, bark, r1)


func _limb(mb: MeshBuilder, a: Vector3, b: Vector3, r0: float, bark: float, r1 := -1.0) -> void:
	if r1 < 0.0:
		r1 = r0 * 0.35
	var axis := (b - a).normalized()
	var u := axis.cross(Vector3.FORWARD if absf(axis.z) < 0.9 else Vector3.RIGHT).normalized()
	var v := axis.cross(u)
	var sides := 6
	var length := a.distance_to(b)
	for i in sides:
		var a0 := float(i) / sides * TAU
		var a1 := float(i + 1) / sides * TAU
		var d0 := u * cos(a0) + v * sin(a0)
		var d1 := u * cos(a1) + v * sin(a1)
		var corners := [a + d0 * r0, a + d1 * r0, b + d1 * r1, b + d0 * r1]
		var uvs := [Vector2(float(i) / sides, 0), Vector2(float(i + 1) / sides, 0), Vector2(float(i + 1) / sides, length), Vector2(float(i) / sides, length)]
		mb.card(corners, uvs, [d0, d1, d1, d0], bark, 0.8)


## A drooping branch card from `root` outward at angle `ang`: length r, tip dropped by `droop`
## (droop < 0: a vertical leader of height `width`). Crown normals point away from `axis_point`.
func _branch_card(mb: MeshBuilder, root: Vector3, ang: float, r: float, droop: float, width: float, kind: float, height: float, axis_point = null) -> void:
	var corners: Array
	var dir := Vector3(cos(ang), 0, sin(ang))
	var side := Vector3(-dir.z, 0, dir.x) * width * 0.5
	if droop < 0.0:
		corners = [root - Vector3(width * 0.3, 0, 0), root + Vector3(width * 0.3, 0, 0), root + Vector3(width * 0.3, width * 2.0, 0), root + Vector3(-width * 0.3, width * 2.0, 0)]
		var uvs := [Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0)]
		mb.card(corners, uvs, [Vector3.UP, Vector3.UP, Vector3.UP, Vector3.UP], kind, 1.0)
		return
	var tip := root + dir * r - Vector3(0, droop, 0)
	# Slight upward bow so the card is not a flat plane seen edge-on.
	corners = [root - side * 0.3, root + side * 0.3, tip + side, tip - side]
	var uvs := [Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0)]
	var c: Vector3 = axis_point if axis_point != null else Vector3(0, root.y - 0.8, 0)
	var norms: Array = []
	for q in corners:
		norms.append(((q as Vector3) - c + Vector3(0, 0.6, 0)).normalized())
	var ao := clampf(0.35 + 0.65 * root.y / height, 0.3, 1.0)
	mb.card(corners, uvs, norms, kind, ao)


## Grass tufts in 32 m chunks, culled beyond the fade range (the shader shrinks them away before that).
func _build_grass(sim: Object, scar_tex: Texture2D) -> void:
	var mesh := _tuft_mesh()
	var mat: ShaderMaterial = _make_material.call(GRASS_SHADER)
	mat.set_shader_parameter("scar_tex", scar_tex)
	var fade := GRASS_FADE_M
	mat.set_shader_parameter("fade_m", fade)
	for entry in sim.get_clutter_chunks(0.9, 32.0):
		var buf: PackedFloat32Array = entry[1]
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_custom_data = true
		mm.mesh = mesh
		mm.instance_count = buf.size() / 16
		mm.buffer = buf
		var inst := MultiMeshInstance3D.new()
		inst.multimesh = mm
		inst.material_override = mat
		inst.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		inst.visibility_range_end = fade.y + 24.0   # chunk half-diagonal: every tuft has faded first
		add_child(inst)


## Three crossed cards, 0.5 m wide and 0.45 m tall, UV.y = 0 at the base.
func _tuft_mesh() -> ArrayMesh:
	var mb := MeshBuilder.new()
	for k in 3:
		var a := float(k) / 3.0 * PI
		var d := Vector3(cos(a), 0, sin(a)) * 0.25
		var corners := [-d, d, d + Vector3(0, 0.45, 0), -d + Vector3(0, 0.45, 0)]
		var uvs := [Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1)]
		mb.card(corners, uvs, [Vector3.UP, Vector3.UP, Vector3.UP, Vector3.UP], 0.0, 1.0)
	return mb.commit()


## Flat-shaded triangle soup with explicit outward normals; UV carries a tag (and baked AO for bridges).
class MeshBuilder:
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	var uvs := PackedVector2Array()
	var uv2s := PackedVector2Array()   # only used by card(): (kind, ao)

	## Adds a triangle facing `n` (winding is fixed up to match: Godot front faces are clockwise).
	func tri(a: Vector3, b: Vector3, c: Vector3, n: Vector3, tag := 0.0, ao := 1.0) -> void:
		if (b - a).cross(c - a).dot(n) > 0.0:
			var tmp := b
			b = c
			c = tmp
		for v in [a, b, c]:
			verts.append(v)
			normals.append(n.normalized())
			uvs.append(Vector2(tag, ao))

	## Quad a-b-c-d (in order around its edge) facing `n`.
	func quad(a: Vector3, b: Vector3, c: Vector3, d: Vector3, n: Vector3, tag := 0.0, ao := 1.0) -> void:
		tri(a, b, c, n, tag, ao)
		tri(a, c, d, n, tag, ao)

	## Axis box of `size` centred at xf.origin, oriented by xf.basis.
	func box(xf: Transform3D, size: Vector3, tag := 0.0, ao := 1.0) -> void:
		var h := size * 0.5
		for axis in 3:
			for sgn in [-1.0, 1.0]:
				var n := Vector3.ZERO
				n[axis] = sgn
				var u := Vector3.ZERO
				u[(axis + 1) % 3] = 1.0
				var v := Vector3.ZERO
				v[(axis + 2) % 3] = 1.0
				var c := n * h[axis]
				var du := u * h[(axis + 1) % 3]
				var dv := v * h[(axis + 2) % 3]
				var face_ao := ao * (0.55 if axis == 1 and sgn < 0.0 else 1.0)
				quad(xf * (c - du - dv), xf * (c + du - dv), xf * (c + du + dv), xf * (c - du + dv), xf.basis * n, tag, face_ao)

	## Quad with its own UVs and per-corner normals (foliage); stores (kind, ao) in UV2.
	func card(corners: Array, card_uvs: Array, norms: Array, kind: float, ao: float) -> void:
		for tri_idx in [[0, 1, 2], [0, 2, 3]]:
			for j in tri_idx:
				verts.append(corners[j])
				normals.append((norms[j] as Vector3).normalized())
				uvs.append(card_uvs[j])
				uv2s.append(Vector2(kind, ao))

	func commit() -> ArrayMesh:
		var arrays := []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = verts
		arrays[Mesh.ARRAY_NORMAL] = normals
		arrays[Mesh.ARRAY_TEX_UV] = uvs
		if uv2s.size() == verts.size():
			arrays[Mesh.ARRAY_TEX_UV2] = uv2s
		var m := ArrayMesh.new()
		m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
		return m
