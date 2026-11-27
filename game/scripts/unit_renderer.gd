extends Node3D
## Renders all units with one MultiMesh per (unit type, material part). The simulation
## writes the instance buffers directly (transform + team colour), so GDScript never
## touches per-unit transforms. Selection rings / health bars / order lines are small
## per-frame overlays built from get_unit_data(). There are deliberately no health bars.

const STRIDE := 8  # get_unit_data stride
const CAT_INFANTRY := 0
const CAT_VEHICLE := 1
const T_RIFLE := 0
const T_MG := 1
const T_AT := 2
const T_MED := 3
const T_HEAVY := 4
const T_ARTY := 5
const T_HQ := 6
const INF_SCALE := 1.35  # infantry drawn slightly larger than life for readability
const CAT_STRUCTURE := 2
# Every unit type is drawn as its data file says (game/data/units/<key>.json "visual"):
#   {"model": "<baked asset>", "parts": [...]}  -> a SkinnedCrowd for that type (GPU skinned)
#   {"placeholder": "<kind>"}                    -> primitive placeholder meshes
# Set `sim` and `data` before adding this node.
const PLACEHOLDERS := {"infantry": T_RIFLE, "machine_gunner": T_MG, "anti_tank": T_AT,
	"medium_tank": T_MED, "heavy_tank": T_HEAVY, "artillery": T_ARTY, "hq": T_HQ}
var sim: SimWorld
var data: GameData
var _crowds := {}  # unit type id -> SkinnedCrowd
var _categories := PackedInt32Array()
var _kinds := PackedInt32Array()  # placeholder kind per type (also used for rings/wrecks)
var _radii := PackedFloat32Array()

var _parts: Array = []  # per type: Array[MultiMesh]
var _rings: MultiMesh
var _lines: ImmediateMesh
var _team_mat: StandardMaterial3D
var _dark_mat: StandardMaterial3D
var _metal_mat: StandardMaterial3D


func _ready() -> void:
	_team_mat = StandardMaterial3D.new()
	_team_mat.vertex_color_use_as_albedo = true
	_team_mat.vertex_color_is_srgb = true
	_team_mat.roughness = 0.75
	_dark_mat = StandardMaterial3D.new()
	_dark_mat.albedo_color = Color(0.13, 0.13, 0.12)
	_dark_mat.roughness = 0.9
	_metal_mat = StandardMaterial3D.new()
	_metal_mat.albedo_color = Color(0.30, 0.30, 0.28)
	_metal_mat.metallic = 0.5
	_metal_mat.roughness = 0.5

	for t in sim.get_unit_type_count():
		var info := sim.get_unit_type_info(t)
		var cat: int = info["category"]
		var visual := data.visual(t) if data else {}
		_categories.append(cat)
		_radii.append(float(info["radius"]))
		_kinds.append(PLACEHOLDERS.get(String(visual.get("placeholder", "")), _default_kind(cat)))
		if _setup_crowd(t, visual):
			_parts.append([])
			continue
		var meshes: Array = _build_unit_meshes(_kinds[t])  # [team_mesh, dark_mesh]
		var mms: Array = []
		for i in meshes.size():
			var mm := MultiMesh.new()
			mm.transform_format = MultiMesh.TRANSFORM_3D
			mm.use_colors = true
			mm.mesh = meshes[i]
			var inst := MultiMeshInstance3D.new()
			inst.multimesh = mm
			inst.material_override = _team_mat if i == 0 else _dark_mat
			add_child(inst)
			mms.append(mm)
		_parts.append(mms)

	# Selection rings
	var torus := TorusMesh.new()
	torus.inner_radius = 0.86
	torus.outer_radius = 1.0
	torus.rings = 24
	torus.ring_segments = 4
	_rings = _make_overlay_mm(torus, true)
	# Order lines
	_lines = ImmediateMesh.new()
	var li := MeshInstance3D.new()
	li.mesh = _lines
	li.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var lm := StandardMaterial3D.new()
	lm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	lm.vertex_color_use_as_albedo = true
	lm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	li.material_override = lm
	add_child(li)


func _make_overlay_mm(mesh: Mesh, colors: bool) -> MultiMesh:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = colors
	mm.mesh = mesh
	var inst := MultiMeshInstance3D.new()
	inst.multimesh = mm
	inst.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.vertex_color_use_as_albedo = true
	mat.no_depth_test = false
	inst.material_override = mat
	add_child(inst)
	return mm


# ------------------------------------------------------------------ per frame

func _default_kind(cat: int) -> int:
	return T_RIFLE if cat == CAT_INFANTRY else (T_MED if cat == CAT_VEHICLE else T_HQ)


## Creates the GPU-skinned crowd for unit type `t` if its visual names a baked model.
func _setup_crowd(t: int, visual: Dictionary) -> bool:
	var model := String(visual.get("model", ""))
	if model == "":
		return false
	var path := "res://assets/units/%s/%s.unit.res" % [model, model]
	if not ResourceLoader.exists(path):
		push_warning("unit type %d: model '%s' not baked (%s); using a placeholder" % [t, model, path])
		return false
	var crowd := SkinnedCrowd.new()
	add_child(crowd)
	var draw_scale := 1.35 if _categories[t] == CAT_INFANTRY else 1.0
	crowd.setup(load(path), PackedStringArray(visual.get("parts", [])), visual.get("anims", {}),
		visual.get("move_speeds", {}), draw_scale)
	_crowds[t] = crowd
	return true


## Unit types whose deaths are animated by a SkinnedCrowd (no placeholder wreck needed).
func skinned_types() -> PackedInt32Array:
	return PackedInt32Array(_crowds.keys())


func placeholder_kinds() -> PackedInt32Array:
	return _kinds


func update_units(sim: SimWorld, alpha: float, dt: float, cam: Camera3D) -> void:
	for t in _crowds:
		var crowd: SkinnedCrowd = _crowds[t]
		sim.sync_crowd(crowd.anim, alpha, t, dt)
		crowd.advance_and_draw(cam, dt)
	for t in _parts.size():
		if _parts[t].is_empty():
			continue
		var buf: PackedFloat32Array = sim.build_instance_buffer(t, alpha)
		var n := buf.size() / 16
		for mm: MultiMesh in _parts[t]:
			if mm.instance_count != n:
				mm.instance_count = n
			if n > 0:
				mm.buffer = buf


func update_overlays(sim: SimWorld, ids: PackedInt64Array, data: PackedFloat32Array, selected: Dictionary) -> void:
	# No health bars by design: units are either alive or destroyed.
	var ring_xf: Array[Transform3D] = []
	var ring_col: Array[Color] = []
	var sel_points: Array = []
	for i in ids.size():
		if not selected.has(ids[i]):
			continue
		var b := i * STRIDE
		var p := Vector3(data[b], data[b + 1], data[b + 2])
		var r := _ring_radius(int(data[b + 6]))
		ring_xf.append(Transform3D(Basis().scaled(Vector3(r, 1.0, r)), p + Vector3(0, 0.12, 0)))
		ring_col.append(Color(0.45, 1.0, 0.45) if int(data[b + 5]) == 0 else Color(1.0, 0.4, 0.35))
		var pts: PackedVector2Array = sim.get_order_points(ids[i])
		if pts.size() > 0:
			sel_points.append([p, pts])
	_fill_mm(_rings, ring_xf, ring_col)

	_lines.clear_surfaces()
	if sel_points.is_empty():
		return
	_lines.surface_begin(Mesh.PRIMITIVE_LINES)
	for entry in sel_points:
		var prev: Vector3 = entry[0] + Vector3(0, 0.3, 0)
		var pts: PackedVector2Array = entry[1]
		for q in pts:
			var nxt := Vector3(q.x, sim.height_at(q) + 0.3, q.y)
			_lines.surface_set_color(Color(0.5, 1.0, 0.5, 0.55))
			_lines.surface_add_vertex(prev)
			_lines.surface_set_color(Color(0.5, 1.0, 0.5, 0.15))
			_lines.surface_add_vertex(nxt)
			prev = nxt
	_lines.surface_end()


func _fill_mm(mm: MultiMesh, xf: Array[Transform3D], col: Array[Color]) -> void:
	if mm.instance_count != xf.size():
		mm.instance_count = xf.size()
	for i in xf.size():
		mm.set_instance_transform(i, xf[i])
		mm.set_instance_color(i, col[i])


func _ring_radius(ut: int) -> float:
	if ut < 0 or ut >= _radii.size():
		return 1.0
	return maxf(0.9, _radii[ut] * 1.45)


# ------------------------------------------------------------------ placeholder models
# Model forward = +X, origin on the ground. Returns [team_coloured_mesh, dark_detail_mesh].

func _build_unit_meshes(t: int) -> Array:
	var team: Array = []
	var dark: Array = []
	var along_x := Basis(Vector3(0, 0, 1), -PI / 2.0)  # cylinder Y axis -> X axis
	match t:
		T_RIFLE, T_MG, T_AT:
			var s := INF_SCALE
			team.append([_capsule(0.27 * s, 1.7 * s), Transform3D(Basis(), Vector3(0, 0.85 * s, 0))])
			dark.append([_sphere(0.17 * s), Transform3D(Basis(), Vector3(0, 1.62 * s, 0))])
			if t == T_RIFLE:
				dark.append([_box(Vector3(1.0, 0.07, 0.07) * s), Transform3D(Basis(), Vector3(0.3, 1.15, 0.22) * s)])
			elif t == T_MG:
				dark.append([_box(Vector3(1.4, 0.12, 0.12) * s), Transform3D(Basis(), Vector3(0.45, 1.05, 0.22) * s)])
				dark.append([_box(Vector3(0.25, 0.25, 0.25) * s), Transform3D(Basis(), Vector3(0.1, 0.95, 0.22) * s)])
			else:
				dark.append([_cyl(0.1 * s, 1.3 * s), Transform3D(Basis(along_x), Vector3(0.2, 1.45, 0.24) * s)])
		T_MED, T_HEAVY:
			var k := 1.0 if t == T_MED else 1.18
			team.append([_box(Vector3(5.6, 1.15, 3.0) * k), Transform3D(Basis(), Vector3(0, 1.0, 0) * k)])
			team.append([_box(Vector3(2.6, 0.95, 2.3) * k), Transform3D(Basis(), Vector3(-0.3, 2.05, 0) * k)])
			dark.append([_box(Vector3(5.9, 0.95, 0.7) * k), Transform3D(Basis(), Vector3(0, 0.5, 1.35) * k)])
			dark.append([_box(Vector3(5.9, 0.95, 0.7) * k), Transform3D(Basis(), Vector3(0, 0.5, -1.35) * k)])
			var blen := 3.2 if t == T_MED else 4.4
			dark.append([_cyl(0.11 * k, blen), Transform3D(along_x, Vector3((1.0 + blen * 0.5) * k, 2.05 * k, 0))])
		T_ARTY:
			team.append([_box(Vector3(2.4, 0.5, 1.5)), Transform3D(Basis(), Vector3(0, 0.75, 0))])
			team.append([_box(Vector3(0.12, 1.3, 2.0)), Transform3D(Basis(), Vector3(0.6, 1.4, 0))])
			dark.append([_cyl(0.6, 0.25), Transform3D(Basis(Vector3(1, 0, 0), PI / 2.0), Vector3(0, 0.6, 0.95))])
			dark.append([_cyl(0.6, 0.25), Transform3D(Basis(Vector3(1, 0, 0), PI / 2.0), Vector3(0, 0.6, -0.95))])
			var tilt := Basis(Vector3(0, 0, 1), -PI / 2.0 + 0.45)
			dark.append([_cyl(0.13, 3.8), Transform3D(tilt, Vector3(1.6, 1.85, 0))])
			dark.append([_box(Vector3(3.2, 0.15, 0.25)), Transform3D(Basis(Vector3(0, 1, 0), 0.25), Vector3(-1.8, 0.35, 0.3))])
			dark.append([_box(Vector3(3.2, 0.15, 0.25)), Transform3D(Basis(Vector3(0, 1, 0), -0.25), Vector3(-1.8, 0.35, -0.3))])
		T_HQ:
			team.append([_box(Vector3(9.0, 4.5, 8.0)), Transform3D(Basis(), Vector3(0, 2.25, 0))])
			var roof := PrismMesh.new()
			roof.size = Vector3(9.6, 2.4, 8.6)
			dark.append([roof, Transform3D(Basis(Vector3(0, 1, 0), PI / 2.0), Vector3(0, 5.7, 0))])
			dark.append([_cyl(0.08, 7.0), Transform3D(Basis(), Vector3(5.5, 3.5, 4.5))])
			team.append([_box(Vector3(1.8, 1.1, 0.05)), Transform3D(Basis(), Vector3(6.4, 6.3, 4.5))])
			dark.append([_box(Vector3(2.2, 1.6, 0.2)), Transform3D(Basis(), Vector3(4.55, 0.8, 0))])
	return [_combine(team), _combine(dark)]


func _combine(parts: Array) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for p in parts:
		var m: Mesh = p[0]
		var xf: Transform3D = p[1]
		st.append_from(m, 0, xf)
	return st.commit()


func _box(size: Vector3) -> BoxMesh:
	var m := BoxMesh.new()
	m.size = size
	return m


func _capsule(radius: float, height: float) -> CapsuleMesh:
	var m := CapsuleMesh.new()
	m.radius = radius
	m.height = height
	m.radial_segments = 10
	m.rings = 3
	return m


func _sphere(radius: float) -> SphereMesh:
	var m := SphereMesh.new()
	m.radius = radius
	m.height = radius * 2.0
	m.radial_segments = 10
	m.rings = 5
	return m


func _cyl(radius: float, height: float) -> CylinderMesh:
	var m := CylinderMesh.new()
	m.top_radius = radius
	m.bottom_radius = radius
	m.height = height
	m.radial_segments = 10
	return m
