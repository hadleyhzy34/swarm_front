extends Node3D
## Combat feedback: tracers, shell arcs, explosions, muzzle flashes, wrecks, click markers.
## Purely cosmetic and driven by simulation events.

const W_SMALL := 0
const W_MG := 1
const W_ROCKET := 2
const W_TANK := 3
const W_HOWITZER := 4
const MAX_WRECKS := 400

var _tracers: Array = []  # [a, b, age, life, color, arc_height]
var _blasts: Array = []   # [pos, age, life, max_scale, color]
var _markers: Array = []  # [pos, age, life, color]
var _wreck_xf: Array[Transform3D] = []
var _wreck_col: Array[Color] = []
var _wrecks_dirty := false
## Unit types whose deaths are animated by SkinnedCrowd, and the placeholder kind of every
## type (0-2 infantry, 3 medium tank, 4 heavy tank, 5 artillery, 6 HQ). Set by main.gd.
var skinned_types := PackedInt32Array()
var kinds := PackedInt32Array()

var _lines: ImmediateMesh
var _blast_mm: MultiMesh
var _marker_mm: MultiMesh
var _wreck_mm: MultiMesh


func _ready() -> void:
	_lines = ImmediateMesh.new()
	var li := MeshInstance3D.new()
	li.mesh = _lines
	li.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	li.material_override = _unshaded_mat(true)
	add_child(li)

	var sphere := SphereMesh.new()
	sphere.radius = 1.0
	sphere.height = 2.0
	sphere.radial_segments = 12
	sphere.rings = 6
	_blast_mm = _make_mm(sphere, _unshaded_mat(true))
	var ring := TorusMesh.new()
	ring.inner_radius = 0.8
	ring.outer_radius = 1.0
	ring.rings = 24
	ring.ring_segments = 4
	_marker_mm = _make_mm(ring, _unshaded_mat(true))
	var wreck_mat := StandardMaterial3D.new()
	wreck_mat.vertex_color_use_as_albedo = true
	wreck_mat.vertex_color_is_srgb = true
	wreck_mat.roughness = 1.0
	var box := BoxMesh.new()
	box.size = Vector3(1, 1, 1)
	_wreck_mm = _make_mm(box, wreck_mat, true)


func _unshaded_mat(alpha: bool) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.vertex_color_use_as_albedo = true
	if alpha:
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	return m


func _make_mm(mesh: Mesh, mat: Material, shadows := false) -> MultiMesh:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	mm.mesh = mesh
	var inst := MultiMeshInstance3D.new()
	inst.multimesh = mm
	inst.material_override = mat
	if not shadows:
		inst.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(inst)
	return mm


# ------------------------------------------------------------------ event intake

const O_MISS := 0
const O_BLOCKED := 1
const O_DEFLECTED := 2
const O_HIT := 3
const O_KILL := 4


func add_shots(ev: PackedFloat32Array) -> void:
	# Each event is one sampled projectile: muzzle -> where it actually ended up.
	var n := ev.size() / 8
	for i in n:
		var b := i * 8
		var a := Vector3(ev[b], ev[b + 1], ev[b + 2])
		var t := Vector3(ev[b + 3], ev[b + 4], ev[b + 5])
		var cls := int(ev[b + 6])
		var outcome := int(ev[b + 7])
		match cls:
			W_SMALL:
				_tracers.append([a, t, 0.0, 0.07, Color(1.0, 0.92, 0.6, 0.9), 0.0])
			W_MG:
				_tracers.append([a, t, 0.0, 0.06, Color(1.0, 0.75, 0.35, 0.9), 0.0])
			W_ROCKET:
				_tracers.append([a, t, 0.0, 0.22, Color(1.0, 0.55, 0.2, 1.0), 0.6])
				_blasts.append([t, 0.0, 0.45, 1.6, Color(1.0, 0.6, 0.25, 0.9)])
			W_TANK:
				_tracers.append([a, t, 0.0, 0.10, Color(1.0, 0.95, 0.75, 1.0), 0.0])
				_blasts.append([a, 0.0, 0.12, 1.0, Color(1.0, 0.85, 0.5, 0.9)])  # muzzle flash
				_blasts.append([t, 0.0, 0.45, 1.8, Color(1.0, 0.55, 0.2, 0.9)])
			W_HOWITZER:
				_tracers.append([a, t, 0.0, 0.5, Color(1.0, 0.9, 0.7, 0.55), clampf(a.distance_to(t) * 0.25, 8.0, 35.0)])
				_blasts.append([a, 0.0, 0.18, 1.4, Color(1.0, 0.85, 0.5, 0.9)])
				_blasts.append([t, 0.0, 0.9, 5.5, Color(1.0, 0.45, 0.15, 0.85)])
		match outcome:
			O_DEFLECTED:  # ricochet sparks off armour
				_blasts.append([t, 0.0, 0.15, 0.7, Color(1.0, 0.95, 0.6, 1.0)])
			O_BLOCKED:    # round stopped by a wall or trees: dust puff
				_blasts.append([t, 0.0, 0.35, 0.6, Color(0.55, 0.48, 0.38, 0.7)])
			O_HIT:        # structure hit
				_blasts.append([t, 0.0, 0.3, 1.2, Color(0.9, 0.6, 0.3, 0.8)])


func add_deaths(ev: PackedFloat32Array) -> void:
	var n := ev.size() / 6
	for i in n:
		var b := i * 6
		var p := Vector3(ev[b], ev[b + 1], ev[b + 2])
		var h := ev[b + 3]
		var ut := int(ev[b + 4])
		var basis := Basis(Vector3.UP, -h)
		var size := Vector3(1.6, 0.25, 0.6)  # fallen infantry (placeholder path only)
		var col := Color(0.18, 0.17, 0.15)
		if skinned_types.has(ut):
			continue  # skinned units play their own death animation and leave a corpse
		ut = kinds[ut] if ut < kinds.size() else ut  # wreck look follows the placeholder kind
		if ut == 3 or ut == 4:
			var k := 1.0 if ut == 3 else 1.18
			size = Vector3(5.6, 1.6, 3.0) * k
			col = Color(0.09, 0.08, 0.07)
			_blasts.append([p + Vector3(0, 1.5, 0), 0.0, 1.0, 5.0, Color(1.0, 0.5, 0.15, 0.9)])
		elif ut == 5:
			size = Vector3(2.4, 0.9, 1.6)
			col = Color(0.1, 0.09, 0.08)
			_blasts.append([p + Vector3(0, 1.0, 0), 0.0, 0.8, 3.5, Color(1.0, 0.5, 0.15, 0.9)])
		elif ut == 6:
			size = Vector3(9.0, 1.8, 8.0)
			col = Color(0.12, 0.11, 0.1)
			_blasts.append([p + Vector3(0, 3.0, 0), 0.0, 1.6, 12.0, Color(1.0, 0.5, 0.15, 0.9)])
		_wreck_xf.append(Transform3D(basis.scaled(size), p + Vector3(0, size.y * 0.5, 0)))
		_wreck_col.append(col)
		if _wreck_xf.size() > MAX_WRECKS:
			_wreck_xf.pop_front()
			_wreck_col.pop_front()
		_wrecks_dirty = true


func add_marker(p: Vector3, color: Color) -> void:
	_markers.append([p + Vector3(0, 0.2, 0), 0.0, 0.6, color])


# ------------------------------------------------------------------ per frame

func update_effects(dt: float) -> void:
	# Tracers & arcs
	_lines.clear_surfaces()
	var alive: Array = []
	for tr in _tracers:
		tr[2] += dt
		if tr[2] < tr[3]:
			alive.append(tr)
	_tracers = alive
	if _tracers.size() > 0:
		_lines.surface_begin(Mesh.PRIMITIVE_LINES)
		for tr in _tracers:
			var a: Vector3 = tr[0]
			var b: Vector3 = tr[1]
			var c: Color = tr[4]
			var k: float = 1.0 - tr[2] / tr[3]
			var arc: float = tr[5]
			if arc <= 0.0:
				_lines.surface_set_color(Color(c.r, c.g, c.b, c.a * k * 0.3))
				_lines.surface_add_vertex(a)
				_lines.surface_set_color(Color(c.r, c.g, c.b, c.a * k))
				_lines.surface_add_vertex(b)
			else:
				var segs := 12
				var prev := a
				for s in range(1, segs + 1):
					var u := float(s) / segs
					var q := a.lerp(b, u) + Vector3(0, 4.0 * arc * u * (1.0 - u), 0)
					_lines.surface_set_color(Color(c.r, c.g, c.b, c.a * k))
					_lines.surface_add_vertex(prev)
					_lines.surface_add_vertex(q)
					prev = q
		_lines.surface_end()

	# Explosions / flashes
	var live_blasts: Array = []
	for bl in _blasts:
		bl[1] += dt
		if bl[1] < bl[2]:
			live_blasts.append(bl)
	_blasts = live_blasts
	if _blast_mm.instance_count != _blasts.size():
		_blast_mm.instance_count = _blasts.size()
	for i in _blasts.size():
		var bl: Array = _blasts[i]
		var u: float = bl[1] / bl[2]
		var s: float = bl[3] * (0.35 + 0.65 * sqrt(u))
		_blast_mm.set_instance_transform(i, Transform3D(Basis().scaled(Vector3(s, s * 0.8, s)), bl[0]))
		var c: Color = bl[4]
		var col := c.lerp(Color(0.25, 0.23, 0.2, c.a), clampf(u * 1.6, 0.0, 1.0))
		col.a = c.a * (1.0 - u)
		_blast_mm.set_instance_color(i, col)

	# Click markers
	var live_markers: Array = []
	for mk in _markers:
		mk[1] += dt
		if mk[1] < mk[2]:
			live_markers.append(mk)
	_markers = live_markers
	if _marker_mm.instance_count != _markers.size():
		_marker_mm.instance_count = _markers.size()
	for i in _markers.size():
		var mk: Array = _markers[i]
		var u: float = mk[1] / mk[2]
		var s := lerpf(2.2, 0.6, u)
		_marker_mm.set_instance_transform(i, Transform3D(Basis().scaled(Vector3(s, 1.0, s)), mk[0]))
		var c: Color = mk[3]
		_marker_mm.set_instance_color(i, Color(c.r, c.g, c.b, 1.0 - u))

	if _wrecks_dirty:
		_wrecks_dirty = false
		_wreck_mm.instance_count = _wreck_xf.size()
		for i in _wreck_xf.size():
			_wreck_mm.set_instance_transform(i, _wreck_xf[i])
			_wreck_mm.set_instance_color(i, _wreck_col[i])
