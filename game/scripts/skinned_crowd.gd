class_name SkinnedCrowd
extends Node3D
## Draws every instance of one baked UnitAsset: one MultiMesh per LOD, GPU skinning,
## per-instance variation. Owns the CrowdAnimator that holds per-instance animation state.
##
##   var crowd := SkinnedCrowd.new(); add_child(crowd); crowd.setup(asset)
##   # each frame: drive crowd.anim (add_instance/play/... or SimWorld.sync_crowd), then
##   crowd.advance_and_draw(camera, dt)

const SKINNED_SHADER := preload("res://shaders/unit_skinned.gdshader")
## Logical animation states, in CrowdAnimator::AnimState order. A unit type maps them to its own
## clip names in data/units/<key>.json  visual.anims  (docs/02_tutorials/05_STANCES_AND_ANIMATIONS.md).
const STATES := ["idle", "walk", "run", "ready", "aim", "fire", "stow",
	"crouch_enter", "crouch_idle", "crouch_fire", "crouch_exit",
	"prone_enter", "prone_idle", "prone_fire", "prone_exit",
	"death", "death_unarmed", "death_prone"]
## Used when a unit type doesn't map a state (matches the original 4-clip assets).
const DEFAULT_ANIMS := {"idle": "idle", "walk": "move", "fire": "fire", "death": "death"}

var asset: UnitAsset
var anim: CrowdAnimator
var material: ShaderMaterial        # near LODs: full skinning
var far_material: ShaderMaterial    # LOD >= cheap_from_lod: 1 bone, nearest frame, no normal map
var cheap_from_lod := 2
## LODs below this index cast shadows; far LODs skip the (expensive) skinned shadow passes.
var shadow_lods := 2
## Multiplies the asset's LOD distances (lower = cheaper, higher = sharper).
var lod_bias := 1.0
## -1 = automatic; 0..N-1 = draw every instance with that LOD (for inspecting detail).
var lod_force := -1
var lod_counts := PackedInt32Array()

var _mms: Array[MultiMesh] = []
var _insts: Array[MultiMeshInstance3D] = []


## `parts`: the unit type's loadout (visual.parts); empty = the asset's default_parts.
## `anims`: logical state -> clip name (visual.anims); `move_speeds`: authored m/s of the
## walk/run clips at model scale (visual.move_speeds); `draw_scale`: 1.35 for infantry.
func setup(p_asset: UnitAsset, parts: PackedStringArray = PackedStringArray(), anims: Dictionary = {},
		move_speeds: Dictionary = {}, draw_scale := 1.35) -> void:
	asset = p_asset
	anim = CrowdAnimator.new()
	anim.set_clips(asset.clips)
	anim.set_part_names(asset.part_names)
	anim.set_global_scale(asset.scale)
	# Fixed loadout + walk speed for SimWorld.sync_crowd (1.35 = infantry draw scale).
	for pn in parts:
		if anim.part_bit(String(pn)) < 0:
			push_warning("%s has no part '%s' (parts: %s). Map meshes to parts in its .unit.json sidecar" % [
				asset.resource_path.get_file(), pn, ", ".join(asset.part_names.slice(1))])
	anim.set_default_parts(part_mask(parts if not parts.is_empty() else asset.default_parts))
	anim.set_move_speed(asset.move_speed * asset.scale * draw_scale)
	_map_states(anims, move_speeds, draw_scale)
	material = ShaderMaterial.new()
	material.shader = SKINNED_SHADER
	material.set_shader_parameter("anim_tex", asset.anim_texture)
	var arrays := asset.build_texture_arrays()
	if arrays[0] != null:
		material.set_shader_parameter("albedo_tex", arrays[0])
		material.set_shader_parameter("normal_tex", arrays[1])
		material.set_shader_parameter("use_textures", true)
		material.set_shader_parameter("normal_strength", asset.normal_strength)
	far_material = material.duplicate()
	far_material.set_shader_parameter("cheap_skinning", true)
	var meshes: Array = asset.lod_meshes if not asset.lod_meshes.is_empty() else [asset.mesh]
	for l in meshes.size():
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_custom_data = true
		mm.mesh = meshes[l]
		var inst := MultiMeshInstance3D.new()
		inst.multimesh = mm
		inst.material_override = material if l < cheap_from_lod else far_material
		_mms.append(mm)
		_insts.append(inst)
		add_child(inst)
	set_shadow_lods(shadow_lods)
	lod_counts.resize(_mms.size())


func _map_states(anims: Dictionary, move_speeds: Dictionary, draw_scale: float) -> void:
	var clip_names := []
	for c in asset.clips:
		clip_names.append(c["name"])
	for st in anims:
		if not STATES.has(st):
			push_warning("%s: unknown animation state '%s' (states: %s)" % [asset.resource_path.get_file(), st, ", ".join(STATES)])
	for i in STATES.size():
		var st: String = STATES[i]
		var clip_name := String(anims.get(st, DEFAULT_ANIMS.get(st, "")))
		var clip := anim.find_clip(clip_name) if clip_name != "" else -1
		if clip_name != "" and clip < 0:
			push_warning("%s: state '%s' -> clip '%s' not found (clips: %s)" % [asset.resource_path.get_file(), st, clip_name, ", ".join(clip_names)])
		var speed := float(move_speeds.get(st, asset.move_speed if st == "walk" else 0.0)) * asset.scale * draw_scale
		anim.set_state_clip(i, clip, speed)


## LOD an instance at `distance` metres would use (respects lod_force and lod_bias).
func lod_for_distance(distance: float) -> int:
	if lod_force >= 0:
		return mini(lod_force, _mms.size() - 1)
	var l := 0
	while l < mini(asset.lod_distances.size(), _mms.size() - 1) and distance > asset.lod_distances[l] * lod_bias:
		l += 1
	return l


func lod_count() -> int:
	return _mms.size()


func part_mask(names) -> int:
	var mask := 0
	for n in names:
		var b := anim.part_bit(String(n))
		if b >= 0:
			mask |= 1 << b
	return mask


func set_shader_param(param: String, value: Variant) -> void:
	material.set_shader_parameter(param, value)
	far_material.set_shader_parameter(param, value)


func set_shadow_lods(n: int) -> void:
	shadow_lods = n
	for l in _insts.size():
		_insts[l].cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if l < n else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


func advance_and_draw(cam: Camera3D, dt: float) -> void:
	anim.advance(dt)
	var dists := PackedFloat32Array()
	for i in mini(asset.lod_distances.size(), _mms.size() - 1):
		if lod_force >= 0:
			dists.append(0.0 if i < lod_force else 1.0e9)
		else:
			dists.append(asset.lod_distances[i] * lod_bias)
	var bufs: Array = anim.build_lod_buffers(cam.global_position, cam.get_frustum(), dists, 2.0 * asset.scale)
	for l in _mms.size():
		var buf: PackedFloat32Array = bufs[l] if l < bufs.size() else PackedFloat32Array()
		var n := buf.size() / 16
		lod_counts[l] = n
		if _mms[l].instance_count != n:
			_mms[l].instance_count = n
		if n > 0:
			_mms[l].buffer = buf
