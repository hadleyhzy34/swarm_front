class_name UnitAsset
extends Resource
## Output of tools/bake_unit.gd: everything needed to draw a skinned unit with MultiMesh.

## LOD0 mesh (same as lod_meshes[0]). Skinning data lives in custom vertex channels:
##   CUSTOM0 = 4 bone columns, CUSTOM1 = 4 weights,
##   CUSTOM2 = (part id, material class, texture layer or -1, 0)
##   COLOR   = linear base-colour factor (rgb) + team tint strength (a)
@export var mesh: ArrayMesh
## One compacted mesh per LOD (index 0 = full detail).
@export var lod_meshes: Array[ArrayMesh] = []
@export var lod_triangles := PackedInt32Array()
## Camera distance (m) at which LOD i+1 takes over from LOD i.
@export var lod_distances := PackedFloat32Array()
## Bone animation texture (RGBA32F). Row = frame; 3 texels per bone column = rows of a 3x4 matrix.
@export var anim_texture: ImageTexture
## Per-material texture layers (empty when the asset uses flat material colours only).
## Stored as images (Texture2DArray data lives in the renderer and cannot be saved headless);
## build_texture_arrays() creates the GPU arrays at load time.
@export var albedo_layers: Array[Image] = []
@export var normal_layers: Array[Image] = []
@export var normal_strength := 0.6
## Extra uniform scale applied when drawing (from the sidecar).
@export var scale := 1.0
## Facing used for the bake (+x/-z/...), what the feet suggested, and how sure that was.
@export var forward := "+x"
@export var forward_detected := ""
@export var forward_confidence := 0.0
## Ground speed (m/s at scale 1) the "move" clip is authored for; playback rate follows real speed.
@export var move_speed := 2.2
## Parts shown when a unit type doesn't list its own (data/units/<key>.json visual.parts).
@export var default_parts := PackedStringArray()
## Clips: [{name, start, frames, fps, loop}] -> rows [start, start + frames).
@export var clips: Array[Dictionary] = []
## Optional part names by id (index 0 = always-on body). Part id N <-> variant bit N-1.
@export var part_names: PackedStringArray = PackedStringArray()
@export var bone_count := 0
@export var triangle_count := 0


func build_texture_arrays() -> Array:
	if albedo_layers.is_empty():
		return [null, null]
	var aa := Texture2DArray.new()
	aa.create_from_images(albedo_layers)
	var na := Texture2DArray.new()
	na.create_from_images(normal_layers)
	return [aa, na]


func find_clip(clip_name: String) -> int:
	for i in clips.size():
		if clips[i]["name"] == clip_name:
			return i
	return -1
