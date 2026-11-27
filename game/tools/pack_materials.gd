extends SceneTree
## Packs ambientCG material folders into two Texture2DArray strips (one slice per material):
##   <name>_albedo_height.png    RGB albedo, A height (normalised per slice)
##   <name>_normal_rough_ao.png  RG normal (GL), B roughness, A AO
## Used for the terrain and the buildings. Run through tools/build_environment_textures.sh:
##   godot --headless --path game --script res://tools/pack_materials.gd -- <src_dir> <res_out_dir> <name> <size> <id0> <id1> ...

var SIZE := 1024
var OUT_DIR := "res://assets/terrain/"
var ALBEDO_OUT := "terrain_albedo_height.png"
var NORMAL_OUT := "terrain_normal_rough_ao.png"


func _init() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() < 5:
		push_error("usage: pack_materials.gd -- <src_dir> <res_out_dir> <name> <size> <material ids...>")
		quit(1)
		return
	var src := String(args[0])
	OUT_DIR = String(args[1]).trim_suffix("/") + "/"
	ALBEDO_OUT = String(args[2]) + "_albedo_height.png"
	NORMAL_OUT = String(args[2]) + "_normal_rough_ao.png"
	SIZE = int(args[3])
	var ids := args.slice(4)
	var n := ids.size()
	var albedo := PackedByteArray()
	var normal := PackedByteArray()
	albedo.resize(SIZE * SIZE * 4 * n)
	normal.resize(SIZE * SIZE * 4 * n)
	for layer in n:
		var id := String(ids[layer])
		var base := "%s/%s/%s_1K-JPG_" % [src, id, id]
		var col := _load(base + "Color.jpg", Image.FORMAT_RGB8, 0).get_data()
		var nrm := _load(base + "NormalGL.jpg", Image.FORMAT_RGB8, 0).get_data()
		var rough := _load(base + "Roughness.jpg", Image.FORMAT_L8, 200).get_data()
		var ao := _load(base + "AmbientOcclusion.jpg", Image.FORMAT_L8, 255).get_data()
		var disp := _load(base + "Displacement.jpg", Image.FORMAT_L8, 128).get_data()
		# Stretch height to the full 0..1 range so height blending behaves the same for every layer.
		var lo := 255
		var hi := 0
		for v in disp:
			lo = mini(lo, v)
			hi = maxi(hi, v)
		var scale := 255.0 / maxf(1.0, float(hi - lo))
		var off := layer * SIZE * SIZE * 4
		var mean := Vector3.ZERO
		for i in SIZE * SIZE:
			var o := off + i * 4
			albedo[o] = col[i * 3]
			albedo[o + 1] = col[i * 3 + 1]
			albedo[o + 2] = col[i * 3 + 2]
			albedo[o + 3] = clampi(int((disp[i] - lo) * scale), 0, 255)
			normal[o] = nrm[i * 3]
			normal[o + 1] = nrm[i * 3 + 1]
			normal[o + 2] = rough[i]
			normal[o + 3] = ao[i]
			if i % 64 == 0:
				mean += Vector3(col[i * 3], col[i * 3 + 1], col[i * 3 + 2])
		mean /= float(SIZE * SIZE / 64) * 255.0
		print("slice %d %-16s mean albedo (sRGB) %.2f %.2f %.2f  height %d..%d" % [layer, id, mean.x, mean.y, mean.z, lo, hi])
	_save(Image.create_from_data(SIZE, SIZE * n, false, Image.FORMAT_RGBA8, albedo), ALBEDO_OUT, n)
	_save(Image.create_from_data(SIZE, SIZE * n, false, Image.FORMAT_RGBA8, normal), NORMAL_OUT, n)
	quit(0)


func _load(path: String, format: Image.Format, fallback: int) -> Image:
	var img := Image.new()
	if not FileAccess.file_exists(path) or img.load(path) != OK:
		print("  (missing %s, using constant %d)" % [path.get_file(), fallback])
		img = Image.create_empty(SIZE, SIZE, false, Image.FORMAT_L8)
		img.fill(Color8(fallback, fallback, fallback))
	if img.get_width() != SIZE or img.get_height() != SIZE:
		img.resize(SIZE, SIZE, Image.INTERPOLATE_LANCZOS)
	img.convert(format)
	return img


func _save(img: Image, file: String, slices: int) -> void:
	var path := ProjectSettings.globalize_path(OUT_DIR + file)
	DirAccess.make_dir_recursive_absolute(path.get_base_dir())
	img.save_png(path)
	# Import as a VRAM-compressed (BPTC/ASTC) Texture2DArray with mipmaps.
	var f := FileAccess.open(path + ".import", FileAccess.WRITE)
	f.store_string("[remap]\n\nimporter=\"2d_array_texture\"\ntype=\"CompressedTexture2DArray\"\n\n[params]\n\n"
		+ "compress/mode=2\ncompress/high_quality=true\ncompress/lossy_quality=0.7\ncompress/hdr_compression=1\n"
		+ "compress/channel_pack=1\nmipmaps/generate=true\nmipmaps/limit=-1\n"
		+ "slices/horizontal=1\nslices/vertical=%d\n" % slices)
	f.close()
	print("wrote ", path, " (", slices, " slices)")
