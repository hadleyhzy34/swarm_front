extends SceneTree
## Bakes an artist .glb into an instancing-ready UnitAsset.
##
##   tools/bake_unit.sh <unit_key> [--from=<previous_key>] [--fps=30]
##   (= godot --headless --path game --script res://tools/bake_unit.gd -- <unit_key> ...)
##
## Input : res://assets/units/<key>/<key>.glb        one skeleton, ANY number of skinned meshes
##         res://assets/units/<key>/<key>.unit.json  sidecar (facing, parts, material classes, team
##                                                   tint, LODs). ALWAYS exists after a bake: if missing it
##                                                   is copied from --from=<key> or generated from the
##                                                   model (marked "_generated": review it). See docs/02_tutorials/04_ADDING_A_UNIT.md
## Output: res://assets/units/<key>/<key>.unit.res
##
## Steps:
##  1. Evaluate every animation at a fixed fps; write each bone's skinning matrix
##     (bone_global_pose * bind_pose) per frame into an RGBA32F texture.
##  2. Merge all skinned meshes / surfaces into ONE surface (one draw per MultiMesh). Bone
##     indices -> CUSTOM0, weights -> CUSTOM1, (part, class, texture layer) -> CUSTOM2,
##     base colour factor + team tint -> COLOR. UVs and tangents are kept.
##  3. Pack each material's albedo / normal texture into Texture2DArrays (layer = material).
##  4. Generate LODs (meshoptimizer via ImporterMesh) and store one compacted mesh per LOD.

const UnitAssetScript := preload("res://scripts/unit_asset.gd")
const CLASSES := {"cloth": 0.0, "skin": 1.0, "hard": 2.0}
const LOD_TARGETS := [1.0, 0.30, 0.10, 0.035]  # fraction of LOD0 triangles
const DEFAULT_LOD_DISTANCES := [18.0, 40.0, 80.0]
## Rotation that turns the model's authored forward axis into the engine's +X.
const FORWARD_FIX := {"+x": 0.0, "-z": -PI / 2.0, "+z": PI / 2.0, "-x": PI}

var _cfg := {}


func _init() -> void:
	var key := ""
	var fps := 30.0
	var from := ""
	for a in OS.get_cmdline_user_args():
		var s := String(a)
		if s.begins_with("--from="):
			from = s.trim_prefix("--from=")
		elif s.begins_with("--fps="):
			fps = float(s.trim_prefix("--fps="))
		elif s.is_valid_float() and key != "":
			fps = float(s)  # legacy positional fps
		elif key == "":
			key = s
	if key == "":
		push_error("usage: tools/bake_unit.sh <unit_key> [--from=<previous_key>] [--fps=30]")
		quit(1)
		return
	quit(0 if bake(key, fps, from) else 1)


func bake(key: String, fps: float, from := "") -> bool:
	var dir := "res://assets/units/%s/" % key
	var src := dir + key + ".glb"
	var cfg_path := dir + key + ".unit.json"
	if not FileAccess.file_exists(src):
		# Common mistake: the export was saved into another model's folder.
		for other in DirAccess.get_directories_at("res://assets/units/"):
			var misplaced := "res://assets/units/%s/%s.glb" % [other, key]
			if FileAccess.file_exists(misplaced):
				push_error("%s is in the WRONG folder: found %s. Move it to %s (and delete the %s_*.png / .import files Godot extracted next to it)" % [
					key + ".glb", misplaced, src, key])
				return false
		push_error("%s not found. Each model needs its own folder: game/assets/units/%s/%s.glb" % [src, key, key])
		return false
	var scene: PackedScene = load(src)
	if scene == null:
		push_error("cannot load %s (run Godot --import first)" % src)
		return false
	var root := scene.instantiate()
	var skel: Skeleton3D = _first(root, "Skeleton3D")
	var ap: AnimationPlayer = _first(root, "AnimationPlayer")
	var mesh_nodes: Array = []
	for n in root.find_children("*", "MeshInstance3D", true, false):
		var mi := n as MeshInstance3D
		if mi.skin != null and mi.mesh != null:
			mesh_nodes.append(mi)
	if skel == null or mesh_nodes.is_empty():
		push_error("%s needs a Skeleton3D and at least one skinned MeshInstance3D" % src)
		return false
	var det := _detect_forward(skel, mesh_nodes)

	# ---- sidecar: a model is never baked without one
	if not FileAccess.file_exists(cfg_path):
		if not _create_sidecar(key, cfg_path, from, mesh_nodes, det):
			return false
	_cfg = JSON.parse_string(FileAccess.get_file_as_string(cfg_path))
	if not (_cfg is Dictionary):
		push_error("invalid JSON in " + cfg_path)
		return false
	print("  using sidecar ", cfg_path)
	if _cfg.get("_generated", false):
		push_warning("%s was generated automatically and not reviewed yet: check forward/parts/materials, then delete the \"_generated\" line" % cfg_path)

	# ---- unified bind table: one texture column per unique (bone, bind pose) across all meshes
	var columns: Array = []  # [bone_index, bind_pose]
	var mesh_bind_to_col: Array = []  # per mesh: PackedInt32Array
	for mi: MeshInstance3D in mesh_nodes:
		var remap := PackedInt32Array()
		for i in mi.skin.get_bind_count():
			var b := mi.skin.get_bind_bone(i)
			if b < 0:
				b = skel.find_bone(mi.skin.get_bind_name(i))
			var pose := mi.skin.get_bind_pose(i)
			var col := -1
			for c in columns.size():
				if columns[c][0] == b and (columns[c][1] as Transform3D).is_equal_approx(pose):
					col = c
					break
			if col < 0:
				col = columns.size()
				columns.append([b, pose])
			remap.append(col)
		mesh_bind_to_col.append(remap)

	# Which way does the model face? Detected from the feet (toes reach further from the ankle
	# than heels); the sidecar's "forward" overrides. A wrong axis = crab-walking units.
	var fwd := String(_cfg.get("forward", "auto")).to_lower()
	if fwd == "auto":
		if det.is_empty():
			push_warning("could not detect the model's facing (no foot/toe bones); assuming +x. Set \"forward\" in %s" % cfg_path)
			fwd = "+x"
		else:
			fwd = det["axis"]
			print("  forward auto-detected: %s (confidence %.1f; toe reach %s)" % [fwd, det["confidence"], det["reach"]])
			if det["confidence"] < 1.25:
				push_warning("facing detection is uncertain (%.2f). Check walkers in the Unit Lab and set \"forward\" in %s" % [det["confidence"], cfg_path])
	elif not det.is_empty() and det["axis"] != fwd and det["confidence"] >= 1.3:
		push_warning("sidecar says forward %s but the feet point %s (confidence %.1f): units will walk sideways if the sidecar is wrong" % [fwd, det["axis"], det["confidence"]])
	if not FORWARD_FIX.has(fwd):
		push_error("sidecar 'forward' must be one of %s or \"auto\"" % [FORWARD_FIX.keys()])
		return false
	var fix := Transform3D(Basis(Vector3.UP, FORWARD_FIX[fwd]), Vector3.ZERO)

	# ---- 1. bone animation texture
	var clips: Array[Dictionary] = []
	var rows: Array = []
	var names: PackedStringArray = ap.get_animation_list() if ap else PackedStringArray()
	for anim_name in names:
		var anim := ap.get_animation(anim_name)
		if anim_name == "RESET":
			continue
		var clip_name := String(anim_name).trim_suffix("_loop").trim_suffix("-loop")
		var loop := anim.loop_mode != Animation.LOOP_NONE or String(anim_name).ends_with("_loop")
		var frames := int(round(anim.length * fps)) + 1
		clips.append({"name": clip_name, "start": rows.size(), "frames": frames, "fps": fps, "loop": loop})
		for f in frames:
			rows.append(_skin_row(skel, columns, anim, minf(f / fps, anim.length), fix))
		print("  clip %-8s %5.2fs  %3d frames  loop=%s" % [clip_name, anim.length, frames, loop])
	var ncols := columns.size()
	var img := Image.create_empty(ncols * 3, rows.size(), false, Image.FORMAT_RGBAF)
	for y in rows.size():
		var r: PackedFloat32Array = rows[y]
		for i in ncols:
			for k in 3:
				var o := i * 12 + k * 4
				img.set_pixel(i * 3 + k, y, Color(r[o], r[o + 1], r[o + 2], r[o + 3]))

	# ---- 2./3. merge meshes, collect material layers
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	var tangents := PackedFloat32Array()
	var uvs := PackedVector2Array()
	var colors := PackedColorArray()
	var c0 := PackedFloat32Array()
	var c1 := PackedFloat32Array()
	var c2 := PackedFloat32Array()
	var indices := PackedInt32Array()
	var part_names := PackedStringArray(["body"])
	var layer_of := {}  # material key -> texture layer
	var albedo_images: Array[Image] = []
	var normal_images: Array[Image] = []
	var tex_size := int(_cfg.get("texture_size", 512))
	var any_texture := false

	for m in mesh_nodes.size():
		var mi: MeshInstance3D = mesh_nodes[m]
		var remap: PackedInt32Array = mesh_bind_to_col[m]
		var mesh_part := _part_for_mesh(mi, part_names)
		for s in mi.mesh.get_surface_count():
			var arr := mi.mesh.surface_get_arrays(s)
			var mat := mi.mesh.surface_get_material(s)
			var mname: String = mat.resource_name if mat else mi.mesh.surface_get_name(s)
			var info := _material_info(mname, part_names, String(mi.name))
			var part: int = mesh_part if mesh_part > 0 else info["part"]
			var base_col := Color(1, 1, 1)
			var layer := -1.0
			if mat is BaseMaterial3D:
				var bm := mat as BaseMaterial3D
				base_col = bm.albedo_color.srgb_to_linear()
				if bm.albedo_texture:
					if not layer_of.has(mname):
						layer_of[mname] = albedo_images.size()
						albedo_images.append(_load_image(bm.albedo_texture, tex_size, false))
						normal_images.append(_load_image(bm.normal_texture, tex_size, true) if bm.normal_texture else _flat_normal(tex_size))
					layer = float(layer_of[mname])
					any_texture = true
			var sv: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
			var sn: PackedVector3Array = arr[Mesh.ARRAY_NORMAL]
			var st = arr[Mesh.ARRAY_TANGENT]
			var su = arr[Mesh.ARRAY_TEX_UV]
			var sb = arr[Mesh.ARRAY_BONES]
			var sw = arr[Mesh.ARRAY_WEIGHTS]
			var si: PackedInt32Array = arr[Mesh.ARRAY_INDEX]
			var bpv: int = sb.size() / sv.size()
			var base := verts.size()
			for v in sv.size():
				verts.append(sv[v])
				normals.append(sn[v])
				if st != null and st.size() >= (v + 1) * 4:
					tangents.append_array([st[v * 4], st[v * 4 + 1], st[v * 4 + 2], st[v * 4 + 3]])
				else:
					tangents.append_array([1.0, 0.0, 0.0, 1.0])
				uvs.append(su[v] if su != null and su.size() > v else Vector2.ZERO)
				colors.append(Color(base_col.r, base_col.g, base_col.b, info["team"]))
				# Keep the 4 strongest influences, renormalised (handles 8-weight meshes).
				var bw := _top4(sb, sw, v, bpv)
				for k in 4:
					c0.append(float(remap[bw[k][0]]) if bw[k][1] > 0.0 else 0.0)
					c1.append(bw[k][1])
				c2.append_array([float(part), info["class"], layer, 0.0])
			for i in si:
				indices.append(base + i)

	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_TANGENT] = tangents
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_COLOR] = colors
	arrays[Mesh.ARRAY_CUSTOM0] = c0
	arrays[Mesh.ARRAY_CUSTOM1] = c1
	arrays[Mesh.ARRAY_CUSTOM2] = c2
	arrays[Mesh.ARRAY_INDEX] = indices
	var fmt := (Mesh.ARRAY_CUSTOM_RGBA_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT) \
		| (Mesh.ARRAY_CUSTOM_RGBA_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM1_SHIFT) \
		| (Mesh.ARRAY_CUSTOM_RGBA_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM2_SHIFT)

	# ---- 4. LODs: simplify once, then keep one compacted mesh per LOD target
	var im := ImporterMesh.new()
	im.add_surface(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, null, "unit", fmt)
	im.generate_lods(float(_cfg.get("lod_merge_angle", 60.0)), 90.0, [])
	var lod_index_sets: Array = [indices]
	var tri0 := indices.size() / 3
	for target in LOD_TARGETS.slice(1):
		var best: PackedInt32Array = lod_index_sets[-1]
		for l in im.get_surface_lod_count(0):
			var li: PackedInt32Array = im.get_surface_lod_indices(0, l)
			if li.size() / 3 >= int(tri0 * target) and li.size() < best.size():
				best = li
		if best.size() < (lod_index_sets[-1] as PackedInt32Array).size():
			lod_index_sets.append(best)
	var lod_meshes: Array[ArrayMesh] = []
	var lod_tris := PackedInt32Array()
	for li: PackedInt32Array in lod_index_sets:
		lod_meshes.append(_compact_mesh(arrays, li, fmt))
		lod_tris.append(li.size() / 3)
	# Godot's simplifier stops early on detailed, seam-heavy meshes. Re-simplify the last LOD
	# from its own output until it reaches the far-LOD target (or stops improving).
	var far_target := int(_cfg.get("far_lod_triangles", 600))
	var guard := 0
	while lod_tris[-1] > far_target and guard < 6:
		guard += 1
		var last: ArrayMesh = lod_meshes[-1]
		var la := last.surface_get_arrays(0)
		var im2 := ImporterMesh.new()
		im2.add_surface(Mesh.PRIMITIVE_TRIANGLES, la, [], {}, null, "unit", fmt)
		im2.generate_lods(float(_cfg.get("lod_merge_angle", 60.0)), 90.0, [])
		var best: PackedInt32Array = la[Mesh.ARRAY_INDEX]
		for l in im2.get_surface_lod_count(0):
			var li: PackedInt32Array = im2.get_surface_lod_indices(0, l)
			if li.size() / 3 >= far_target and li.size() < best.size():
				best = li
		if best.size() / 3 > int(lod_tris[-1] * 0.85):
			break  # not improving any more
		if lod_meshes.size() < LOD_TARGETS.size():
			lod_meshes.append(_compact_mesh(la, best, fmt))
			lod_tris.append(best.size() / 3)
		else:
			lod_meshes[-1] = _compact_mesh(la, best, fmt)
			lod_tris[-1] = best.size() / 3

	var asset = UnitAssetScript.new()
	asset.mesh = lod_meshes[0]
	asset.lod_meshes = lod_meshes
	asset.lod_triangles = lod_tris
	var dists: Array = _cfg.get("lod_distances", DEFAULT_LOD_DISTANCES)
	asset.lod_distances = PackedFloat32Array(dists.slice(0, lod_meshes.size() - 1))
	asset.anim_texture = ImageTexture.create_from_image(img)
	asset.clips = clips
	asset.part_names = part_names
	asset.bone_count = ncols
	asset.triangle_count = tri0
	asset.normal_strength = float(_cfg.get("normal_strength", 0.6))
	asset.scale = float(_cfg.get("scale", 1.0))
	asset.forward = fwd
	asset.forward_detected = String(det.get("axis", ""))
	asset.forward_confidence = float(det.get("confidence", 0.0))
	asset.move_speed = float(_cfg.get("move_speed", 2.2))
	asset.default_parts = PackedStringArray(_cfg.get("default_parts", []))
	if any_texture:
		asset.albedo_layers = albedo_images
		asset.normal_layers = normal_images
	var dst := dir + key + ".unit.res"
	var err := ResourceSaver.save(asset, dst)
	if err != OK:
		push_error("save failed: %s" % error_string(err))
		return false
	print("baked %s -> %s" % [src, dst])
	print("  %d meshes merged, %d bone columns, %d frames (anim texture %dx%d)" % [mesh_nodes.size(), ncols, rows.size(), img.get_width(), img.get_height()])
	print("  LOD triangles %s at distances %s m" % [lod_tris, asset.lod_distances])
	print("  texture layers %d (%dx%d), parts %s" % [albedo_images.size(), tex_size, tex_size, part_names])
	print("  forward %s, default parts %s, move clip speed %.1f m/s" % [fwd, asset.default_parts, asset.move_speed])
	root.free()
	return true


# ------------------------------------------------------------------ helpers

## Writes <key>.unit.json: a copy of --from's sidecar, or one generated from the model itself.
func _create_sidecar(key: String, cfg_path: String, from: String, mesh_nodes: Array, det: Dictionary) -> bool:
	var cfg := {}
	if from != "":
		var from_path := "res://assets/units/%s/%s.unit.json" % [from, from]
		if not FileAccess.file_exists(from_path):
			push_error("--from=%s: %s does not exist" % [from, from_path])
			return false
		cfg = JSON.parse_string(FileAccess.get_file_as_string(from_path))
		cfg["_doc"] = "Copied from %s by bake_unit (new version of that model). Review if meshes/materials changed." % from
		# New meshes in this version that the copied sidecar doesn't know about: listed so you notice.
		var known: Dictionary = cfg.get("parts", {})
		var new_meshes := []
		for mi: MeshInstance3D in mesh_nodes:
			if not known.has(String(mi.name)) and not known.has(mi.mesh.resource_name):
				new_meshes.append(String(mi.name))
		if not new_meshes.is_empty():
			cfg["_new_meshes"] = new_meshes
			print("  meshes not in %s's sidecar (always visible unless mapped in \"parts\"): %s" % [from, new_meshes])
	else:
		cfg["_doc"] = "Generated by bake_unit from the model. Review every field, then delete \"_generated\". See docs/02_tutorials/04_ADDING_A_UNIT.md."
		cfg["_generated"] = true
		cfg["forward"] = String(det.get("axis", "+x"))
		cfg["move_speed"] = 2.2
		cfg["default_parts"] = []
		var parts := {}
		var mats := {}
		for mi: MeshInstance3D in mesh_nodes:
			parts[String(mi.name)] = ""  # "" = always visible; or a part name like "rifle", "gear"
			for s in mi.mesh.get_surface_count():
				var m := mi.mesh.surface_get_material(s)
				var mname: String = m.resource_name if m else mi.mesh.surface_get_name(s)
				if not mats.has(mname):
					mats[mname] = {"class": _guess_class(mname), "team": 0.0}
		cfg["parts"] = parts
		cfg["materials"] = mats
		cfg["lod_distances"] = DEFAULT_LOD_DISTANCES
		cfg["far_lod_triangles"] = 600
		cfg["normal_strength"] = 0.6
		cfg["texture_size"] = 512
	var f := FileAccess.open(cfg_path, FileAccess.WRITE)
	if f == null:
		push_error("cannot write " + cfg_path)
		return false
	f.store_string(JSON.stringify(cfg, "  ") + "\n")
	f.close()
	print("  CREATED sidecar %s (%s) - review it" % [cfg_path, ("copied from " + from) if from != "" else "generated"])
	return true


func _guess_class(material_name: String) -> String:
	var n := material_name.to_lower()
	if n.contains("skin") or n.contains("face") or n.contains("hand"):
		return "skin"
	for k in ["steel", "metal", "iron", "silver", "gun", "helmet", "dark", "wood", "walnut", "leather", "boot", "eye", "glass", "rubber"]:
		if n.contains(k):
			return "hard"
	return "cloth"

## Facing from foot geometry: for vertices driven mainly by a foot/toe bone, measure how far
## they reach from that bone's rest position along +-X and +-Z (in model space). The toes
## make the forward direction the longest reach. Returns {axis, confidence, reach} or {}.
func _detect_forward(skel: Skeleton3D, mesh_nodes: Array) -> Dictionary:
	var feet := {}
	for b in skel.get_bone_count():
		var n := skel.get_bone_name(b).to_lower()
		if n.contains("foot") or n.contains("toe") or n.contains("ankle"):
			feet[b] = true
	if feet.is_empty():
		return {}
	var reach := {"+x": 0.0, "-x": 0.0, "+z": 0.0, "-z": 0.0}
	for mi: MeshInstance3D in mesh_nodes:
		var skin := mi.skin
		var bind_bone := PackedInt32Array()
		var bind_origin: Array[Vector3] = []
		for i in skin.get_bind_count():
			var bb := skin.get_bind_bone(i)
			bind_bone.append(bb if bb >= 0 else skel.find_bone(skin.get_bind_name(i)))
			bind_origin.append(skin.get_bind_pose(i).affine_inverse().origin)  # bone rest position, mesh space
		for s in mi.mesh.get_surface_count():
			var arr := mi.mesh.surface_get_arrays(s)
			var sv: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
			var sb = arr[Mesh.ARRAY_BONES]
			var sw = arr[Mesh.ARRAY_WEIGHTS]
			if sb == null or sv.is_empty():
				continue
			var bpv: int = sb.size() / sv.size()
			for v in sv.size():
				var best_k := 0
				for k in bpv:
					if sw[v * bpv + k] > sw[v * bpv + best_k]:
						best_k = k
				if sw[v * bpv + best_k] < 0.5:
					continue
				var bind: int = sb[v * bpv + best_k]
				if bind >= bind_bone.size() or not feet.has(bind_bone[bind]):
					continue
				var o: Vector3 = sv[v] - bind_origin[bind]
				reach["+x"] = maxf(reach["+x"], o.x)
				reach["-x"] = maxf(reach["-x"], -o.x)
				reach["+z"] = maxf(reach["+z"], o.z)
				reach["-z"] = maxf(reach["-z"], -o.z)
	var axes := reach.keys()
	axes.sort_custom(func(a, b): return reach[a] > reach[b])
	if reach[axes[0]] <= 0.0:
		return {}
	var rounded := {}
	for k in reach:
		rounded[k] = snappedf(reach[k], 0.01)
	return {"axis": axes[0], "confidence": reach[axes[0]] / maxf(reach[axes[1]], 0.001), "reach": rounded}


func _part_for_mesh(mi: MeshInstance3D, part_names: PackedStringArray) -> int:
	var parts: Dictionary = _cfg.get("parts", {})
	for k in [String(mi.name), mi.mesh.resource_name]:
		if parts.has(k) and String(parts[k]) != "":
			return _part_id(String(parts[k]), part_names)
	return 0


func _part_id(part_name: String, part_names: PackedStringArray) -> int:
	var i := part_names.find(part_name)
	if i < 0:
		part_names.append(part_name)
		i = part_names.size() - 1
	if i > 8:
		push_error("more than 8 optional parts; '%s' will always be visible" % part_name)
		return 0
	return i


func _material_info(mname: String, part_names: PackedStringArray, mesh_name: String) -> Dictionary:
	# 1) naming rule  p<part>_<name>[__team][__skin][__hard]
	var info := {"part": 0, "team": 0.0, "class": CLASSES["cloth"]}
	var flags := mname.split("__")
	var head := flags[0]
	var us := head.find("_")
	if head.begins_with("p") and us > 1 and head.substr(1, us - 1).is_valid_int():
		var pid := int(head.substr(1, us - 1))
		while part_names.size() <= pid:
			part_names.append("")
		if part_names[pid] == "":
			part_names[pid] = head.substr(us + 1)
		info["part"] = pid
	for f in flags.slice(1):
		if f == "team":
			info["team"] = 1.0
		elif CLASSES.has(f):
			info["class"] = CLASSES[f]
	# 2) sidecar overrides: "<mesh node>/<material>" first, then "<material>"
	var mats: Dictionary = _cfg.get("materials", {})
	var mkey := mesh_name + "/" + mname if mats.has(mesh_name + "/" + mname) else mname
	if mats.has(mkey):
		var m: Dictionary = mats[mkey]
		if m.has("class"):
			info["class"] = CLASSES.get(String(m["class"]), 0.0)
		if m.has("team"):
			info["team"] = float(m["team"])
		if m.has("part"):
			info["part"] = _part_id(String(m["part"]), part_names)
	return info


func _top4(sb, sw, v: int, bpv: int) -> Array:
	var inf: Array = []
	for k in bpv:
		inf.append([int(sb[v * bpv + k]), float(sw[v * bpv + k])])
	inf.sort_custom(func(a, b): return a[1] > b[1])
	inf = inf.slice(0, 4)
	while inf.size() < 4:
		inf.append([0, 0.0])
	var total := 0.0
	for e in inf:
		total += e[1]
	if total > 0.0:
		for e in inf:
			e[1] = e[1] / total
	return inf


func _load_image(tex: Texture2D, size: int, is_normal: bool) -> Image:
	var img: Image = null
	# Prefer the source file (lossless); fall back to the imported (maybe compressed) texture.
	if tex.resource_path != "" and FileAccess.file_exists(tex.resource_path):
		img = Image.load_from_file(ProjectSettings.globalize_path(tex.resource_path))
	if img == null:
		img = tex.get_image()
		if img.is_compressed():
			img.decompress()
	img.convert(Image.FORMAT_RGBA8)
	if img.get_width() != size or img.get_height() != size:
		img.resize(size, size, Image.INTERPOLATE_LANCZOS)
	img.generate_mipmaps(is_normal)
	return img


func _flat_normal(size: int) -> Image:
	var img := Image.create_empty(size, size, false, Image.FORMAT_RGBA8)
	img.fill(Color(0.5, 0.5, 1.0, 1.0))
	img.generate_mipmaps(true)
	return img


func _compact_mesh(arrays: Array, idx: PackedInt32Array, fmt: int) -> ArrayMesh:
	# Copy only the vertices this LOD references (less memory; same GPU work per index).
	var remap := {}
	var out := []
	out.resize(Mesh.ARRAY_MAX)
	var vtx := PackedVector3Array()
	var nrm := PackedVector3Array()
	var tan := PackedFloat32Array()
	var uv := PackedVector2Array()
	var col := PackedColorArray()
	var c0 := PackedFloat32Array()
	var c1 := PackedFloat32Array()
	var c2 := PackedFloat32Array()
	var new_idx := PackedInt32Array()
	var sv: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var sn: PackedVector3Array = arrays[Mesh.ARRAY_NORMAL]
	var st: PackedFloat32Array = arrays[Mesh.ARRAY_TANGENT]
	var su: PackedVector2Array = arrays[Mesh.ARRAY_TEX_UV]
	var sc: PackedColorArray = arrays[Mesh.ARRAY_COLOR]
	var s0: PackedFloat32Array = arrays[Mesh.ARRAY_CUSTOM0]
	var s1: PackedFloat32Array = arrays[Mesh.ARRAY_CUSTOM1]
	var s2: PackedFloat32Array = arrays[Mesh.ARRAY_CUSTOM2]
	new_idx.resize(idx.size())
	for i in idx.size():
		var v: int = idx[i]
		var n: int = remap.get(v, -1)
		if n < 0:
			n = vtx.size()
			remap[v] = n
			vtx.append(sv[v])
			nrm.append(sn[v])
			uv.append(su[v])
			col.append(sc[v])
			for k in 4:
				tan.append(st[v * 4 + k])
				c0.append(s0[v * 4 + k])
				c1.append(s1[v * 4 + k])
				c2.append(s2[v * 4 + k])
		new_idx[i] = n
	out[Mesh.ARRAY_VERTEX] = vtx
	out[Mesh.ARRAY_NORMAL] = nrm
	out[Mesh.ARRAY_TANGENT] = tan
	out[Mesh.ARRAY_TEX_UV] = uv
	out[Mesh.ARRAY_COLOR] = col
	out[Mesh.ARRAY_CUSTOM0] = c0
	out[Mesh.ARRAY_CUSTOM1] = c1
	out[Mesh.ARRAY_CUSTOM2] = c2
	out[Mesh.ARRAY_INDEX] = new_idx
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, out, [], {}, fmt)
	# Animated poses leave the rest-pose bounds (e.g. lying down): pad the AABB.
	var aabb := mesh.get_aabb()
	var r := maxf(aabb.size.y, maxf(aabb.size.x, aabb.size.z))
	mesh.custom_aabb = AABB(Vector3(-r, -0.2, -r), Vector3(2.0 * r, r + 0.4, 2.0 * r))
	return mesh


## Skinning matrices for all columns at time t: 12 floats each (rows of a 3x4 matrix).
func _skin_row(skel: Skeleton3D, columns: Array, anim: Animation, t: float, fix: Transform3D) -> PackedFloat32Array:
	var n := skel.get_bone_count()
	var pos: Array[Vector3] = []
	var rot: Array[Quaternion] = []
	var scl: Array[Vector3] = []
	for b in n:
		var rest := skel.get_bone_rest(b)
		pos.append(rest.origin)
		rot.append(rest.basis.get_rotation_quaternion())
		scl.append(rest.basis.get_scale())
	for tr in anim.get_track_count():
		var bone := skel.find_bone(String(anim.track_get_path(tr).get_concatenated_subnames()))
		if bone < 0:
			continue
		match anim.track_get_type(tr):
			Animation.TYPE_POSITION_3D:
				pos[bone] = anim.position_track_interpolate(tr, t)
			Animation.TYPE_ROTATION_3D:
				rot[bone] = anim.rotation_track_interpolate(tr, t)
			Animation.TYPE_SCALE_3D:
				scl[bone] = anim.scale_track_interpolate(tr, t)
	var global: Array[Transform3D] = []
	global.resize(n)
	var done := PackedByteArray()
	done.resize(n)
	for b in n:
		_global_pose(skel, b, pos, rot, scl, global, done)
	var out := PackedFloat32Array()
	out.resize(columns.size() * 12)
	for i in columns.size():
		var m: Transform3D = fix * global[columns[i][0]] * (columns[i][1] as Transform3D)
		for k in 3:
			out[i * 12 + k * 4 + 0] = m.basis.x[k]
			out[i * 12 + k * 4 + 1] = m.basis.y[k]
			out[i * 12 + k * 4 + 2] = m.basis.z[k]
			out[i * 12 + k * 4 + 3] = m.origin[k]
	return out


func _global_pose(skel: Skeleton3D, b: int, pos: Array[Vector3], rot: Array[Quaternion], scl: Array[Vector3],
		global: Array[Transform3D], done: PackedByteArray) -> Transform3D:
	if done[b] == 1:
		return global[b]
	var local := Transform3D(Basis(rot[b]).scaled(scl[b]), pos[b])
	var p := skel.get_bone_parent(b)
	global[b] = local if p < 0 else _global_pose(skel, p, pos, rot, scl, global, done) * local
	done[b] = 1
	return global[b]


func _first(node: Node, type: String) -> Node:
	if node.is_class(type):
		return node
	var found := node.find_children("*", type, true, false)
	return found[0] if found.size() > 0 else null
