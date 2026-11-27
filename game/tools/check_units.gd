extends SceneTree
## Validates models, unit types, factions and scenarios together (tools/check_units.sh).
## Exit code 1 if there are ERRORS (packaging refuses to build); WARNINGS are printed only.
##
## Checks
##  models  (res://assets/units/<key>/): .glb present, sidecar present + reviewed, baked, bake
##           newer than .glb and sidecar, facing agrees with the feet
##  units   (res://data/units/*.json):   model baked, parts exist, animation clips exist,
##           stance enter/exit times match the transition clips
##  factions / scenarios: every referenced unit type / faction exists

const ASSETS := "res://assets/units/"
const STATES := ["idle", "walk", "run", "ready", "aim", "fire", "stow",
	"crouch_enter", "crouch_idle", "crouch_fire", "crouch_exit",
	"prone_enter", "prone_idle", "prone_fire", "prone_exit",
	"death", "death_unarmed", "death_prone"]

var errors := 0
var warnings := 0


func _init() -> void:
	var data := GameData.load_all()
	var assets := _check_models()
	_check_unit_types(data, assets)
	_check_factions(data)
	_check_scenarios(data)
	print("\n%s  %d error(s), %d warning(s)" % ["FAILED" if errors > 0 else "OK", errors, warnings])
	quit(1 if errors > 0 else 0)


func _err(where: String, msg: String) -> void:
	errors += 1
	print("  ERROR   %-34s %s" % [where, msg])


func _warn(where: String, msg: String) -> void:
	warnings += 1
	print("  warning %-34s %s" % [where, msg])


func _mtime(path: String) -> int:
	return FileAccess.get_modified_time(path) if FileAccess.file_exists(path) else 0


func _check_models() -> Dictionary:
	print("models (%s)" % ASSETS)
	var out := {}
	for key in DirAccess.get_directories_at(ASSETS):
		var d := ASSETS + key + "/"
		var glb := d + key + ".glb"
		var side := d + key + ".unit.json"
		var res := d + key + ".unit.res"
		var where := "assets/units/" + key
		var before := errors
		for f in DirAccess.get_files_at(d):
			if f.ends_with(".glb") and f.get_basename() != key:
				_err(where, "%s is in the wrong folder: move it to assets/units/%s/ (and delete the %s_*.png/.import files extracted here)" % [f, f.get_basename(), f.get_basename()])
		if not FileAccess.file_exists(glb):
			_warn(where, "no %s.glb (folder ignored)" % key)
			continue
		if not FileAccess.file_exists(side):
			_err(where, "missing sidecar %s.unit.json -> run: tools/bake_unit.sh %s --from=<previous version>  (or without --from to generate one)" % [key, key])
		else:
			var cfg = JSON.parse_string(FileAccess.get_file_as_string(side))
			if not (cfg is Dictionary):
				_err(where, "sidecar is not valid JSON")
			elif cfg.get("_generated", false):
				_warn(where, "sidecar was auto-generated and not reviewed (delete \"_generated\" after checking it)")
			elif not cfg.has("forward"):
				_warn(where, "sidecar has no \"forward\" (relies on auto-detection)")
		if not FileAccess.file_exists(res):
			_err(where, "not baked -> run: tools/bake_unit.sh " + key)
			continue
		if _mtime(res) < _mtime(glb) or _mtime(res) < _mtime(side):
			_err(where, "bake is OLDER than the .glb or sidecar -> run: tools/bake_unit.sh " + key)
		var asset = load(res)
		if asset == null:
			_err(where, "cannot load " + res)
			continue
		out[key] = asset
		if asset.forward_detected != "" and asset.forward_detected != asset.forward and asset.forward_confidence >= 1.3:
			_warn(where, "baked facing %s but the feet point %s (confidence %.1f): units may walk sideways" % [asset.forward, asset.forward_detected, asset.forward_confidence])
		print("  %-7s %-34s forward %s, %d clips, parts %s" % ["ok" if errors == before else "", where, asset.forward, asset.clips.size(), asset.part_names.slice(1)])
	return out


func _check_unit_types(data: GameData, assets: Dictionary) -> void:
	print("unit types (res://data/units/)")
	for key in data.units:
		var where := "data/units/%s.json" % key
		var u: Dictionary = data.units[key]
		var v: Dictionary = u.get("visual", {})
		if not v.has("model"):
			continue
		var model := String(v["model"])
		if not assets.has(model):
			_err(where, "visual.model '%s' is not a baked model" % model)
			continue
		var asset = assets[model]
		for p in v.get("parts", []):
			if not asset.part_names.has(p):
				_err(where, "part '%s' not in model %s (parts: %s) -> map the mesh in %s.unit.json \"parts\"" % [p, model, asset.part_names.slice(1), model])
		var clip_len := {}
		for c in asset.clips:
			clip_len[c["name"]] = (int(c["frames"]) - 1) / float(c["fps"])
		var anims: Dictionary = v.get("anims", {})
		for st in anims:
			if not STATES.has(st):
				_err(where, "unknown animation state '%s'" % st)
			elif not clip_len.has(anims[st]):
				_err(where, "state '%s' -> clip '%s' not in model %s" % [st, anims[st], model])
		# Stance transition times should match their clips (the sim waits exactly this long).
		var stances: Dictionary = u.get("stances", {})
		for pair in [["crouch", "enter_time", "crouch_enter"], ["crouch", "exit_time", "crouch_exit"],
				["prone", "enter_time", "prone_enter"], ["prone", "exit_time", "prone_exit"]]:
			if stances.has(pair[0]) and anims.has(pair[2]) and clip_len.has(anims[pair[2]]):
				var t := float(stances[pair[0]].get(pair[1], 0.8))
				var c: float = clip_len[anims[pair[2]]]
				if absf(t - c) > 0.15:
					_warn(where, "stances.%s.%s = %.2f s but clip '%s' is %.2f s (it will be played faster/slower)" % [pair[0], pair[1], t, anims[pair[2]], c])
		print("  ok      %-34s model %s" % [where, model])


func _check_factions(data: GameData) -> void:
	print("factions (res://data/factions/)")
	for key in data.factions:
		var f: Dictionary = data.factions[key]
		var where := "data/factions/%s.json" % key
		var refs: Array = [f.get("hq", "hq")] + f.get("roster", []) + f.get("ai_build_order", [])
		for k in refs:
			if not data.units.has(k):
				_err(where, "unknown unit type '%s'" % k)
		print("  %-7s %-34s roster %s" % ["ok" if refs.all(func(k): return data.units.has(k)) else "", where, f.get("roster", [])])


func _check_scenarios(data: GameData) -> void:
	print("scenarios (res://scenarios/)")
	for file in DirAccess.get_files_at("res://scenarios/"):
		if not file.ends_with(".json"):
			continue
		var where := "scenarios/" + file
		var before := errors
		var sc = JSON.parse_string(FileAccess.get_file_as_string("res://scenarios/" + file))
		if not (sc is Dictionary):
			_err(where, "not valid JSON")
			continue
		for team in sc.get("teams", []):
			var fk := String(team.get("faction", ""))
			if fk != "" and not data.factions.has(fk):
				_err(where, "unknown faction '%s'" % fk)
			for g in team.get("units", []):
				var t := String(g.get("type", ""))
				if not data.units.has(t):
					var by_name := false
					for k in data.units:
						by_name = by_name or String(data.units[k].get("name", "")) == t
					if not by_name:
						_err(where, "unknown unit type '%s' (keys = file names in data/units/)" % t)
		if errors == before:
			print("  ok      %-34s" % where)
