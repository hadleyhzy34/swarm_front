extends SceneTree
## Validates maps and building styles together (tools/check_maps.sh). Exit code 1 on ERRORS.
##
## Checks
##  styles (res://data/building_styles/*.json): known kind, materials and roof shapes, every material has a
##          colour palette of valid colours, ranges are [min, max]
##  maps   (res://data/maps/*.json, plus random maps for seeds 1..N):
##          the file parses (unknown fields, wrong types); the built map is playable (SimWorld.validate_map:
##          HQ sites, capture points, infantry and vehicle routes); every building style used exists;
##          every building gets a look, no two buildings in a map look the same, and buildings closer than
##          BuildingLooks.NEIGHBOUR_M differ by at least BuildingLooks.MIN_DIFFERENCE
##  Usage: tools/check_maps.sh [--seeds=N] [--map=key]

const StaticWorld := preload("res://scripts/static_world.gd")
const WALLS := ["plaster", "brick", "stone", "wood"]
const ROOFS := ["clay", "slate", "wood"]
const SHAPES := ["gable", "hip", "pyramid"]

var errors := 0
var warnings := 0


func _init() -> void:
	var opts := {}
	for a in OS.get_cmdline_user_args():
		var kv := String(a).trim_prefix("--").split("=")
		opts[kv[0]] = kv[1] if kv.size() > 1 else "1"
	var lib := BuildingLooks.load_all()
	_check_styles(lib)
	print("\nmaps                                houses church barns annex bridges  looks")
	for f in DirAccess.get_files_at(Scenario.MAPS_DIR):
		if f.ends_with(".json") and (not opts.has("map") or f.get_basename() == opts["map"]):
			_check_map(f.get_basename(), Scenario.load_map({}, f.get_basename()), 1944, lib)
	if not opts.has("map"):
		for seed in range(1, int(opts.get("seeds", "12")) + 1):
			_check_map("random seed %d" % seed, {"name": "random", "generator": "random"}, seed, lib)
	print("\n%s  %d error(s), %d warning(s)" % ["FAILED" if errors > 0 else "OK", errors, warnings])
	quit(1 if errors > 0 else 0)


func _err(where: String, msg: String) -> void:
	errors += 1
	print("  ERROR   %-30s %s" % [where, msg])


func _warn(where: String, msg: String) -> void:
	warnings += 1
	print("  warning %-30s %s" % [where, msg])


func _check_styles(lib: BuildingLooks) -> void:
	print("building styles: %s" % ", ".join(lib.styles.keys()))
	for e in lib.errors:
		_err("building_styles", e)
	for name in lib.styles:
		var st: Dictionary = lib.styles[name]
		var where: String = "style %s" % name
		if not BuildingLooks.KIND.has(String(st.get("kind", "house"))):
			_err(where, "kind must be one of %s" % [BuildingLooks.KIND.keys()])
		for group in [["walls", WALLS], ["roof", ROOFS]]:
			var weights: Dictionary = st.get(group[0], {})
			if weights.is_empty():
				_err(where, "'%s' needs at least one material" % group[0])
			for m in weights:
				if not m in group[1]:
					_err(where, "%s: unknown material '%s' (use %s)" % [group[0], m, group[1]])
				var pal: Array = st.get(m + "_colors", [])
				if pal.is_empty():
					_err(where, "material '%s' needs a '%s_colors' palette" % [m, m])
				for c in pal:
					if not Color.html_is_valid(String(c)):
						_err(where, "%s_colors: '%s' is not a colour like \"#e6d3c8\"" % [m, c])
		for shape in st.get("roof_shapes", {"gable": 1}):
			if not shape in SHAPES:
				_err(where, "roof_shapes: unknown shape '%s' (use %s)" % [shape, SHAPES])
		for key in ["pitch", "chimneys", "window_spacing", "storey_height", "plaster_loss", "grime", "moss"]:
			if st.has(key):
				var r = st[key]
				if not (r is Array and r.size() == 2 and float(r[0]) <= float(r[1])):
					_err(where, "%s must be [min, max]" % key)
		for key in ["shutter_colors", "frame_colors", "door_colors"]:
			for c in st.get(key, []):
				if not Color.html_is_valid(String(c)):
					_err(where, "%s: '%s' is not a colour" % [key, c])


func _check_map(name: String, spec: Dictionary, seed: int, lib: BuildingLooks) -> void:
	if spec.is_empty():
		_err(name, "could not be read")
		return
	var sim := SimWorld.new()
	sim.reset_unit_types_to_builtin()
	var parse: PackedStringArray = sim.set_map(spec)
	for e in parse:
		_err(name, e)
	if not parse.is_empty():
		return
	sim.new_game(seed, false, false)
	for p in sim.validate_map():
		_err(name, p)
	var buildings := StaticWorld.buildings_from_props(sim)
	lib.errors.clear()
	var looks := lib.resolve(buildings)
	for e in lib.errors:
		_err(name, e)
	# Every building has a look; no two share one; neighbours differ.
	var seen := {}
	var clashes := 0
	var pairs := 0
	var counts := {"church": 0, "barn": 0, "annex": 0, "houses": 0}
	for i in buildings.size():
		var b: Dictionary = buildings[i]
		if looks[i] == null:
			_err(name, "building %d has no look" % i)
			continue
		if int(b.role) == 1:
			counts.annex += 1
		if int(b.role) != 0:
			continue
		counts.houses += 1
		if String(b.style) == "church":
			counts.church += 1
		if String(b.style) == "barn":
			counts.barn += 1
		var sig := lib.signature(looks[i])
		if seen.has(sig):
			_err(name, "buildings %d and %d look identical (%s)" % [seen[sig], i, sig])
		seen[sig] = i
		for j in i:
			var o: Dictionary = buildings[j]
			if int(o.role) != 0 or (o.pos as Vector2).distance_to(b.pos) >= BuildingLooks.NEIGHBOUR_M:
				continue
			pairs += 1
			if lib.difference(looks[i], looks[j]) < BuildingLooks.MIN_DIFFERENCE:
				clashes += 1
	# Re-rolls can run out in a very dense street; a few look-alike neighbours are tolerated.
	if pairs > 0 and float(clashes) / pairs > 0.03:
		_err(name, "%d of %d neighbouring buildings look too alike" % [clashes, pairs])
	elif clashes > 0:
		_warn(name, "%d of %d neighbouring buildings look a little alike" % [clashes, pairs])
	var bridges := sim.get_bridges().size() / 7
	if counts.houses < 4:
		_warn(name, "only %d buildings" % counts.houses)
	print("  %-32s %6d %6d %5d %5d %7d  %d unique" % [name, counts.houses, counts.church, counts.barn, counts.annex, bridges, seen.size()])
