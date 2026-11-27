class_name Scenario
extends RefCounted
## Loads a scenario JSON (res://scenarios/*.json) and applies it to a SimWorld:
## who controls each side, starting resources and which units (by unit-type key) start where. Factions are applied by main.gd before new_game (faction_of()).
## Format and examples: docs/02_tutorials/01_SCENARIOS.md.

const DEFAULT_SPACING := {0: 3.0, 1: 8.0, 2: 12.0}  # by category: infantry, vehicle, structure


static func load_file(path: String) -> Dictionary:
	if not FileAccess.file_exists(path):
		push_error("scenario not found: " + path)
		return {}
	var data = JSON.parse_string(FileAccess.get_file_as_string(path))
	if not (data is Dictionary):
		push_error("scenario is not a JSON object: " + path)
		return {}
	return data


const MAPS_DIR := "res://data/maps/"


## The map to play (docs/02_tutorials/02_MAPS.md): `override` (the --map= option) if given, else the scenario's "map" field.
## Either may be a key (a file name in res://data/maps/), a res:// path, or (scenario only) an inline object.
## Returns {} for the built-in default map.
static func load_map(sc: Dictionary, override := "") -> Dictionary:
	var m = override if override != "" else sc.get("map", "")
	if m is Dictionary:
		return m
	var key := String(m)
	if key == "":
		return {}
	var path := key if key.begins_with("res://") else MAPS_DIR + key + ".json"
	if not FileAccess.file_exists(path):
		push_error("map not found: %s (maps are the files in %s)" % [path, MAPS_DIR])
		return {}
	var data = JSON.parse_string(FileAccess.get_file_as_string(path))
	if not (data is Dictionary):
		push_error("map is not a JSON object: " + path)
		return {}
	return data


## Faction key of a team ("allies", "wehrmacht", ...), or `fallback` if the scenario has none.
static func faction_of(sc: Dictionary, team: int, fallback: String) -> String:
	var teams: Array = sc.get("teams", [])
	return String(teams[team].get("faction", fallback)) if team < teams.size() else fallback


## Applies controllers, resources and starting units. Call right after
## sim.new_game(seed, false, false). Returns the number of units spawned.
static func apply(sim: SimWorld, sc: Dictionary) -> int:
	var total := 0
	var teams: Array = sc.get("teams", [])
	for t in mini(teams.size(), 2):
		var team: Dictionary = teams[t]
		var controller := String(team.get("controller", "player" if t == 0 else "ai"))
		if controller == "player" and t != 0:
			push_warning("team %d: only team 0 can be the player; using 'none'" % t)
		sim.set_team_ai(t, controller == "ai")
		sim.set_team_resources(t, float(team.get("manpower", 300.0)), float(team.get("fuel", 120.0)))
		for g in team.get("units", []):
			total += _spawn_group(sim, t, g)
	sim.finish_setup()
	return total


static func _spawn_group(sim: SimWorld, team: int, g: Dictionary) -> int:
	var type_name := String(g.get("type", ""))
	var type := sim.unit_type_from_name(type_name)
	if type < 0:
		push_error("scenario: unknown unit type '%s' (keys are the file names in res://data/units/)" % type_name)
		return 0
	var cat: int = sim.get_unit_type_info(type)["category"]
	var count := int(g.get("count", 1))
	var frame := sim.get_hq_frame(team)
	var fwd: Vector2 = frame["forward"]
	var right: Vector2 = frame["right"]
	var center := resolve_position(sim, team, g.get("at", "hq"))
	var off: Array = g.get("offset", [0, 0])  # [forward, right] metres in the team's frame
	center += fwd * float(off[0]) + right * float(off[1])
	var facing := atan2(fwd.y, fwd.x)
	var f = g.get("facing", "forward")
	if f is String and f == "backward":
		facing += PI
	elif f is float or f is int:
		facing = deg_to_rad(float(f))  # absolute: 0 = east (+x), 90 = south (+z)
	var placed := sim.spawn_group(team, type, count, center, facing, int(g.get("per_row", 5)),
		float(g.get("spacing", DEFAULT_SPACING.get(cat, 3.0))))
	if placed < count:
		push_warning("scenario: team %d %s placed %d/%d (blocked terrain)" % [team, type_name, placed, count])
	return placed


## "hq" | "enemy_hq" | "center" | "capture:N" | [x, z] (world metres)
static func resolve_position(sim: SimWorld, team: int, spec) -> Vector2:
	if spec is Array:
		return Vector2(float(spec[0]), float(spec[1]))
	var s := String(spec)
	var info := sim.get_map_info()
	if s == "hq":
		return sim.get_hq_frame(team)["pos"]
	if s == "enemy_hq":
		return sim.get_hq_frame(1 - team)["pos"]
	if s == "center":
		return (info["world_size"] as Vector2) * 0.5
	if s.begins_with("capture:"):
		var caps := sim.get_capture_points()
		var i := int(s.get_slice(":", 1))
		if i >= 0 and i * 6 + 2 < caps.size():
			return Vector2(caps[i * 6], caps[i * 6 + 2])
	push_error("scenario: bad position '%s'" % s)
	return sim.get_hq_frame(team)["pos"]
