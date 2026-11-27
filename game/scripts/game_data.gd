class_name GameData
extends RefCounted
## Data-driven unit types and factions (docs/02_tutorials/03_UNITS_AND_FACTIONS.md).
##
##   res://data/units/<key>.json     one file = one unit type (stats, weapon, cost, visual)
##   res://data/factions/<key>.json  one file = one faction (HQ type, roster, AI build order)
##
## Any faction may list any unit type. Load once, register into the SimWorld BEFORE new_game.

const UNITS_DIR := "res://data/units/"
const FACTIONS_DIR := "res://data/factions/"

var units := {}     # unit key -> definition Dictionary
var factions := {}  # faction key -> definition Dictionary
var type_keys: Array[String] = []  # sim type id -> unit key (filled by register())


static func load_all() -> GameData:
	var d := GameData.new()
	d.units = _load_dir(UNITS_DIR)
	d.factions = _load_dir(FACTIONS_DIR)
	return d


static func _load_dir(dir: String) -> Dictionary:
	var out := {}
	var files := DirAccess.get_files_at(dir)
	files.sort()
	for f in files:
		if not f.ends_with(".json"):
			continue
		var data = JSON.parse_string(FileAccess.get_file_as_string(dir + f))
		if data is Dictionary:
			out[f.get_basename()] = data
		else:
			push_error("invalid JSON: " + dir + f)
	return out


## Replaces the simulation's unit registry with these definitions (sorted by key).
func register(sim: SimWorld) -> void:
	sim.clear_unit_types()
	type_keys.clear()
	var keys := units.keys()
	keys.sort()
	for key in keys:
		var id := sim.register_unit_type(key, units[key])
		if id < 0:
			push_error("could not register unit type '%s'" % key)
			continue
		while type_keys.size() <= id:
			type_keys.append("")
		type_keys[id] = key


func apply_faction(sim: SimWorld, team: int, faction_key: String) -> bool:
	if not factions.has(faction_key):
		push_error("unknown faction '%s' (have: %s)" % [faction_key, factions.keys()])
		return false
	return sim.set_team_faction(team, faction_key, factions[faction_key])


func faction_name(faction_key: String) -> String:
	return String(factions.get(faction_key, {}).get("name", faction_key))


## Visual block of a unit type: {"model": key, "parts": [...]} or {"placeholder": kind}.
func visual(type_id: int) -> Dictionary:
	if type_id < 0 or type_id >= type_keys.size():
		return {}
	return units.get(type_keys[type_id], {}).get("visual", {})


## Unit types drawn with a given model (used by the Unit Lab to show real loadouts).
func types_using_model(model: String) -> Array:
	var out := []
	var keys := units.keys()
	keys.sort()
	for key in keys:
		var v: Dictionary = units[key].get("visual", {})
		if v.get("model", "") == model:
			out.append({"key": key, "name": units[key].get("name", key), "parts": v.get("parts", [])})
	return out
