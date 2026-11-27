#pragma once
// Unit types from data files (game/data/units/<key>.json; docs/02_tutorials/03_UNITS_AND_FACTIONS.md).
// The single JSON → UnitDef mapping, shared by the Godot extension (SimWorld::register_unit_type) and the headless
// Python env, so both build identical registries.
#include <string>
#include <vector>

#include "sf/json.h"
#include "sf/unit_types.h"

namespace sf {

// Field names and defaults as documented in the unit-type file reference.
UnitDef unit_def_from_json(const std::string& key, const Json& j);

// Replaces the registry with every <key>.json in `dir`, registered in key order. That is the same order as
// GameData.register() in the Godot client, so type ids match between the game and the headless env.
// Returns the number registered (-1 if the directory can't be read). Problems are appended to `errors`.
int load_unit_types_dir(const std::string& dir, std::vector<std::string>* errors = nullptr);

}  // namespace sf
