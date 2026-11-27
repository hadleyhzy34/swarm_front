#pragma once
// Start layouts for the self-play envs (BattleEnv for M2, BodyEnv for M3): where each side's units appear.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "sf/world.h"

namespace sf {

enum class SpawnLayout : uint8_t { Uniform = 0, Blocks = 1 };

struct SpawnSpec {
    std::vector<std::pair<std::string, int>> units = {{"rifleman", 160}, {"machine_gunner", 40}};  // per side
    SpawnLayout spawn = SpawnLayout::Uniform;
    // Uniform: all 2N units on one jittered grid over the passable part of the map, sides interleaved in
    // same-type pairs (checkerboard), so every unit starts with enemies and allies nearby.
    float spawn_extent = 1.0f;     // share of the map side (centred square) the units are spread over
    float spawn_margin = 6.0f;     // m kept clear along the map edge
    float spawn_jitter = 0.3f;     // random offset per unit, as a share of the grid spacing
    bool one_side = false;         // Uniform: spawn only side 0 (the same places), e.g. navigation with no enemies
    // Blocks (M2 runs): one block per side, front row start_distance from the map centre on its HQ's side.
    float start_distance = 90.0f;
    float spacing = 4.0f;
    int block_columns = 25;
};

struct SpawnRecord {
    std::string key;
    int team = 0;
    Vec2 pos{};
    float heading = 0.0f;
};

// Spawns the units of `spec` into a fresh game (after World::new_game). Appends every spawn to `rec` if non-null.
// Returns the uniform grid spacing in metres (0 for Blocks).
float spawn_units(World& w, const SpawnSpec& spec, uint32_t seed, std::vector<SpawnRecord>* rec);

// Unit slots both sides need (all units + the HQs), rounded up to a multiple of 64.
int slots_needed(const SpawnSpec& spec);

}  // namespace sf
