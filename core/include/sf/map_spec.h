#pragma once
// What a battlefield contains, before it is rasterised into 2 m cells (docs/02_tutorials/02_MAPS.md).
//
// A MapSpec lists features in world metres: rivers and lakes, roads (bridges appear wherever a road
// crosses water), forest / field / clear areas, villages (houses generated around a centre and along its
// roads), individual buildings, the two HQ sites and the capture points. GameMap::build() turns it into
// terrain cells, heights and props deterministically for a given seed.
//
// random_map_spec() writes a whole spec from a seed; a spec with `random = true` does that at build time and
// then adds its own explicit features on top.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "sf/math.h"

namespace sf {

class GameMap;

// Knobs for random_map_spec(). Negative = let the seed decide.
struct RandomMapParams {
    int rivers = -1;          // 0 or 1
    int villages = -1;        // extra farms/hamlets per side (the centre village and flank hamlets always exist)
    int lakes = -1;           // per side
    float forest_cover = -1;  // 0..1
    float field_cover = -1;   // 0..1
    float hills_m = -1;       // relief amplitude
    float hedgerows = -1;     // 0..1
    float stone_walls = -1;   // 0..1
};

struct MapSpec {
    std::string name = "river_crossing";
    int cells_w = 160;
    int cells_h = 160;
    float cell_size = 2.0f;
    // Every feature is also placed rotated 180 degrees about the map centre (fair two-sided maps). Features that
    // are their own mirror image (a river through the centre, a centre village) are placed once.
    bool symmetric = false;

    // Base terrain from noise, before areas/rivers/roads: share of land that is field / forest, and hill height.
    float field_cover = 0.16f;
    float forest_cover = 0.16f;
    float hills_m = 5.0f;
    std::string forest_style = "mixed";  // tree mix for noise forests: mixed, conifer, broadleaf, birch
    // Low cover (ADR 0011): props that hide a crouching or prone soldier and stop or soak up bullets. They don't
    // change the cells, so movement and the 2D line of sight ignore them for now.
    float hedgerows = 0.5f;    // share of field-edge runs lined with a hedge (1.3-1.8 m high, soaks up rounds)
    float stone_walls = 0.12f; // chance per 14 m patch of open ground of a low stone wall (0.9-1.15 m, stops rounds)

    struct River {
        std::vector<Vec2> points;  // centreline, metres; smoothed (Catmull-Rom) when built
        float width = 12.0f;
    };
    struct Road {
        std::vector<Vec2> points;  // centreline, metres (straight segments)
        float width = 6.0f;
        uint8_t bridge = 0;        // bridges on this road: 0 auto (stone in villages), 1 timber, 2 stone
    };
    struct Area {
        enum Kind : uint8_t { Forest, Field, Clear, Lake };
        Kind kind = Forest;
        Vec2 center;               // circle (radius > 0) ...
        float radius = 20.0f;
        std::vector<Vec2> polygon; // ... or polygon (3+ points) instead
        std::string style;         // forests: tree mix
        float edge_noise = 0.35f;  // 0 = exact shape, ~0.4 = natural ragged edge
    };
    struct Village {
        Vec2 center;
        float radius = 30.0f;
        int houses = 12;
        std::string style = "village";  // building style of the houses (game/data/building_styles/)
        bool church = false;            // a church (nave + tower, style "church") near the centre
        bool farm = false;              // farmhouse + barns (styles "farm" / "barn") instead of a street of houses
    };
    struct Building {
        Vec2 center;
        Vec2 size{8.0f, 6.0f};     // footprint x, z in metres (rounded to whole cells)
        float height = 6.0f;       // wall height
        std::string style = "village";
    };

    std::vector<River> rivers;
    std::vector<Road> roads;
    std::vector<Area> areas;
    std::vector<Village> villages;
    std::vector<Building> buildings;
    std::array<Vec2, 2> hq{};          // team 0, team 1 (team 1 is ignored when symmetric)
    std::vector<Vec2> capture_points;  // when symmetric, mirrored copies follow (centre points once)

    bool random = false;               // generate a random spec from the seed first, then add the lists above
    RandomMapParams random_params;
};

// The default skirmish map: a meandering river with three bridges, a village at the centre bridge, hamlets
// at the flank capture points.
MapSpec river_crossing_spec();

// A fair (180-degree symmetric) random map: river (usually) through the centre, roads from each HQ to the
// centre and to both flanks, a centre village, flank hamlets, farms, forests, lakes.
MapSpec random_map_spec(uint32_t seed, const RandomMapParams& params = {}, int cells_w = 160, int cells_h = 160,
                        float cell_size = 2.0f);

// Problems that make a map unplayable; empty = fine. Checks sites, HQ footprints, and that both HQs and all
// capture points are connected for infantry and vehicles.
std::vector<std::string> validate_map(const GameMap& map);

}  // namespace sf
