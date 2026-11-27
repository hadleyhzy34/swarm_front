#pragma once
// Static battlefield: terrain grid, heightfield, props and scenario sites.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "sf/map_spec.h"
#include "sf/math.h"

namespace sf {

enum class Terrain : uint8_t { Grass, Field, Road, Forest, Water, Building, Bridge, Count };
enum class MoveClass : uint8_t { Foot, Vehicle, Count };

struct TerrainProps {
    const char* name;
    float speed[static_cast<int>(MoveClass::Count)];  // 0 = impassable
    bool blocks_los;                                 // forest is "soft" (see 2 cells deep), buildings are hard
    float cover;                                     // reduces incoming hit chance for infantry
};

const TerrainProps& terrain_props(Terrain t);

struct Prop {
    // Wall and Hedge are low cover: x, y = centre, sx = length (along rot), sy = thickness, sz = height.
    enum Kind : uint8_t { Tree = 0, Building = 1, BridgeDeck = 2, Wall = 3, Hedge = 4 };
    enum Role : uint8_t { Main = 0, Annex = 1, Tower = 2 };  // buildings: parts of one group share a look
    uint8_t kind;
    float x, y;        // ground-plane centre (metres)
    float sx, sy, sz;  // footprint x, footprint y, height
    float rot;
    uint16_t style = 0;   // index into GameMap::styles(): building style or tree mix (cosmetic)
    uint32_t seed = 0;    // per-prop appearance seed, unique within the map (cosmetic)
    int32_t group = -1;   // buildings: index of the group's main building
    uint8_t role = Main;
};

// A painted road as the client draws it: centreline in world metres and half width, matching the
// Road/Bridge cells paint_road() marked (cosmetic: the sim itself only reads the cells).
struct RoadSegment {
    Vec2 a, b;
    float half_width;
    uint8_t bridge = 0;  // bridge style on this road: 0 auto, 1 timber, 2 stone
};

class GameMap {
public:
    // Builds the map described by `spec` (docs/02_tutorials/02_MAPS.md). Deterministic for a given (spec, seed).
    void build(const MapSpec& spec, uint32_t seed);
    // The default "river crossing" skirmish map.
    void generate(uint32_t seed) { build(river_crossing_spec(), seed); }

    int width() const { return w_; }
    int height() const { return h_; }
    float cell_size() const { return cs_; }
    float world_w() const { return static_cast<float>(w_) * cs_; }
    float world_h() const { return static_cast<float>(h_) * cs_; }

    bool in_bounds(int cx, int cy) const { return cx >= 0 && cy >= 0 && cx < w_ && cy < h_; }
    int idx(int cx, int cy) const { return cy * w_ + cx; }
    int cell_x(float x) const { return static_cast<int>(std::floor(x / cs_)); }
    int cell_y(float y) const { return static_cast<int>(std::floor(y / cs_)); }
    Vec2 cell_center(int cx, int cy) const { return {(static_cast<float>(cx) + 0.5f) * cs_, (static_cast<float>(cy) + 0.5f) * cs_}; }

    Terrain terrain(int cx, int cy) const { return in_bounds(cx, cy) ? terrain_[idx(cx, cy)] : Terrain::Water; }
    Terrain terrain_at(Vec2 p) const { return terrain(cell_x(p.x), cell_y(p.y)); }
    void set_terrain(int cx, int cy, Terrain t) { if (in_bounds(cx, cy)) terrain_[idx(cx, cy)] = t; }
    const std::vector<Terrain>& terrain_grid() const { return terrain_; }

    float speed_mult(int cx, int cy, MoveClass mc) const { return terrain_props(terrain(cx, cy)).speed[static_cast<int>(mc)]; }
    bool passable(int cx, int cy, MoveClass mc) const { return speed_mult(cx, cy, mc) > 0.0f; }
    bool passable_at(Vec2 p, MoveClass mc) const { return passable(cell_x(p.x), cell_y(p.y), mc); }
    bool line_passable(Vec2 a, Vec2 b, MoveClass mc) const;
    // Nearest passable cell centre to p (spiral search). Returns p if already passable.
    Vec2 nearest_passable(Vec2 p, MoveClass mc, int max_radius = 12) const;

    // Heightfield has (w+1)*(h+1) vertices on cell corners.
    float vertex_height(int vx, int vy) const;
    float ground_height(Vec2 p) const;   // bilinear terrain height (river bed included)
    float surface_height(Vec2 p) const;  // what units stand on (bridge decks, water surface)
    static constexpr float kWaterLevel = 0.0f;
    static constexpr float kBridgeLevel = 0.7f;

    const std::vector<Prop>& props() const { return props_; }
    // Scenarios and tests: an extra prop on the built map (cells are unchanged; World::add_cover re-indexes it).
    void add_prop(const Prop& p) { props_.push_back(p); }
    const std::vector<RoadSegment>& roads() const { return roads_; }
    const std::vector<std::string>& styles() const { return styles_; }  // names used by Prop::style
    const std::string& name() const { return name_; }
    const std::vector<std::string>& build_warnings() const { return warnings_; }  // features that did not fit
    // Signed distance (metres) to the nearest river or lake shore; negative in water.
    float water_distance(Vec2 p) const;
    const std::vector<Vec2>& capture_sites() const { return capture_sites_; }
    Vec2 hq_site(int team) const { return hq_sites_[team]; }

private:
    void paint_road(Vec2 a, Vec2 b, float half_width, uint8_t bridge);
    uint16_t style_id(const std::string& name);
    bool try_building(Vec2 center, int fw, int fh, float height, uint16_t style, Rng& rng, int group = -1,
                      uint8_t role = Prop::Main, bool strict = true);
    void place_village(const MapSpec::Village& v, Rng& rng);
    void place_low_cover(float hedgerows, float stone_walls, uint32_t seed);
    bool near_site(Vec2 p, float hq_r, float cap_r) const;

    int w_ = 0, h_ = 0;
    float cs_ = 2.0f;
    std::vector<Terrain> terrain_;
    std::vector<float> heights_;
    std::vector<Prop> props_;
    std::vector<RoadSegment> roads_;
    std::vector<std::string> styles_;
    std::vector<std::string> warnings_;
    std::string name_;
    std::vector<std::vector<Vec2>> rivers_;  // smoothed centrelines, metres
    std::vector<float> river_half_;
    std::vector<MapSpec::Area> lakes_;
    uint32_t next_seed_ = 1;
    std::vector<Vec2> capture_sites_;
    std::array<Vec2, 2> hq_sites_{};
};

}  // namespace sf
