#include "sf/spawn.h"

#include <algorithm>
#include <cmath>

namespace sf {

// Positions are recorded, so a replay doesn't depend on the layout code.
namespace {
void spawn_unit(World& w, std::vector<SpawnRecord>* rec, const std::string& key, int team, Vec2 p, float heading) {
    const int type = unit_registry().find(key);
    if (type < 0) return;
    const auto ut = static_cast<UnitType>(type);
    const GameMap& m = w.map();
    p.x = clamp(p.x, 2.0f, m.world_w() - 2.0f);
    p.y = clamp(p.y, 2.0f, m.world_h() - 2.0f);
    p = m.nearest_passable(p, unit_def(ut).move_class, 16);
    w.spawn(ut, team, p, heading);
    if (rec) rec->push_back({key, team, p, heading});
}

// One block per side, front row start_distance from the centre, facing it.
void spawn_blocks(World& w, const SpawnSpec& spec, uint32_t seed, std::vector<SpawnRecord>* rec) {
    const GameMap& m = w.map();
    const Vec2 centre{m.world_w() * 0.5f, m.world_h() * 0.5f};
    const int cols = std::max(1, spec.block_columns);
    Rng jitter(seed ^ 0x9e3779b9u);
    for (int t = 0; t < kTeams; ++t) {
        const Vec2 dir = (m.hq_site(t) - centre).normalized();  // from the centre towards this side's HQ
        const Vec2 lat = dir.perp();
        const float heading = angle_of(dir * -1.0f);
        int i = 0;
        for (const auto& [key, count] : spec.units) {
            if (unit_registry().find(key) < 0) continue;
            for (int k = 0; k < count; ++k, ++i) {
                const int row = i / cols, col = i % cols;
                const float off = (static_cast<float>(col) - 0.5f * static_cast<float>(cols - 1)) * spec.spacing;
                const Vec2 p = centre + dir * (spec.start_distance + static_cast<float>(row) * spec.spacing) + lat * off +
                               Vec2{jitter.range(-0.8f, 0.8f), jitter.range(-0.8f, 0.8f)};
                spawn_unit(w, rec, key, t, p, heading);
            }
        }
    }
}

// All 2N units on one jittered square grid over the passable part of the spawn square, sides interleaved.
//  1. The grid spacing d is the largest that gives at least 2N passable grid points (shrinking from the spacing an
//     all-passable square would need).
//  2. Points are ordered row by row in a serpentine, and exactly 2N of them are kept at an even stride.
//  3. Consecutive kept points form pairs. A pair is one unit of each side and the same unit type (types shuffled
//     per episode), and the side of its first point follows a checkerboard on the grid, so sides alternate in both
//     directions and every unit's nearest neighbour is usually an enemy of its own type.
//  4. Each unit gets a random offset of up to spawn_jitter * d and a random heading.
float spawn_uniform(World& w, const SpawnSpec& spec, uint32_t seed, std::vector<SpawnRecord>* rec) {
    const GameMap& m = w.map();
    std::vector<std::string> types;  // one side's roster
    for (const auto& [key, count] : spec.units)
        if (unit_registry().find(key) >= 0)
            for (int k = 0; k < count; ++k) types.push_back(key);
    const int n = static_cast<int>(types.size());
    if (n == 0) return 0.0f;
    Rng rng(seed ^ 0x5eedf00du);
    for (int i = n - 1; i > 0; --i) std::swap(types[static_cast<size_t>(i)], types[static_cast<size_t>(rng.range_int(0, i + 1))]);

    const float ext = clamp(spec.spawn_extent, 0.05f, 1.0f);
    const float x0 = m.world_w() * 0.5f * (1.0f - ext) + spec.spawn_margin, x1 = m.world_w() - x0;
    const float y0 = m.world_h() * 0.5f * (1.0f - ext) + spec.spawn_margin, y1 = m.world_h() - y0;
    const float rw = std::max(1.0f, x1 - x0), rh = std::max(1.0f, y1 - y0);
    struct GridPoint { Vec2 p; int i, j; };
    std::vector<GridPoint> pts;
    auto collect = [&](float d) {
        pts.clear();
        const int nx = std::max(1, static_cast<int>(rw / d)), ny = std::max(1, static_cast<int>(rh / d));
        const float ox = x0 + 0.5f * (rw - static_cast<float>(nx - 1) * d), oy = y0 + 0.5f * (rh - static_cast<float>(ny - 1) * d);
        for (int j = 0; j < ny; ++j)
            for (int k = 0; k < nx; ++k) {
                const int i = (j & 1) ? nx - 1 - k : k;  // serpentine
                const Vec2 p{ox + static_cast<float>(i) * d, oy + static_cast<float>(j) * d};
                if (m.passable_at(p, MoveClass::Foot)) pts.push_back({p, i, j});
            }
    };
    float d = std::sqrt(rw * rh / static_cast<float>(2 * n));
    for (int it = 0; it < 400; ++it) {
        collect(d);
        if (static_cast<int>(pts.size()) >= 2 * n || d < 0.5f) break;
        d *= 0.98f;
    }
    const size_t M = pts.size(), want = static_cast<size_t>(2 * n);
    std::vector<GridPoint> kept;
    kept.reserve(want);
    for (size_t k = 0; k < M && kept.size() < want; ++k)
        if ((k + 1) * want / M > k * want / M) kept.push_back(pts[k]);
    const float jit = clamp(spec.spawn_jitter, 0.0f, 0.5f) * d;
    for (size_t p = 0; p + 1 < kept.size(); p += 2) {
        const std::string& key = types[p / 2];
        const int first = (kept[p].i + kept[p].j) & 1;
        for (int k = 0; k < 2; ++k) {
            const Vec2 q = kept[p + static_cast<size_t>(k)].p + Vec2{rng.range(-jit, jit), rng.range(-jit, jit)};
            const int team = k == 0 ? first : 1 - first;
            const float heading = rng.range(-kPi, kPi);
            if (!spec.one_side || team == 0) spawn_unit(w, rec, key, team, q, heading);
        }
    }
    return d;
}
}  // namespace

float spawn_units(World& w, const SpawnSpec& spec, uint32_t seed, std::vector<SpawnRecord>* rec) {
    if (spec.spawn == SpawnLayout::Blocks) {
        spawn_blocks(w, spec, seed, rec);
        return 0.0f;
    }
    return spawn_uniform(w, spec, seed, rec);
}

int slots_needed(const SpawnSpec& spec) {
    int units = 0;
    for (const auto& u : spec.units) units += u.second;
    return ((units * kTeams + kTeams + 63) / 64) * 64;
}

}  // namespace sf
