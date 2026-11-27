#include "sf/map_spec.h"

#include <cmath>
#include <string>

#include "sf/map.h"
#include "sf/pathfinding.h"

namespace sf {

MapSpec river_crossing_spec() {
    MapSpec s;
    s.name = "river_crossing";
    // Same layout as the original hard-coded map (docs/02_tutorials/01_SCENARIOS.md coordinates): a sine-shaped river,
    // a road ring with a central spine, three bridges, a village with a church at the centre bridge and
    // hamlets at the flank capture points.
    MapSpec::River river;
    river.width = 12.0f;
    for (int cx = -4; cx <= 164; cx += 4) {
        const float cy = 80.0f + 6.0f * std::sin((static_cast<float>(cx) - 80.0f) * 0.08f);
        river.points.push_back({static_cast<float>(cx) * 2.0f, cy * 2.0f});
    }
    s.rivers.push_back(river);
    for (auto pts : {std::vector<Vec2>{{161, -2}, {161, 322}}, std::vector<Vec2>{{33, 257}, {289, 257}},
                     std::vector<Vec2>{{33, 65}, {289, 65}}, std::vector<Vec2>{{57, 65}, {57, 257}},
                     std::vector<Vec2>{{265, 65}, {265, 257}}}) {
        MapSpec::Road road;
        road.points = pts;
        s.roads.push_back(road);
    }
    s.hq = {Vec2{176, 292}, Vec2{144, 28}};
    s.capture_points = {{56, 208}, {160, 160}, {264, 112}};
    MapSpec::Village centre;
    centre.center = {160, 160};
    centre.radius = 48.0f;
    centre.houses = 26;
    centre.church = true;
    s.villages.push_back(centre);
    for (Vec2 c : {Vec2{56, 208}, Vec2{264, 112}}) {
        MapSpec::Village h;
        h.center = c;
        h.radius = 32.0f;
        h.houses = 6;
        h.style = "hamlet";
        s.villages.push_back(h);
    }
    return s;
}

MapSpec random_map_spec(uint32_t seed, const RandomMapParams& p, int cells_w, int cells_h, float cell_size) {
    Rng r(hash_u32(seed ^ 0x4D415047u), 0x5241u);
    MapSpec s;
    s.name = "random";
    s.cells_w = cells_w;
    s.cells_h = cells_h;
    s.cell_size = cell_size;
    s.symmetric = true;
    const float W = static_cast<float>(cells_w) * cell_size, H = static_cast<float>(cells_h) * cell_size;
    const Vec2 C{W * 0.5f, H * 0.5f};
    auto pick = [&](float v, float lo, float hi) { return v >= 0.0f ? v : r.range(lo, hi); };
    auto mirror = [&](Vec2 q) { return Vec2{W - q.x, H - q.y}; };
    auto bend = [&](Vec2 a, Vec2 b, float amount) {  // a point between a and b, pushed sideways
        const Vec2 d = b - a;
        const Vec2 n = Vec2{-d.y, d.x}.normalized();
        return (a + b) * 0.5f + n * r.range(-amount, amount);
    };

    s.field_cover = pick(p.field_cover, 0.08f, 0.30f);
    s.forest_cover = pick(p.forest_cover, 0.06f, 0.22f);
    s.hills_m = pick(p.hills_m, 2.0f, 8.0f);
    const char* mixes[] = {"mixed", "conifer", "broadleaf"};
    s.forest_style = mixes[r.range_int(0, 3)];

    // Sites: team 0 in the south, its flank capture point in the south half; all mirrored for team 1.
    const Vec2 hq{C.x + r.range(-0.22f, 0.22f) * W, H - r.range(26.0f, 36.0f)};
    s.hq = {hq, mirror(hq)};
    const float side = r.next_float() < 0.5f ? -1.0f : 1.0f;
    const Vec2 flank{C.x + side * r.range(0.27f, 0.35f) * W, C.y + r.range(0.12f, 0.24f) * H};
    s.capture_points = {flank, C};

    // River through the centre: a meandering west half, mirrored into the east half (one symmetric line).
    std::vector<Vec2> river_line;
    const bool has_river = p.rivers >= 0 ? p.rivers > 0 : r.next_float() < 0.8f;
    if (has_river) {
        MapSpec::River rv;
        rv.width = r.range(9.0f, 15.0f);
        const int n = r.range_int(3, 6);
        const float z0 = C.y + r.range(-0.16f, 0.16f) * H;
        for (int i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(n);
            rv.points.push_back({lerp(-8.0f, C.x, t), lerp(z0, C.y, t) + (i > 0 ? r.range(-0.07f, 0.07f) * H : 0.0f)});
        }
        rv.points.push_back(C);
        for (int i = n - 1; i >= 0; --i) rv.points.push_back(mirror(rv.points[static_cast<size_t>(i)]));
        river_line = rv.points;
        s.rivers.push_back(rv);
    }

    // Roads (team 0's half; mirrored): HQ -> centre, HQ -> flank -> across the map -> enemy HQ, and sometimes a
    // lateral road. Bridges appear wherever these cross the river.
    const Vec2 start = hq + Vec2{0.0f, -9.0f};
    MapSpec::Road spine;
    spine.points = {start, bend(start, C, 22.0f), C};
    s.roads.push_back(spine);
    const Vec2 far_flank{flank.x + r.range(-20.0f, 20.0f), C.y - (flank.y - C.y) * r.range(0.6f, 1.0f)};
    MapSpec::Road flank_road;
    flank_road.points = {start, bend(start, flank, 18.0f), flank, far_flank, mirror(start)};
    s.roads.push_back(flank_road);
    if (r.next_float() < 0.6f) {
        MapSpec::Road lateral;
        const float z = C.y + r.range(0.30f, 0.40f) * H;
        lateral.points = {{-4.0f, z + r.range(-12.0f, 12.0f)}, {W * 0.35f, z + r.range(-14.0f, 14.0f)},
                          {W * 0.65f, z + r.range(-14.0f, 14.0f)}, {W + 4.0f, z + r.range(-12.0f, 12.0f)}};
        s.roads.push_back(lateral);
    }

    // Settlements: a village at the centre (once), a hamlet at each flank point, farms along the roads.
    MapSpec::Village village;
    village.center = C;
    village.radius = r.range(38.0f, 52.0f);
    village.houses = r.range_int(16, 29);
    village.church = r.next_float() < 0.65f;
    s.villages.push_back(village);
    MapSpec::Village hamlet;
    hamlet.center = flank;
    hamlet.radius = r.range(26.0f, 34.0f);
    hamlet.houses = r.range_int(5, 10);
    hamlet.style = "hamlet";
    s.villages.push_back(hamlet);
    const int farms = p.villages >= 0 ? p.villages : r.range_int(0, 3);
    for (int i = 0; i < farms; ++i) {
        const auto& road = s.roads[static_cast<size_t>(r.range_int(0, static_cast<int>(s.roads.size())))];
        const size_t k = static_cast<size_t>(r.range_int(0, static_cast<int>(road.points.size()) - 1));
        const Vec2 a = road.points[k], b = road.points[k + 1];
        const Vec2 q = a + (b - a) * r.range(0.2f, 0.8f);
        const Vec2 n = Vec2{-(b - a).y, (b - a).x}.normalized();
        MapSpec::Village farm;
        farm.center = q + n * (r.next_float() < 0.5f ? -1.0f : 1.0f) * r.range(20.0f, 30.0f);
        if (farm.center.y < C.y + 20.0f) farm.center = mirror(farm.center);  // keep it in our half
        farm.radius = 18.0f;
        farm.houses = r.range_int(2, 5);
        farm.style = "farm";
        farm.farm = true;
        s.villages.push_back(farm);
    }

    // Forest blocks and ponds in our half, kept clear of the sites (and ponds clear of roads and the river).
    auto clear_of_sites = [&](Vec2 q, float pad) {
        return dist(q, hq) > pad + 30.0f && dist(q, flank) > pad + 20.0f && dist(q, C) > pad + 30.0f;
    };
    const int blocks = r.range_int(2, 6);
    for (int i = 0; i < blocks; ++i) {
        MapSpec::Area a;
        a.kind = MapSpec::Area::Forest;
        a.radius = r.range(14.0f, 34.0f);
        a.center = {r.range(0.05f, 0.95f) * W, r.range(C.y + 10.0f, H - 10.0f)};
        a.style = mixes[r.range_int(0, 3)];
        if (clear_of_sites(a.center, a.radius)) s.areas.push_back(a);
    }
    const int lakes = p.lakes >= 0 ? p.lakes : (r.next_float() < 0.35f ? 1 : 0);
    for (int i = 0, tries = 0; i < lakes && tries < 40; ++tries) {
        MapSpec::Area a;
        a.kind = MapSpec::Area::Lake;
        a.radius = r.range(8.0f, 14.0f);
        a.center = {r.range(0.1f, 0.9f) * W, r.range(C.y + 25.0f, H - 25.0f)};
        bool ok = clear_of_sites(a.center, a.radius + 10.0f);
        for (const auto& road : s.roads)
            for (size_t k = 0; ok && k + 1 < road.points.size(); ++k) {
                const Vec2 ra = road.points[k], rb = road.points[k + 1];
                for (Vec2 m : {a.center, mirror(a.center)}) {
                    const Vec2 ab = rb - ra, am = m - ra;
                    const float t = clamp((am.x * ab.x + am.y * ab.y) / std::max(ab.length_sq(), 1e-6f), 0.0f, 1.0f);
                    if (dist(m, ra + ab * t) < a.radius + 14.0f) ok = false;
                }
            }
        for (Vec2 q : river_line)
            if (dist(q, a.center) < a.radius + 24.0f) ok = false;
        if (!ok) continue;
        s.areas.push_back(a);
        ++i;
    }
    // Drawn last, so maps generated before low cover existed keep every other feature.
    s.hedgerows = pick(p.hedgerows, 0.3f, 0.7f);
    s.stone_walls = pick(p.stone_walls, 0.05f, 0.2f);
    return s;
}

std::vector<std::string> validate_map(const GameMap& m) {
    std::vector<std::string> problems = m.build_warnings();
    auto where = [](Vec2 p) { return "(" + std::to_string(static_cast<int>(p.x)) + ", " + std::to_string(static_cast<int>(p.y)) + ")"; };
    const Vec2 centre{m.world_w() * 0.5f, m.world_h() * 0.5f};
    Vec2 fronts[2];
    for (int t = 0; t < 2; ++t) {
        const Vec2 hq = m.hq_site(t);
        if (hq.x < 8.0f || hq.y < 8.0f || hq.x > m.world_w() - 8.0f || hq.y > m.world_h() - 8.0f)
            problems.push_back("HQ " + std::to_string(t) + " at " + where(hq) + " is too close to the map edge");
        for (int y = -3; y < 3; ++y)
            for (int x = -3; x < 3; ++x)
                if (m.terrain(m.cell_x(hq.x) + x, m.cell_y(hq.y) + y) == Terrain::Water) {
                    problems.push_back("HQ " + std::to_string(t) + " at " + where(hq) + " touches water");
                    x = y = 3;
                }
        fronts[t] = m.nearest_passable(hq + (centre - hq).normalized() * 22.0f, MoveClass::Vehicle);
    }
    Pathfinder pf;
    pf.bind(&m);
    std::vector<Vec2> path;
    for (MoveClass mc : {MoveClass::Foot, MoveClass::Vehicle})
        if (!pf.find_path(fronts[0], fronts[1], mc, path))
            problems.push_back(std::string("no ") + (mc == MoveClass::Foot ? "infantry" : "vehicle") + " route between the HQs");
    if (m.capture_sites().empty()) problems.push_back("no capture points");
    for (Vec2 c : m.capture_sites()) {
        const Vec2 q = m.nearest_passable(c, MoveClass::Foot, 8);
        if (!m.passable_at(q, MoveClass::Foot)) {
            problems.push_back("capture point " + where(c) + " has no passable ground nearby");
            continue;
        }
        if (!pf.find_path(fronts[0], q, MoveClass::Foot, path))
            problems.push_back("capture point " + where(c) + " cannot be reached on foot");
    }
    return problems;
}

}  // namespace sf
