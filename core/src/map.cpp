#include "sf/map.h"

#include <algorithm>
#include <string>

namespace sf {

namespace {
// Index by Terrain. speed = {foot, vehicle}; 0 = impassable.
const TerrainProps kTerrainProps[] = {
    {"grass",    {1.00f, 1.00f}, false, 0.00f},
    {"field",    {0.90f, 0.90f}, false, 0.15f},
    {"road",     {1.15f, 1.35f}, false, 0.00f},
    {"forest",   {0.70f, 0.40f}, true,  0.50f},
    {"water",    {0.00f, 0.00f}, false, 0.00f},
    {"building", {0.00f, 0.00f}, true,  0.70f},
    {"bridge",   {1.10f, 1.30f}, false, 0.00f},
};
static_assert(sizeof(kTerrainProps) / sizeof(kTerrainProps[0]) == static_cast<size_t>(Terrain::Count));
}  // namespace

const TerrainProps& terrain_props(Terrain t) { return kTerrainProps[static_cast<int>(t)]; }

namespace {
float dist_to_segment(Vec2 p, Vec2 a, Vec2 b) {
    const Vec2 ab = b - a, ap = p - a;
    const float t = clamp((ap.x * ab.x + ap.y * ab.y) / std::max(ab.length_sq(), 1e-6f), 0.0f, 1.0f);
    return dist(p, a + ab * t);
}

float dist_to_polyline(Vec2 p, const std::vector<Vec2>& pts) {
    if (pts.size() == 1) return dist(p, pts[0]);
    float best = 1e30f;
    for (size_t i = 0; i + 1 < pts.size(); ++i) best = std::min(best, dist_to_segment(p, pts[i], pts[i + 1]));
    return best;
}

// Centripetal-free uniform Catmull-Rom through the points, sampled about every `step` metres.
std::vector<Vec2> smooth_polyline(const std::vector<Vec2>& pts, float step) {
    if (pts.size() < 3) return pts;
    std::vector<Vec2> out;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const Vec2 p0 = pts[i == 0 ? 0 : i - 1], p1 = pts[i], p2 = pts[i + 1], p3 = pts[std::min(i + 2, pts.size() - 1)];
        const int n = std::max(1, static_cast<int>(dist(p1, p2) / step));
        for (int k = 0; k < n; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(n), t2 = t * t, t3 = t2 * t;
            out.push_back((p1 * 2.0f + (p2 - p0) * t + (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
                           (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f);
        }
    }
    out.push_back(pts.back());
    return out;
}

// Signed distance to an area's shape (negative inside), with an optional ragged edge.
float area_distance(Vec2 p, const MapSpec::Area& a, uint32_t seed) {
    float d;
    float scale;
    if (a.polygon.size() >= 3) {
        bool inside = false;
        float edge = 1e30f;
        for (size_t i = 0, j = a.polygon.size() - 1; i < a.polygon.size(); j = i++) {
            const Vec2 pi = a.polygon[i], pj = a.polygon[j];
            if (((pi.y > p.y) != (pj.y > p.y)) && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y) + pi.x)) inside = !inside;
            edge = std::min(edge, dist_to_segment(p, pi, pj));
        }
        d = inside ? -edge : edge;
        scale = 15.0f;
    } else {
        d = dist(p, a.center) - a.radius;
        scale = std::min(a.radius, 25.0f);
    }
    if (a.edge_noise > 0.0f) d += (fbm(p.x * 0.06f, p.y * 0.06f, seed, 3) - 0.5f) * 2.0f * a.edge_noise * scale;
    return d;
}

// Value above which a fraction `cover` of the samples lie (cover 0 -> nothing, 1 -> everything).
float cover_threshold(std::vector<float> v, float cover) {
    if (cover <= 0.0f || v.empty()) return 2.0f;
    if (cover >= 1.0f) return -1.0f;
    const size_t k = static_cast<size_t>((1.0f - cover) * static_cast<float>(v.size() - 1));
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
    return v[k];
}

bool same_line(const std::vector<Vec2>& a, const std::vector<Vec2>& b, float tol) {
    for (Vec2 p : b)
        if (dist_to_polyline(p, a) > tol) return false;
    return true;
}
}  // namespace

uint16_t GameMap::style_id(const std::string& name) {
    for (size_t i = 0; i < styles_.size(); ++i)
        if (styles_[i] == name) return static_cast<uint16_t>(i);
    styles_.push_back(name);
    return static_cast<uint16_t>(styles_.size() - 1);
}

float GameMap::water_distance(Vec2 p) const {
    float d = 1e30f;
    for (size_t i = 0; i < rivers_.size(); ++i) d = std::min(d, dist_to_polyline(p, rivers_[i]) - river_half_[i]);
    for (const MapSpec::Area& l : lakes_) d = std::min(d, area_distance(p, l, 0x1A4Eu));
    return d;
}

void GameMap::paint_road(Vec2 a, Vec2 b, float half_width, uint8_t bridge) {
    roads_.push_back({a, b, half_width, bridge});
    const int x0 = std::max(0, cell_x(std::min(a.x, b.x) - half_width) - 1), x1 = std::min(w_ - 1, cell_x(std::max(a.x, b.x) + half_width) + 1);
    const int y0 = std::max(0, cell_y(std::min(a.y, b.y) - half_width) - 1), y1 = std::min(h_ - 1, cell_y(std::max(a.y, b.y) + half_width) + 1);
    for (int cy = y0; cy <= y1; ++cy) {
        for (int cx = x0; cx <= x1; ++cx) {
            if (dist_to_segment(cell_center(cx, cy), a, b) > half_width + 1e-3f) continue;
            const Terrain t = terrain(cx, cy);
            set_terrain(cx, cy, (t == Terrain::Water || t == Terrain::Bridge) ? Terrain::Bridge : Terrain::Road);
        }
    }
}

bool GameMap::near_site(Vec2 p, float hq_r, float cap_r) const {
    for (Vec2 h : hq_sites_)
        if (dist(p, h) < hq_r) return true;
    for (Vec2 c : capture_sites_)
        if (dist(p, c) < cap_r) return true;
    return false;
}

// Places a fw x fh-cell building centred near `center` if the footprint (plus a one-cell margin) is free of
// water, roads, bridges and other buildings and well away from the river bank. `strict` also keeps it off
// HQ and capture sites. Annexes may touch their main building.
bool GameMap::try_building(Vec2 center, int fw, int fh, float height, uint16_t style, Rng& rng, int group,
                           uint8_t role, bool strict) {
    const int ox = static_cast<int>(std::lround(center.x / cs_ - static_cast<float>(fw) * 0.5f));
    const int oy = static_cast<int>(std::lround(center.y / cs_ - static_cast<float>(fh) * 0.5f));
    for (int y = oy - 1; y <= oy + fh; ++y) {
        for (int x = ox - 1; x <= ox + fw; ++x) {
            if (!in_bounds(x, y)) return false;
            const Terrain t = terrain(x, y);
            const bool inner = x >= ox && x < ox + fw && y >= oy && y < oy + fh;
            if (t == Terrain::Water || t == Terrain::Road || t == Terrain::Bridge) return false;
            if (t == Terrain::Building && (inner || role == Prop::Main)) return false;
            if (water_distance(cell_center(x, y)) < 5.0f) return false;
        }
    }
    const Vec2 c{(static_cast<float>(ox) + static_cast<float>(fw) * 0.5f) * cs_, (static_cast<float>(oy) + static_cast<float>(fh) * 0.5f) * cs_};
    if (strict && near_site(c, 28.0f, 14.0f)) return false;
    for (int y = oy; y < oy + fh; ++y)
        for (int x = ox; x < ox + fw; ++x) set_terrain(x, y, Terrain::Building);
    Prop pr{Prop::Building, c.x, c.y, static_cast<float>(fw) * cs_, static_cast<float>(fh) * cs_, height, 0.0f};
    pr.style = style;
    pr.seed = (next_seed_++ * 0x9E3779B1u) & 0xFFFFFFu;
    pr.group = group < 0 ? static_cast<int32_t>(props_.size()) : group;
    pr.role = role;
    props_.push_back(pr);
    (void)rng;
    return true;
}

void GameMap::place_village(const MapSpec::Village& v, Rng& rng) {
    const uint16_t style = style_id(v.style);
    auto add_annex = [&](size_t main) {
        const Prop m = props_[main];
        const int aw = rng.range_int(2, 4), ah = rng.range_int(2, 3);
        const int side = rng.range_int(0, 4);
        const Vec2 dir = side == 0 ? Vec2{1, 0} : side == 1 ? Vec2{-1, 0} : side == 2 ? Vec2{0, 1} : Vec2{0, -1};
        const bool along_x = dir.x != 0.0f;
        const int fw = along_x ? ah : aw, fh = along_x ? aw : ah;
        const Vec2 off{dir.x * (m.sx * 0.5f + static_cast<float>(fw) * cs_ * 0.5f), dir.y * (m.sy * 0.5f + static_cast<float>(fh) * cs_ * 0.5f)};
        try_building(Vec2{m.x, m.y} + off, fw, fh, std::max(3.0f, m.sz * rng.range(0.55f, 0.75f)), m.style, rng,
                     static_cast<int>(main), Prop::Annex);
    };

    if (v.farm) {
        // Farmhouse near the centre, barns around it.
        for (int attempt = 0; attempt < 60; ++attempt) {
            const Vec2 p = v.center + Vec2{rng.range(-0.3f, 0.3f), rng.range(-0.3f, 0.3f)} * v.radius;
            const bool wide = rng.next_float() < 0.5f;
            if (try_building(p, wide ? 5 : 4, wide ? 4 : 5, rng.range(5.0f, 6.5f), style, rng)) break;
        }
        const uint16_t barn = style_id("barn");
        int barns = 0;
        const int want = std::max(1, std::min(3, v.houses - 1));
        for (int attempt = 0; attempt < 200 && barns < want; ++attempt) {
            const float a = rng.range(0.0f, kTwoPi), r = v.radius * std::sqrt(rng.next_float());
            const bool wide = rng.next_float() < 0.5f;
            if (try_building(v.center + Vec2{std::cos(a), std::sin(a)} * r, wide ? 6 : 4, wide ? 4 : 6, rng.range(5.0f, 7.0f), barn, rng)) ++barns;
        }
        return;
    }

    int placed = 0;
    if (v.church) {
        const uint16_t church = style_id("church");
        for (int attempt = 0; attempt < 120; ++attempt) {
            const float a = rng.range(0.0f, kTwoPi), r = v.radius * 0.5f * std::sqrt(rng.next_float());
            const Vec2 p = v.center + Vec2{std::cos(a), std::sin(a)} * r;
            const bool along_x = rng.next_float() < 0.5f;
            const size_t nave = props_.size();
            if (!try_building(p, along_x ? 7 : 4, along_x ? 4 : 7, 8.5f, church, rng)) continue;
            const Prop n = props_[nave];
            const float s = rng.next_float() < 0.5f ? 1.0f : -1.0f;
            const Vec2 off = along_x ? Vec2{s * (n.sx * 0.5f + 3.0f), 0.0f} : Vec2{0.0f, s * (n.sy * 0.5f + 3.0f)};
            if (!try_building(Vec2{n.x, n.y} + off, 3, 3, 16.0f, church, rng, static_cast<int>(nave), Prop::Tower)) {
                try_building(Vec2{n.x, n.y} - off, 3, 3, 16.0f, church, rng, static_cast<int>(nave), Prop::Tower);
            }
            break;
        }
    }

    auto house = [&](Vec2 p, bool long_x) {
        const int a = rng.range_int(4, 6), b = rng.range_int(3, 5);
        const size_t idx = props_.size();
        if (!try_building(p, long_x ? a : b, long_x ? b : a, rng.range(4.5f, 7.5f), style, rng)) return false;
        ++placed;
        if (rng.next_float() < 0.3f) add_annex(idx);
        return true;
    };

    // Houses line the roads through the village, set back from the edge, long side to the street ...
    const size_t nroads = roads_.size();
    for (size_t i = 0; i < nroads && placed < v.houses; ++i) {
        const RoadSegment r = roads_[i];
        const float len = dist(r.a, r.b);
        if (len < 1.0f) continue;
        const Vec2 dir = (r.b - r.a) / len, nrm{-dir.y, dir.x};
        const bool long_x = std::fabs(dir.x) > std::fabs(dir.y);
        for (float t = rng.range(0.0f, 6.0f); t < len && placed < v.houses; t += rng.range(9.0f, 14.0f)) {
            const Vec2 q = r.a + dir * t;
            if (dist(q, v.center) > v.radius) continue;
            for (float side : {-1.0f, 1.0f}) {
                if (placed >= v.houses || rng.next_float() < 0.2f) continue;
                house(q + nrm * side * (r.half_width + rng.range(6.0f, 9.0f)), long_x);
            }
        }
    }
    // ... and the rest fill in behind.
    for (int attempt = 0; attempt < v.houses * 40 && placed < v.houses; ++attempt) {
        const float a = rng.range(0.0f, kTwoPi), r = v.radius * std::sqrt(rng.next_float());
        house(v.center + Vec2{std::cos(a), std::sin(a)} * r, rng.next_float() < 0.5f);
    }
    if (placed < v.houses / 2)
        warnings_.push_back("village '" + v.style + "' at (" + std::to_string(static_cast<int>(v.center.x)) + ", " +
                            std::to_string(static_cast<int>(v.center.y)) + "): only " + std::to_string(placed) + " of " +
                            std::to_string(v.houses) + " houses fit");
}

void GameMap::build(const MapSpec& in, uint32_t seed) {
    MapSpec spec = in;
    if (in.random) {
        spec = random_map_spec(seed, in.random_params, in.cells_w, in.cells_h, in.cell_size);
        spec.name = in.name;
        for (const auto& v : in.rivers) spec.rivers.push_back(v);
        for (const auto& v : in.roads) spec.roads.push_back(v);
        for (const auto& v : in.areas) spec.areas.push_back(v);
        for (const auto& v : in.villages) spec.villages.push_back(v);
        for (const auto& v : in.buildings) spec.buildings.push_back(v);
    }
    w_ = spec.cells_w;
    h_ = spec.cells_h;
    cs_ = spec.cell_size;
    name_ = spec.name;
    terrain_.assign(static_cast<size_t>(w_) * h_, Terrain::Grass);
    heights_.assign(static_cast<size_t>(w_ + 1) * (h_ + 1), 0.0f);
    props_.clear();
    roads_.clear();
    capture_sites_.clear();
    styles_.clear();
    warnings_.clear();
    rivers_.clear();
    river_half_.clear();
    lakes_.clear();
    next_seed_ = hash_u32(seed ^ 0x51ED5EEDu) | 1u;
    style_id(spec.forest_style.empty() ? "mixed" : spec.forest_style);  // style 0 = default tree mix

    const float W = world_w(), H = world_h();
    auto mirror = [&](Vec2 p) { return Vec2{W - p.x, H - p.y}; };
    auto mirror_line = [&](const std::vector<Vec2>& pts) {
        std::vector<Vec2> out(pts.rbegin(), pts.rend());
        for (Vec2& p : out) p = mirror(p);
        return out;
    };
    auto self_mirror = [&](Vec2 p) { return dist(p, mirror(p)) < 2.0f; };

    // --- Mirror features of symmetric maps ---
    std::vector<MapSpec::River> rivers = spec.rivers;
    std::vector<MapSpec::Road> roads = spec.roads;
    std::vector<MapSpec::Area> areas = spec.areas;
    std::vector<MapSpec::Village> villages = spec.villages;
    std::vector<MapSpec::Building> buildings = spec.buildings;
    std::vector<Vec2> caps = spec.capture_points;
    hq_sites_ = spec.hq;
    // A line that ends (or starts) at the centre continues as its own mirror image: one road, one bridge.
    auto join_at_centre = [&](std::vector<Vec2>& pts) {
        if (pts.size() < 2) return false;
        if (self_mirror(pts.front()) && !self_mirror(pts.back())) std::reverse(pts.begin(), pts.end());
        if (!self_mirror(pts.back())) return false;
        const std::vector<Vec2> m = mirror_line(pts);
        pts.insert(pts.end(), m.begin() + 1, m.end());
        return true;
    };
    if (spec.symmetric) {
        hq_sites_[1] = mirror(spec.hq[0]);
        rivers.clear();
        for (auto r : spec.rivers) {
            MapSpec::River m = r;
            m.points = mirror_line(r.points);
            const bool joined = join_at_centre(r.points);
            rivers.push_back(r);
            if (!joined && !same_line(r.points, m.points, 3.0f)) rivers.push_back(m);
        }
        roads.clear();
        for (auto r : spec.roads) {
            MapSpec::Road m = r;
            m.points = mirror_line(r.points);
            const bool joined = join_at_centre(r.points);
            roads.push_back(r);
            if (!joined && !same_line(r.points, m.points, 1.0f)) roads.push_back(m);
        }
        for (const auto& a : spec.areas) {
            MapSpec::Area m = a;
            m.center = mirror(a.center);
            for (Vec2& p : m.polygon) p = mirror(p);
            if (a.polygon.size() >= 3 || !self_mirror(a.center)) areas.push_back(m);
        }
        for (const auto& v : spec.villages) {
            if (self_mirror(v.center)) continue;
            MapSpec::Village m = v;
            m.center = mirror(v.center);
            villages.push_back(m);
        }
        for (const auto& b : spec.buildings) {
            if (self_mirror(b.center)) continue;
            MapSpec::Building m = b;
            m.center = mirror(b.center);
            buildings.push_back(m);
        }
        for (auto it = spec.capture_points.rbegin(); it != spec.capture_points.rend(); ++it)
            if (!self_mirror(*it)) caps.push_back(mirror(*it));
    }
    capture_sites_ = caps;

    // --- Water: smoothed river centrelines and lakes ---
    for (const auto& r : rivers) {
        if (r.points.empty()) continue;
        rivers_.push_back(smooth_polyline(r.points, 2.0f));
        river_half_.push_back(r.width * 0.5f);
    }
    for (const auto& a : areas)
        if (a.kind == MapSpec::Area::Lake) lakes_.push_back(a);

    // --- Heightfield (vertices on cell corners): rolling hills, carved river beds ---
    for (int vy = 0; vy <= h_; ++vy) {
        for (int vx = 0; vx <= w_; ++vx) {
            const float fx = static_cast<float>(vx), fy = static_cast<float>(vy);
            const float base = 1.2f + spec.hills_m * fbm(fx * 0.035f, fy * 0.035f, seed + 11);
            const float wd = water_distance(Vec2{fx * cs_, fy * cs_});
            heights_[static_cast<size_t>(vy) * (w_ + 1) + vx] = wd <= 0.0f ? -1.2f : lerp(0.15f, base, smoothstep(0.0f, 14.0f, wd));
        }
    }

    // --- Base terrain: noise fields and forests at the requested cover, then areas, sites, water ---
    std::vector<float> field_n(terrain_.size()), forest_n(terrain_.size());
    for (int cy = 0; cy < h_; ++cy) {
        for (int cx = 0; cx < w_; ++cx) {
            const float fx = static_cast<float>(cx) + 0.5f, fy = static_cast<float>(cy) + 0.5f;
            field_n[static_cast<size_t>(idx(cx, cy))] = fbm(fx * 0.06f, fy * 0.06f, seed + 7);
            forest_n[static_cast<size_t>(idx(cx, cy))] = fbm(fx * 0.07f, fy * 0.07f, seed + 3);
        }
    }
    const float field_t = cover_threshold(field_n, spec.field_cover);
    const float forest_t = cover_threshold(forest_n, spec.forest_cover);
    std::vector<uint16_t> tree_style(terrain_.size(), 0);
    std::vector<uint16_t> area_style(areas.size(), 0);
    for (size_t i = 0; i < areas.size(); ++i)
        area_style[i] = areas[i].style.empty() ? 0 : style_id(areas[i].style);
    for (int cy = 0; cy < h_; ++cy) {
        for (int cx = 0; cx < w_; ++cx) {
            const size_t i = static_cast<size_t>(idx(cx, cy));
            const Vec2 c = cell_center(cx, cy);
            Terrain t = Terrain::Grass;
            if (field_n[i] > field_t) t = Terrain::Field;
            if (forest_n[i] > forest_t) t = Terrain::Forest;
            for (size_t a = 0; a < areas.size(); ++a) {
                if (areas[a].kind == MapSpec::Area::Lake || area_distance(c, areas[a], seed + 17 + static_cast<uint32_t>(a)) > 0.0f) continue;
                t = areas[a].kind == MapSpec::Area::Forest ? Terrain::Forest : areas[a].kind == MapSpec::Area::Field ? Terrain::Field : Terrain::Grass;
                if (t == Terrain::Forest) tree_style[i] = area_style[a];
            }
            if (near_site(c, 32.0f, 16.0f)) t = Terrain::Grass;
            if (water_distance(c) < 0.0f) t = Terrain::Water;
            terrain_[i] = t;
        }
    }

    // --- Roads (bridges wherever they cross water) ---
    for (const auto& r : roads)
        for (size_t i = 0; i + 1 < r.points.size(); ++i) paint_road(r.points[i], r.points[i + 1], r.width * 0.5f, r.bridge);

    // --- Buildings: explicit ones first, then villages ---
    Rng rng(seed ^ 0xB01DFACEULL);
    for (const auto& b : buildings) {
        const int fw = std::max(1, static_cast<int>(std::lround(b.size.x / cs_)));
        const int fh = std::max(1, static_cast<int>(std::lround(b.size.y / cs_)));
        if (!try_building(b.center, fw, fh, b.height, style_id(b.style), rng, -1, Prop::Main, false))
            warnings_.push_back("building '" + b.style + "' at (" + std::to_string(static_cast<int>(b.center.x)) + ", " +
                                std::to_string(static_cast<int>(b.center.y)) + ") overlaps water, a road or another building: skipped");
    }
    for (const auto& v : villages) place_village(v, rng);

    // --- HQ footprints are solid (the HQ itself is a unit/structure) ---
    for (Vec2 hq : hq_sites_) {
        for (int y = -2; y < 2; ++y)
            for (int x = -2; x < 2; ++x) set_terrain(cell_x(hq.x) + x, cell_y(hq.y) + y, Terrain::Building);
    }

    // --- Decorative props: trees on forest cells, decks on bridges ---
    for (int cy = 0; cy < h_; ++cy) {
        for (int cx = 0; cx < w_; ++cx) {
            const Terrain t = terrain(cx, cy);
            const Vec2 c = cell_center(cx, cy);
            if (t == Terrain::Forest && hash_2d(cx, cy, seed + 99) < 0.55f) {
                const float s = 0.8f + 0.5f * hash_2d(cx, cy, seed + 5);
                const float jx = (hash_2d(cx, cy, seed + 21) - 0.5f) * cs_ * 0.7f;
                const float jy = (hash_2d(cx, cy, seed + 22) - 0.5f) * cs_ * 0.7f;
                Prop pr{Prop::Tree, c.x + jx, c.y + jy, 2.4f * s, 2.4f * s, 7.0f * s, hash_2d(cx, cy, seed + 23) * kTwoPi};
                pr.style = tree_style[static_cast<size_t>(idx(cx, cy))];
                pr.seed = (next_seed_++ * 0x9E3779B1u) & 0xFFFFFFu;
                props_.push_back(pr);
            } else if (t == Terrain::Bridge) {
                props_.push_back({Prop::BridgeDeck, c.x, c.y, cs_, cs_, 0.3f, 0.0f});
            }
        }
    }
    place_low_cover(spec.hedgerows, spec.stone_walls, seed);
}

// Hedgerows along the edges between field and grass cells, cut into 3-8 cell runs with a one-cell gap (a gate)
// between them; low stone walls scattered over open ground. Only hashes of the seed are used, so the features
// placed before are unchanged.
void GameMap::place_low_cover(float hedgerows, float stone_walls, uint32_t seed) {
    auto open = [&](int cx, int cy) {
        const Terrain t = terrain(cx, cy);
        return in_bounds(cx, cy) && (t == Terrain::Grass || t == Terrain::Field);
    };
    auto field = [&](int cx, int cy) { return terrain(cx, cy) == Terrain::Field; };
    if (hedgerows > 0.0f) {
        // dir 0: edges between rows cy-1 and cy (hedge runs along x); dir 1: between columns (runs along y).
        for (int dir = 0; dir < 2; ++dir) {
            const int lines = dir == 0 ? h_ : w_, along = dir == 0 ? w_ : h_;
            for (int l = 1; l < lines; ++l) {
                int run = 0;
                for (int a = 0; a <= along; ++a) {
                    bool edge = false;
                    if (a < along) {
                        const int ax = dir == 0 ? a : l, ay = dir == 0 ? l : a;    // cell on one side
                        const int bx = dir == 0 ? a : l - 1, by = dir == 0 ? l - 1 : a;  // and the other
                        edge = open(ax, ay) && open(bx, by) && field(ax, ay) != field(bx, by);
                    }
                    if (edge) { ++run; continue; }
                    // A run of `run` boundary edges ended before `a`: split it into hedges with gates.
                    for (int s0 = a - run; run >= 3 && s0 + 3 <= a;) {
                        const int len = std::min(a - s0, 3 + static_cast<int>(hash_2d(s0, l + dir * 7919, seed + 301) * 6.0f));
                        if (len >= 3 && hash_2d(s0, l + dir * 7919, seed + 302) < hedgerows) {
                            const float mid = (static_cast<float>(s0) + 0.5f * static_cast<float>(len)) * cs_;
                            const float off = static_cast<float>(l) * cs_;
                            const Vec2 c = dir == 0 ? Vec2{mid, off} : Vec2{off, mid};
                            if (!near_site(c, 34.0f, 12.0f)) {
                                Prop pr{Prop::Hedge, c.x, c.y, static_cast<float>(len) * cs_, 1.0f,
                                        1.3f + 0.5f * hash_2d(s0, l + dir * 7919, seed + 303), dir == 0 ? 0.0f : kPi * 0.5f};
                                pr.seed = (next_seed_++ * 0x9E3779B1u) & 0xFFFFFFu;
                                props_.push_back(pr);
                            }
                        }
                        s0 += len + 1;
                    }
                    run = 0;
                }
            }
        }
    }
    if (stone_walls > 0.0f) {
        constexpr float kPatch = 14.0f;
        const int px = static_cast<int>(world_w() / kPatch), py = static_cast<int>(world_h() / kPatch);
        for (int j = 0; j < py; ++j) {
            for (int i = 0; i < px; ++i) {
                if (hash_2d(i, j, seed + 401) >= stone_walls) continue;
                const Vec2 c{(static_cast<float>(i) + 0.2f + 0.6f * hash_2d(i, j, seed + 402)) * kPatch,
                             (static_cast<float>(j) + 0.2f + 0.6f * hash_2d(i, j, seed + 403)) * kPatch};
                const float len = 4.0f + 6.0f * hash_2d(i, j, seed + 404);
                const float rot = hash_2d(i, j, seed + 405) * kPi;
                const Vec2 d{std::cos(rot), std::sin(rot)};
                bool ok = !near_site(c, 34.0f, 12.0f);
                for (float t = -0.5f * len - 1.0f; ok && t <= 0.5f * len + 1.0f; t += 1.0f) {
                    const Vec2 q = c + d * t;
                    ok = open(cell_x(q.x), cell_y(q.y));
                }
                if (!ok) continue;
                Prop pr{Prop::Wall, c.x, c.y, len, 0.5f, 0.9f + 0.25f * hash_2d(i, j, seed + 406), rot};
                pr.seed = (next_seed_++ * 0x9E3779B1u) & 0xFFFFFFu;
                props_.push_back(pr);
            }
        }
    }
}

bool GameMap::line_passable(Vec2 a, Vec2 b, MoveClass mc) const {
    float len = dist(a, b);
    float step = cs_ * 0.4f;
    int n = std::max(1, static_cast<int>(len / step));
    for (int i = 0; i <= n; ++i) {
        Vec2 p = a + (b - a) * (static_cast<float>(i) / static_cast<float>(n));
        if (!passable_at(p, mc)) return false;
    }
    return true;
}

Vec2 GameMap::nearest_passable(Vec2 p, MoveClass mc, int max_radius) const {
    int pcx = clamp(cell_x(p.x), 0, w_ - 1), pcy = clamp(cell_y(p.y), 0, h_ - 1);
    if (passable(pcx, pcy, mc) && in_bounds(cell_x(p.x), cell_y(p.y))) return p;
    for (int r = 1; r <= max_radius; ++r) {
        float best = 1e30f;
        Vec2 best_p = p;
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                if (std::max(std::abs(dx), std::abs(dy)) != r) continue;
                int cx = pcx + dx, cy = pcy + dy;
                if (!in_bounds(cx, cy) || !passable(cx, cy, mc)) continue;
                Vec2 c = cell_center(cx, cy);
                float d = dist_sq(c, p);
                if (d < best) { best = d; best_p = c; }
            }
        }
        if (best < 1e30f) return best_p;
    }
    return p;
}

float GameMap::vertex_height(int vx, int vy) const {
    vx = clamp(vx, 0, w_);
    vy = clamp(vy, 0, h_);
    return heights_[static_cast<size_t>(vy) * (w_ + 1) + vx];
}

float GameMap::ground_height(Vec2 p) const {
    float fx = p.x / cs_, fy = p.y / cs_;
    int x0 = static_cast<int>(std::floor(fx)), y0 = static_cast<int>(std::floor(fy));
    float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
    float a = vertex_height(x0, y0), b = vertex_height(x0 + 1, y0);
    float c = vertex_height(x0, y0 + 1), d = vertex_height(x0 + 1, y0 + 1);
    return lerp(lerp(a, b, tx), lerp(c, d, tx), ty);
}

float GameMap::surface_height(Vec2 p) const {
    float g = ground_height(p);
    switch (terrain_at(p)) {
        case Terrain::Bridge: return std::max(g, kBridgeLevel);
        case Terrain::Water: return std::max(g, kWaterLevel);
        default: return g;
    }
}

}  // namespace sf
