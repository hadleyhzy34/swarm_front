#include "sim_world.h"

#include <godot_cpp/classes/json.hpp>

#include "sf/json.h"
#include "sf/unit_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/utility_functions.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/packed_int32_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>

namespace godot {

namespace {
sf::Vec2 to_sf(Vector2 v) { return {static_cast<float>(v.x), static_cast<float>(v.y)}; }

const Color kTeamColor[sf::kTeams] = {Color(0.32f, 0.47f, 0.82f), Color(0.80f, 0.30f, 0.24f)};

Color terrain_color(sf::Terrain t) {
    switch (t) {
        case sf::Terrain::Grass: return Color(0.36f, 0.48f, 0.24f);
        case sf::Terrain::Field: return Color(0.70f, 0.62f, 0.33f);
        case sf::Terrain::Road: return Color(0.52f, 0.46f, 0.37f);
        case sf::Terrain::Forest: return Color(0.19f, 0.30f, 0.14f);
        case sf::Terrain::Water: return Color(0.24f, 0.27f, 0.22f);
        case sf::Terrain::Building: return Color(0.42f, 0.40f, 0.37f);
        case sf::Terrain::Bridge: return Color(0.45f, 0.38f, 0.30f);
        default: return Color(1, 0, 1);
    }
}

float muzzle_height(sf::WeaponClass c) {
    switch (c) {
        case sf::WeaponClass::TankGun: return 2.0f;
        case sf::WeaponClass::Howitzer: return 1.6f;
        default: return 1.3f;
    }
}
}  // namespace

// ---------------------------------------------------------------- lifecycle

void SimWorld::new_game(int64_t seed, bool ai_opponent, bool default_roster) {
    game_.new_game(static_cast<uint32_t>(seed), ai_opponent, default_roster);
    started_ = true;
    accumulator_ = 0.0;
}

int64_t SimWorld::advance(double delta) {
    if (!started_ || paused_) return 0;
    constexpr int kMaxTicksPerFrame = 8;
    accumulator_ += delta * time_scale_;
    int n = 0;
    auto t0 = std::chrono::steady_clock::now();
    while (accumulator_ >= sf::kDt && n < kMaxTicksPerFrame) {
        game_.tick();
        accumulator_ -= sf::kDt;
        ++n;
    }
    if (n == kMaxTicksPerFrame && accumulator_ > sf::kDt) accumulator_ = sf::kDt;  // drop backlog
    if (n > 0) last_tick_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n;
    return n;
}

void SimWorld::set_team_resources(int64_t team, double manpower, double fuel) {
    game_.world().set_resources(static_cast<int>(team), static_cast<float>(manpower), static_cast<float>(fuel));
}

Dictionary SimWorld::get_hq_frame(int64_t team) const {
    Dictionary d;
    if (team < 0 || team >= sf::kTeams) return d;
    const sf::World& w = game_.world();
    sf::Vec2 p = w.map().hq_site(static_cast<int>(team));
    sf::Vec2 f = w.hq_forward(static_cast<int>(team));
    sf::Vec2 rgt{-f.y, f.x};  // right-hand side when facing forward (x right, z down on screen)
    d["pos"] = Vector2(p.x, p.y);
    d["forward"] = Vector2(f.x, f.y);
    d["right"] = Vector2(rgt.x, rgt.y);
    return d;
}

int64_t SimWorld::unit_type_from_name(const String& name) const {
    return sf::unit_registry().find(std::string(name.utf8().get_data()));
}

namespace {
float num(const Dictionary& d, const char* k, float def) {
    return d.has(k) ? static_cast<float>(static_cast<double>(d[k])) : def;
}
std::string str(const Dictionary& d, const char* k, const char* def) {
    return d.has(k) ? std::string(String(d[k]).utf8().get_data()) : std::string(def);
}
}  // namespace

// ---------------------------------------------------------------- maps (docs/02_tutorials/02_MAPS.md)

namespace {
bool to_vec2(const Variant& v, sf::Vec2& out) {
    if (v.get_type() == Variant::VECTOR2) {
        const Vector2 p = v;
        out = {p.x, p.y};
        return true;
    }
    if (v.get_type() != Variant::ARRAY) return false;
    const Array a = v;
    if (a.size() != 2) return false;
    for (int i = 0; i < 2; ++i)
        if (a[i].get_type() != Variant::INT && a[i].get_type() != Variant::FLOAT) return false;
    out = {static_cast<float>(static_cast<double>(a[0])), static_cast<float>(static_cast<double>(a[1]))};
    return true;
}

std::vector<sf::Vec2> to_points(const Variant& v, const std::string& what, PackedStringArray& errors) {
    std::vector<sf::Vec2> out;
    if (v.get_type() != Variant::ARRAY) {
        errors.push_back(String((what + ": 'points' must be a list of [x, z]").c_str()));
        return out;
    }
    const Array a = v;
    for (int64_t i = 0; i < a.size(); ++i) {
        sf::Vec2 p;
        if (to_vec2(a[i], p)) out.push_back(p);
        else errors.push_back(String((what + ": point " + std::to_string(i) + " is not [x, z]").c_str()));
    }
    return out;
}

void check_keys(const Dictionary& d, const std::string& what, std::initializer_list<const char*> known, PackedStringArray& errors) {
    const Array keys = d.keys();
    for (int64_t i = 0; i < keys.size(); ++i) {
        const String k = keys[i];
        bool ok = false;
        for (const char* n : known) ok |= k == n;
        if (!ok) errors.push_back(String((what + ": unknown field '").c_str()) + k + String("'"));
    }
}

template <typename F>
void each_dict(const Dictionary& d, const char* key, PackedStringArray& errors, F fn) {
    if (!d.has(key)) return;
    if (d[key].get_type() != Variant::ARRAY) {
        errors.push_back(String((std::string(key) + " must be a list").c_str()));
        return;
    }
    const Array a = d[key];
    for (int64_t i = 0; i < a.size(); ++i) {
        const std::string what = std::string(key) + "[" + std::to_string(i) + "]";
        if (a[i].get_type() != Variant::DICTIONARY) errors.push_back(String((what + " must be an object").c_str()));
        else fn(Dictionary(a[i]), what);
    }
}
}  // namespace

PackedStringArray SimWorld::set_map(const Dictionary& d) {
    PackedStringArray errors;
    sf::MapSpec s;
    // Start empty: a map file describes everything it wants (the built-in default is river_crossing).
    check_keys(d, "map", {"name", "description", "size", "symmetric", "generator", "random", "terrain", "rivers", "roads",
                          "areas", "villages", "buildings", "hq", "capture_points"}, errors);
    s.name = str(d, "name", "custom");
    if (d.has("size")) {
        sf::Vec2 size;
        if (to_vec2(d["size"], size) && size.x >= 64.0f && size.y >= 64.0f) {
            s.cells_w = static_cast<int>(size.x / s.cell_size);
            s.cells_h = static_cast<int>(size.y / s.cell_size);
        } else {
            errors.push_back("size must be [width, depth] in metres, at least [64, 64]");
        }
    }
    s.symmetric = d.get("symmetric", false);
    const String gen = d.get("generator", "none");
    if (gen == "random") s.random = true;
    else if (gen != "none") errors.push_back("generator must be \"random\" or \"none\"");
    if (d.has("random")) {
        const Dictionary r = d["random"];
        check_keys(r, "random", {"rivers", "farms", "lakes", "forests", "fields", "hills", "hedgerows", "walls"}, errors);
        s.random_params.rivers = static_cast<int>(num(r, "rivers", -1));
        s.random_params.villages = static_cast<int>(num(r, "farms", -1));
        s.random_params.lakes = static_cast<int>(num(r, "lakes", -1));
        s.random_params.forest_cover = num(r, "forests", -1);
        s.random_params.field_cover = num(r, "fields", -1);
        s.random_params.hills_m = num(r, "hills", -1);
        s.random_params.hedgerows = num(r, "hedgerows", -1);
        s.random_params.stone_walls = num(r, "walls", -1);
    }
    if (d.has("terrain")) {
        const Dictionary t = d["terrain"];
        check_keys(t, "terrain", {"fields", "forests", "hills", "forest_style", "hedgerows", "walls"}, errors);
        s.field_cover = num(t, "fields", s.field_cover);
        s.forest_cover = num(t, "forests", s.forest_cover);
        s.hills_m = num(t, "hills", s.hills_m);
        s.hedgerows = num(t, "hedgerows", s.hedgerows);
        s.stone_walls = num(t, "walls", s.stone_walls);
        s.forest_style = str(t, "forest_style", s.forest_style.c_str());
    }
    each_dict(d, "rivers", errors, [&](const Dictionary& r, const std::string& what) {
        check_keys(r, what, {"points", "width"}, errors);
        sf::MapSpec::River river;
        river.points = to_points(r.get("points", Variant()), what, errors);
        river.width = num(r, "width", river.width);
        if (river.points.size() < 2) errors.push_back(String((what + ": needs at least 2 points").c_str()));
        s.rivers.push_back(river);
    });
    each_dict(d, "roads", errors, [&](const Dictionary& r, const std::string& what) {
        check_keys(r, what, {"points", "width", "bridge"}, errors);
        sf::MapSpec::Road road;
        road.points = to_points(r.get("points", Variant()), what, errors);
        road.width = num(r, "width", road.width);
        const String b = r.get("bridge", "auto");
        road.bridge = b == "timber" ? 1 : b == "stone" ? 2 : 0;
        if (b != "auto" && b != "timber" && b != "stone") errors.push_back(String((what + ": bridge must be auto, timber or stone").c_str()));
        if (road.points.size() < 2) errors.push_back(String((what + ": needs at least 2 points").c_str()));
        s.roads.push_back(road);
    });
    each_dict(d, "areas", errors, [&](const Dictionary& a, const std::string& what) {
        check_keys(a, what, {"kind", "center", "radius", "polygon", "style", "edge_noise"}, errors);
        sf::MapSpec::Area area;
        const String k = a.get("kind", "forest");
        if (k == "forest") area.kind = sf::MapSpec::Area::Forest;
        else if (k == "field") area.kind = sf::MapSpec::Area::Field;
        else if (k == "clear") area.kind = sf::MapSpec::Area::Clear;
        else if (k == "lake") area.kind = sf::MapSpec::Area::Lake;
        else errors.push_back(String((what + ": kind must be forest, field, clear or lake").c_str()));
        if (a.has("polygon")) area.polygon = to_points(a["polygon"], what, errors);
        else if (!to_vec2(a.get("center", Variant()), area.center)) errors.push_back(String((what + ": needs 'center' [x, z] or 'polygon'").c_str()));
        area.radius = num(a, "radius", area.radius);
        area.style = str(a, "style", "");
        area.edge_noise = num(a, "edge_noise", area.edge_noise);
        s.areas.push_back(area);
    });
    each_dict(d, "villages", errors, [&](const Dictionary& v, const std::string& what) {
        check_keys(v, what, {"center", "radius", "houses", "style", "church", "farm"}, errors);
        sf::MapSpec::Village village;
        if (!to_vec2(v.get("center", Variant()), village.center)) errors.push_back(String((what + ": needs 'center' [x, z]").c_str()));
        village.radius = num(v, "radius", village.radius);
        village.houses = static_cast<int>(num(v, "houses", static_cast<float>(village.houses)));
        village.church = v.get("church", false);
        village.farm = v.get("farm", false);
        village.style = str(v, "style", village.farm ? "farm" : "village");
        s.villages.push_back(village);
    });
    each_dict(d, "buildings", errors, [&](const Dictionary& b, const std::string& what) {
        check_keys(b, what, {"at", "size", "height", "style"}, errors);
        sf::MapSpec::Building building;
        if (!to_vec2(b.get("at", Variant()), building.center)) errors.push_back(String((what + ": needs 'at' [x, z]").c_str()));
        if (b.has("size") && !to_vec2(b["size"], building.size)) errors.push_back(String((what + ": size must be [x, z] metres").c_str()));
        building.height = num(b, "height", building.height);
        building.style = str(b, "style", "village");
        s.buildings.push_back(building);
    });
    if (d.has("hq")) {
        const Array a = d["hq"];
        sf::Vec2 p;
        if (to_vec2(d["hq"], p)) {
            s.hq = {p, p};
            if (!s.symmetric) errors.push_back("hq: give both HQs [[x, z], [x, z]] unless the map is symmetric");
        } else if (a.size() == 2 && to_vec2(a[0], s.hq[0]) && to_vec2(a[1], s.hq[1])) {
        } else {
            errors.push_back("hq must be [x, z] (symmetric maps) or [[x, z], [x, z]]");
        }
    } else if (!s.random) {
        errors.push_back("hq is required (or use \"generator\": \"random\")");
    }
    if (d.has("capture_points")) s.capture_points = to_points(d["capture_points"], std::string("capture_points"), errors);
    if (s.random && !d.has("hq")) s.hq = {};  // filled in by the generator
    if (errors.is_empty()) game_.world().set_map_spec(s);
    return errors;
}

void SimWorld::reset_map() { game_.world().set_map_spec(sf::river_crossing_spec()); }

PackedStringArray SimWorld::validate_map() const {
    PackedStringArray out;
    for (const std::string& p : sf::validate_map(game_.world().map())) out.push_back(String(p.c_str()));
    return out;
}

int64_t SimWorld::register_unit_type(const String& key, const Dictionary& def) {
    // One JSON → UnitDef mapping for the game and the headless env (core/src/unit_loader.cpp).
    const String text = JSON::stringify(def, "", false, true);
    std::string err;
    const sf::Json j = sf::Json::parse(std::string(text.utf8().get_data()), &err);
    if (!j.is_object()) {
        UtilityFunctions::push_error("unit type '", key, "': ", String(err.c_str()));
        return -1;
    }
    return sf::unit_registry().add(sf::unit_def_from_json(std::string(key.utf8().get_data()), j));
}

bool SimWorld::set_team_faction(int64_t team, const String& faction_key, const Dictionary& f) {
    if (team < 0 || team >= sf::kTeams) return false;
    sf::FactionDef fd;
    fd.key = faction_key.utf8().get_data();
    bool ok = true;
    auto resolve = [&](const Variant& v) {
        int id = sf::unit_registry().find(std::string(String(v).utf8().get_data()));
        if (id < 0) {
            UtilityFunctions::push_error("faction '", faction_key, "': unknown unit type '", v, "'");
            ok = false;
        }
        return id;
    };
    if (f.has("hq")) fd.hq_type = resolve(f["hq"]);
    for (const char* list : {"roster", "ai_build_order"}) {
        Array keys = f.get(list, Array());
        auto& out = std::string(list) == "roster" ? fd.roster : fd.ai_build_order;
        for (int64_t i = 0; i < keys.size(); ++i) {
            int id = resolve(keys[i]);
            if (id >= 0) out.push_back(static_cast<sf::UnitType>(id));
        }
    }
    game_.world().set_faction(static_cast<int>(team), std::move(fd));
    return ok;
}

PackedInt32Array SimWorld::get_team_roster(int64_t team) const {
    PackedInt32Array out;
    if (team < 0 || team >= sf::kTeams) return out;
    const auto& roster = game_.world().team(static_cast<int>(team)).faction.roster;
    if (roster.empty()) {
        for (int t = 0; t < sf::unit_type_count(); ++t)
            if (sf::unit_def(static_cast<sf::UnitType>(t)).buildable) out.push_back(t);
    } else {
        for (auto t : roster) out.push_back(static_cast<int32_t>(t));
    }
    return out;
}

int64_t SimWorld::spawn_group(int64_t team, int64_t unit_type, int64_t count, Vector2 center, double facing,
                              int64_t per_row, double spacing) {
    if (team < 0 || team >= sf::kTeams || !sf::unit_registry().valid(static_cast<int>(unit_type)) || count <= 0) return 0;
    sf::World& w = game_.world();
    const auto type = static_cast<sf::UnitType>(unit_type);
    const sf::MoveClass mc = sf::unit_def(type).move_class;
    const sf::Vec2 fwd = sf::dir_from_angle(static_cast<float>(facing));
    const sf::Vec2 lat = fwd.perp();
    const int cols = static_cast<int>(per_row > 0 ? per_row : 5);
    const float sp = static_cast<float>(spacing > 0.0 ? spacing : 3.0);
    int64_t placed = 0;
    for (int64_t i = 0; i < count; ++i) {
        const int row = static_cast<int>(i) / cols, col = static_cast<int>(i) % cols;
        const int in_row = static_cast<int>(std::min<int64_t>(cols, count - static_cast<int64_t>(row) * cols));
        sf::Vec2 p = to_sf(center) + lat * ((static_cast<float>(col) - static_cast<float>(in_row - 1) * 0.5f) * sp) -
                     fwd * (static_cast<float>(row) * sp);
        p = w.map().nearest_passable(p, mc, 16);
        if (!w.map().passable_at(p, mc)) continue;
        w.spawn(type, static_cast<int>(team), p, static_cast<float>(facing));
        ++placed;
    }
    return placed;
}

bool SimWorld::visible_to_player(size_t s) const { return reveal_ || game_.world().unit_visible_to(s, kPlayerTeam); }

sf::Vec2 SimWorld::interp_pos(size_t s, double alpha) const {
    const sf::World& w = game_.world();
    float a = static_cast<float>(alpha);
    return {sf::lerp(w.prev_x[s], w.x[s], a), sf::lerp(w.prev_y[s], w.y[s], a)};
}

float SimWorld::interp_heading(size_t s, double alpha) const {
    const sf::World& w = game_.world();
    return w.prev_heading[s] + sf::wrap_angle(w.heading[s] - w.prev_heading[s]) * static_cast<float>(alpha);
}

// ---------------------------------------------------------------- static map

Dictionary SimWorld::get_map_info() const {
    const sf::GameMap& m = game_.world().map();
    Dictionary d;
    d["cells"] = Vector2i(m.width(), m.height());
    d["cell_size"] = m.cell_size();
    d["world_size"] = Vector2(m.world_w(), m.world_h());
    d["hq0"] = Vector2(m.hq_site(0).x, m.hq_site(0).y);
    d["hq1"] = Vector2(m.hq_site(1).x, m.hq_site(1).y);
    d["water_level"] = sf::GameMap::kWaterLevel;
    d["bridge_level"] = sf::GameMap::kBridgeLevel;
    d["name"] = String(m.name().c_str());
    PackedStringArray styles;
    for (const std::string& st : m.styles()) styles.push_back(String(st.c_str()));
    d["styles"] = styles;  // Prop style index -> name (get_props)
    PackedVector2Array caps;
    for (sf::Vec2 c : m.capture_sites()) caps.push_back(Vector2(c.x, c.y));
    d["capture_points"] = caps;
    return d;
}

Ref<ArrayMesh> SimWorld::build_terrain_mesh() const {
    const sf::GameMap& m = game_.world().map();
    const int W1 = m.width() + 1, H1 = m.height() + 1;
    const float cs = m.cell_size();
    PackedVector3Array verts, normals;
    PackedVector2Array uvs;
    PackedInt32Array idx;
    verts.resize(W1 * H1);
    normals.resize(W1 * H1);
    uvs.resize(W1 * H1);
    for (int vy = 0; vy < H1; ++vy) {
        for (int vx = 0; vx < W1; ++vx) {
            int i = vy * W1 + vx;
            verts.set(i, Vector3(vx * cs, m.vertex_height(vx, vy), vy * cs));
            float dx = (m.vertex_height(vx + 1, vy) - m.vertex_height(vx - 1, vy)) / (2.0f * cs);
            float dz = (m.vertex_height(vx, vy + 1) - m.vertex_height(vx, vy - 1)) / (2.0f * cs);
            normals.set(i, Vector3(-dx, 1.0f, -dz).normalized());
            uvs.set(i, Vector2(static_cast<float>(vx) / m.width(), static_cast<float>(vy) / m.height()));
        }
    }
    idx.resize(static_cast<int64_t>(m.width()) * m.height() * 6);
    int k = 0;
    for (int cy = 0; cy < m.height(); ++cy) {
        for (int cx = 0; cx < m.width(); ++cx) {
            int i00 = cy * W1 + cx, i10 = i00 + 1, i01 = i00 + W1, i11 = i01 + 1;
            // Clockwise when seen from above (Godot's front-face winding).
            idx.set(k++, i00); idx.set(k++, i10); idx.set(k++, i11);
            idx.set(k++, i00); idx.set(k++, i11); idx.set(k++, i01);
        }
    }
    Array arrays;
    arrays.resize(Mesh::ARRAY_MAX);
    arrays[Mesh::ARRAY_VERTEX] = verts;
    arrays[Mesh::ARRAY_NORMAL] = normals;
    arrays[Mesh::ARRAY_TEX_UV] = uvs;
    arrays[Mesh::ARRAY_INDEX] = idx;
    Ref<ArrayMesh> mesh;
    mesh.instantiate();
    mesh->add_surface_from_arrays(Mesh::PRIMITIVE_TRIANGLES, arrays);
    return mesh;
}

Ref<Image> SimWorld::get_terrain_image() const {
    const sf::GameMap& m = game_.world().map();
    PackedByteArray bytes;
    bytes.resize(static_cast<int64_t>(m.width()) * m.height() * 3);
    uint8_t* p = bytes.ptrw();
    for (int cy = 0; cy < m.height(); ++cy) {
        for (int cx = 0; cx < m.width(); ++cx) {
            Color c = terrain_color(m.terrain(cx, cy));
            float n = 0.9f + 0.2f * sf::hash_2d(cx, cy, 777);
            int i = (cy * m.width() + cx) * 3;
            p[i + 0] = static_cast<uint8_t>(sf::clamp(c.r * n, 0.0f, 1.0f) * 255.0f);
            p[i + 1] = static_cast<uint8_t>(sf::clamp(c.g * n, 0.0f, 1.0f) * 255.0f);
            p[i + 2] = static_cast<uint8_t>(sf::clamp(c.b * n, 0.0f, 1.0f) * 255.0f);
        }
    }
    return Image::create_from_data(m.width(), m.height(), false, Image::FORMAT_RGB8, bytes);
}

// Road field for the terrain shader (docs/01_milestones/01_ENVIRONMENT_ART.md, phase 3). Purely cosmetic.
//   R: distance from the nearest road centreline (m, capped at 16)
//   G: that road's half width (m)
//   B: village mask (1 near buildings, fading to 0 by ~12 m): cobbles instead of dirt
// Half floats, so the distance stays smooth enough to derive rut normals from.
Ref<Image> SimWorld::get_road_image(int64_t px_per_cell) const {
    const sf::GameMap& m = game_.world().map();
    const int ppc = static_cast<int>(std::clamp<int64_t>(px_per_cell, 1, 16));
    const int W = m.width() * ppc, H = m.height() * ppc;
    const float cs = m.cell_size();
    const auto& roads = m.roads();

    // Village mask per cell corner (distance to the nearest building footprint), interpolated below.
    const int VW = m.width() + 1, VH = m.height() + 1;
    std::vector<float> village(static_cast<size_t>(VW) * VH, 0.0f);
    for (int vy = 0; vy < VH; ++vy) {
        for (int vx = 0; vx < VW; ++vx) {
            const sf::Vec2 p{static_cast<float>(vx) * cs, static_cast<float>(vy) * cs};
            float best = 1e30f;
            for (const sf::Prop& pr : m.props()) {
                if (pr.kind != sf::Prop::Building) continue;
                const float dx = std::max(std::fabs(p.x - pr.x) - pr.sx * 0.5f, 0.0f);
                const float dy = std::max(std::fabs(p.y - pr.y) - pr.sy * 0.5f, 0.0f);
                best = std::min(best, dx * dx + dy * dy);
            }
            village[static_cast<size_t>(vy) * VW + vx] = 1.0f - sf::smoothstep(5.0f, 12.0f, std::sqrt(best));
        }
    }

    PackedByteArray bytes;
    bytes.resize(static_cast<int64_t>(W) * H * 3 * 4);
    float* out = reinterpret_cast<float*>(bytes.ptrw());
    for (int iy = 0; iy < H; ++iy) {
        for (int ix = 0; ix < W; ++ix) {
            const float fx = (static_cast<float>(ix) + 0.5f) / static_cast<float>(ppc);  // cells
            const float fy = (static_cast<float>(iy) + 0.5f) / static_cast<float>(ppc);
            const sf::Vec2 p{fx * cs, fy * cs};
            float best = 16.0f, hw = 3.0f;
            for (const sf::RoadSegment& r : roads) {
                const sf::Vec2 ab = r.b - r.a, ap = p - r.a;
                const float t = sf::clamp((ap.x * ab.x + ap.y * ab.y) / std::max(ab.length_sq(), 1e-6f), 0.0f, 1.0f);
                const float d = sf::dist(p, r.a + ab * t);
                if (d - r.half_width < best - hw) {  // nearest road edge wins where roads meet
                    best = d;
                    hw = r.half_width;
                }
            }
            const int x0 = std::min(static_cast<int>(fx), VW - 2), y0 = std::min(static_cast<int>(fy), VH - 2);
            const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
            auto v = [&](int x, int y) { return village[static_cast<size_t>(y) * VW + x]; };
            const float vil = sf::lerp(sf::lerp(v(x0, y0), v(x0 + 1, y0), tx), sf::lerp(v(x0, y0 + 1), v(x0 + 1, y0 + 1), tx), ty);
            float* o = out + (static_cast<size_t>(iy) * W + ix) * 3;
            o[0] = std::min(best, 16.0f);
            o[1] = hw;
            o[2] = vil;
        }
    }
    Ref<Image> img = Image::create_from_data(W, H, false, Image::FORMAT_RGBF, bytes);
    img->convert(Image::FORMAT_RGBH);
    return img;
}

// Bridges for the client to build (phase 4): every run of Bridge cells along a road centreline.
// Stride 7: ax, az, bx, bz (deck ends over the water, metres), half width, deck top y, style (0 timber, 1 stone).
// Bridges in a village (10+ houses within 60 m; hamlets have at most 8) are stone, the others timber.
PackedFloat32Array SimWorld::get_bridges() const {
    const sf::GameMap& m = game_.world().map();
    PackedFloat32Array out;
    for (const sf::RoadSegment& r : m.roads()) {
        const float len = sf::dist(r.a, r.b);
        if (len < 1e-3f) continue;
        const sf::Vec2 dir = (r.b - r.a) / len;
        const sf::Vec2 side{-dir.y, dir.x};
        auto on_bridge = [&](float t) {
            const sf::Vec2 c = r.a + dir * t;
            for (float o : {-r.half_width * 0.8f, 0.0f, r.half_width * 0.8f})
                if (m.terrain_at(c + side * o) == sf::Terrain::Bridge) return true;
            return false;
        };
        float start = -1.0f;
        for (float t = 0.0f; t <= len + 0.25f; t += 0.25f) {
            const bool b = t <= len && on_bridge(t);
            if (b && start < 0.0f) start = t;
            if (!b && start >= 0.0f) {
                const sf::Vec2 a = r.a + dir * start, e = r.a + dir * (t - 0.25f);
                const sf::Vec2 mid = (a + e) * 0.5f;
                int houses = 0;
                for (const sf::Prop& pr : m.props())
                    houses += pr.kind == sf::Prop::Building && sf::dist(mid, {pr.x, pr.y}) < 60.0f;
                const float stone = r.bridge == 1 ? 0.0f : r.bridge == 2 ? 1.0f : (houses >= 10 ? 1.0f : 0.0f);
                for (float v : {a.x, a.y, e.x, e.y, r.half_width, sf::GameMap::kBridgeLevel, stone})
                    out.push_back(v);
                start = -1.0f;
            }
        }
    }
    return out;
}

namespace {
constexpr uint32_t kSplatSeed = 0x5EED7E11u;  // fixed: looks are independent of the match seed
enum SplatLayer { kGrass, kMeadow, kField, kForest, kRoad, kEarth, kRock, kRiverbed, kLayers };

int class_layer(sf::Terrain t) {
    switch (t) {
        case sf::Terrain::Field: return kField;
        case sf::Terrain::Forest: return kForest;
        case sf::Terrain::Road: return kGrass;  // roads are drawn from get_road_image() (phase 3)
        case sf::Terrain::Building: return kEarth;
        case sf::Terrain::Water: return kRiverbed;
        case sf::Terrain::Bridge: return kRiverbed;  // the deck is a prop; under it is river
        default: return kGrass;
    }
}

// Ground material weights at (fx, fy) in cells, normalised to sum 1. Shared by the splat maps and
// the grass clutter so tufts grow exactly where the shader draws grass.
void splat_weights(const sf::GameMap& m, float fx, float fy, float (&w)[kLayers]) {
    const uint32_t kSeed = kSplatSeed;
    const float cs = m.cell_size();
    // 3x3 box filter of the (noise-warped) class map: soft ~1-cell transitions instead of the 2 m grid.
    constexpr float kTaps[3] = {-0.7f, 0.0f, 0.7f};
    for (float& v : w) v = 0.0f;
    const float wx = (sf::fbm(fx * 0.3f, fy * 0.3f, kSeed + 1, 3) - 0.5f) * 2.2f;
    const float wy = (sf::fbm(fx * 0.3f, fy * 0.3f, kSeed + 2, 3) - 0.5f) * 2.2f;
    for (float ty : kTaps) {
        for (float tx : kTaps) {
            const int cx = static_cast<int>(std::floor(fx + wx + tx));
            const int cy = static_cast<int>(std::floor(fy + wy + ty));
            w[class_layer(m.terrain(cx, cy))] += 1.0f / 9.0f;
        }
    }
    // Grass splits into lush and dry meadow patches (tens of metres), plus small bare spots.
    const float macro = sf::fbm(fx * 0.05f, fy * 0.05f, kSeed + 3, 4);
    const float dry = sf::smoothstep(0.42f, 0.62f, macro);
    const float bare = sf::smoothstep(0.72f, 0.80f, sf::fbm(fx * 0.35f, fy * 0.35f, kSeed + 4, 3)) * 0.8f;
    const float g = w[kGrass];
    w[kGrass] = g * (1.0f - dry) * (1.0f - bare);
    w[kMeadow] += g * dry * (1.0f - bare);
    w[kEarth] += g * bare;
    // Forest floor is patchy at its edges.
    const float f = w[kForest] * sf::smoothstep(0.25f, 0.5f, w[kForest] + (macro - 0.5f) * 0.6f);
    w[kGrass] += w[kForest] - f;
    w[kForest] = f;

    // Height rules: riverbed below the waterline, muddy banks just above it, rock on steep slopes.
    const sf::Vec2 wp{fx * cs, fy * cs};
    const float h = m.ground_height(wp);
    const float hx = m.ground_height(wp + sf::Vec2{0.5f, 0.0f}) - m.ground_height(wp - sf::Vec2{0.5f, 0.0f});
    const float hz = m.ground_height(wp + sf::Vec2{0.0f, 0.5f}) - m.ground_height(wp - sf::Vec2{0.0f, 0.5f});
    const float slope = std::sqrt(hx * hx + hz * hz);  // rise per metre
    const float n = sf::fbm(fx * 0.8f, fy * 0.8f, kSeed + 5, 3) - 0.5f;
    const float under = 1.0f - sf::smoothstep(-0.35f, -0.05f, h + n * 0.3f);
    const float bank = (1.0f - sf::smoothstep(0.0f, 0.25f, h + n * 0.25f)) * (1.0f - under);
    const float rock = sf::smoothstep(0.42f, 0.75f, slope + n * 0.25f) * (1.0f - under);
    for (int k = 0; k < kLayers; ++k) w[k] *= (1.0f - under) * (1.0f - rock);
    w[kRiverbed] += under;
    w[kRock] += rock;
    for (int k = 0; k < kLayers; ++k)
        if (k != kRiverbed && k != kRock) w[k] *= 1.0f - bank;
    w[kEarth] += bank;

    float sum = 0.0f;
    for (float v : w) sum += v;
    sum = std::max(sum, 1e-4f);
    for (float& v : w) v /= sum;
}

float road_distance(const sf::GameMap& m, sf::Vec2 p) {  // to the nearest road edge (negative inside)
    float best = 1e30f;
    for (const sf::RoadSegment& r : m.roads()) {
        const sf::Vec2 ab = r.b - r.a, ap = p - r.a;
        const float t = sf::clamp((ap.x * ab.x + ap.y * ab.y) / std::max(ab.length_sq(), 1e-6f), 0.0f, 1.0f);
        best = std::min(best, sf::dist(p, r.a + ab * t) - r.half_width);
    }
    return best;
}
}  // namespace

// Ground material weights for the terrain shader (docs/01_milestones/01_ENVIRONMENT_ART.md, phase 2). Purely cosmetic:
// the noise below never feeds back into the simulation.
//   image 0: R grass, G dry meadow, B ploughed field, A forest floor
//   image 1: R building contact (not a layer weight: roads come from get_road_image), G bare earth/mud,
//            B rock, A riverbed
TypedArray<Image> SimWorld::get_splat_images(int64_t px_per_cell) const {
    const sf::GameMap& m = game_.world().map();
    const int ppc = static_cast<int>(std::clamp<int64_t>(px_per_cell, 1, 16));
    const int W = m.width() * ppc, H = m.height() * ppc;
    const float cs = m.cell_size();
    PackedByteArray b0, b1;
    b0.resize(static_cast<int64_t>(W) * H * 4);
    b1.resize(static_cast<int64_t>(W) * H * 4);
    uint8_t* p0 = b0.ptrw();
    uint8_t* p1 = b1.ptrw();
    for (int iy = 0; iy < H; ++iy) {
        for (int ix = 0; ix < W; ++ix) {
            const float fx = (static_cast<float>(ix) + 0.5f) / static_cast<float>(ppc);  // cells
            const float fy = (static_cast<float>(iy) + 0.5f) / static_cast<float>(ppc);
            float w[kLayers];
            splat_weights(m, fx, fy, w);
            const sf::Vec2 wp{fx * cs, fy * cs};
            // Contact with buildings (phase 4): 1 at the wall, 0 by ~2.5 m out. The shader adds trodden dirt and AO.
            float near = 1e30f;
            for (const sf::Prop& pr : m.props()) {
                if (pr.kind != sf::Prop::Building) continue;
                const float dx = std::max(std::fabs(wp.x - pr.x) - pr.sx * 0.5f, 0.0f);
                const float dy = std::max(std::fabs(wp.y - pr.y) - pr.sy * 0.5f, 0.0f);
                near = std::min(near, dx * dx + dy * dy);
            }
            const float contact = 1.0f - sf::smoothstep(0.0f, 2.5f, std::sqrt(near));

            const size_t i = (static_cast<size_t>(iy) * W + ix) * 4;
            for (int k = 0; k < 4; ++k) {
                p0[i + k] = static_cast<uint8_t>(sf::clamp(w[k], 0.0f, 1.0f) * 255.0f + 0.5f);
                p1[i + k] = static_cast<uint8_t>(sf::clamp(w[k + 4], 0.0f, 1.0f) * 255.0f + 0.5f);
            }
            p1[i] = static_cast<uint8_t>(contact * 255.0f + 0.5f);  // channel of the (now analytic) road layer
        }
    }
    TypedArray<Image> out;
    out.push_back(Image::create_from_data(W, H, false, Image::FORMAT_RGBA8, b0));
    out.push_back(Image::create_from_data(W, H, false, Image::FORMAT_RGBA8, b1));
    return out;
}

// Grass clutter (phase 5): tufts on a jittered grid wherever the splat has grass or meadow, kept off
// roads, buildings and water, grouped into square chunks so the client can range-cull them.
// Returns [ [chunk centre (Vector2), MultiMesh buffer], ... ]. Buffer = 16 floats per tuft: the 3x4
// transform rows (rotation about y, uniform scale) + custom data (kind 0 green / 1 dry / 2 fern, phase, 0, 0).
Array SimWorld::get_clutter_chunks(double spacing_m, double chunk_m) const {
    const sf::GameMap& m = game_.world().map();
    const float cs = m.cell_size();
    const float sp = std::max(0.3f, static_cast<float>(spacing_m));
    const float ck = std::max(4.0f, static_cast<float>(chunk_m));
    const int nx = static_cast<int>(m.world_w() / sp), ny = static_cast<int>(m.world_h() / sp);
    const int cx = static_cast<int>(std::ceil(m.world_w() / ck)), cy = static_cast<int>(std::ceil(m.world_h() / ck));
    std::vector<std::vector<float>> chunks(static_cast<size_t>(cx) * cy);
    std::vector<const sf::Prop*> houses;
    for (const sf::Prop& pr : m.props())
        if (pr.kind == sf::Prop::Building) houses.push_back(&pr);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const float r0 = sf::hash_2d(i, j, kSplatSeed + 40), r1 = sf::hash_2d(i, j, kSplatSeed + 41);
            const float r2 = sf::hash_2d(i, j, kSplatSeed + 42), r3 = sf::hash_2d(i, j, kSplatSeed + 43);
            const sf::Vec2 p{(static_cast<float>(i) + r0) * sp, (static_cast<float>(j) + r1) * sp};
            const sf::Terrain t = m.terrain_at(p);
            if (t == sf::Terrain::Building || t == sf::Terrain::Water || t == sf::Terrain::Bridge) continue;
            float w[kLayers];
            splat_weights(m, p.x / cs, p.y / cs, w);
            const float green = w[kGrass], dry = w[kMeadow], fern = w[kForest] * 0.5f;
            const float total = green + dry + fern;
            if (r2 > total * 0.85f) continue;  // density follows the grass weight
            if (road_distance(m, p) < 0.6f) continue;
            bool by_house = false;
            for (const sf::Prop* pr : houses)
                by_house |= std::max(std::fabs(p.x - pr->x) - pr->sx * 0.5f, std::fabs(p.y - pr->y) - pr->sy * 0.5f) < 1.0f;
            if (by_house) continue;
            const float pick = r3 * total;
            const float kind = pick < green ? 0.0f : (pick < green + dry ? 1.0f : 2.0f);
            const float k = 0.7f + 0.6f * sf::hash_2d(i, j, kSplatSeed + 44);
            const float a = sf::hash_2d(i, j, kSplatSeed + 45) * sf::kTwoPi;
            const float c = std::cos(a) * k, sn = std::sin(a) * k;
            const float y = m.ground_height(p);
            const int ci = std::min(static_cast<int>(p.x / ck), cx - 1), cj = std::min(static_cast<int>(p.y / ck), cy - 1);
            auto& buf = chunks[static_cast<size_t>(cj) * cx + ci];
            for (float v : {c, 0.0f, sn, p.x, 0.0f, k, 0.0f, y, -sn, 0.0f, c, p.y, kind, sf::hash_2d(i, j, kSplatSeed + 46), 0.0f, 0.0f})
                buf.push_back(v);
        }
    }
    Array out;
    for (int j = 0; j < cy; ++j) {
        for (int i = 0; i < cx; ++i) {
            const auto& buf = chunks[static_cast<size_t>(j) * cx + i];
            if (buf.empty()) continue;
            PackedFloat32Array pf;
            pf.resize(static_cast<int64_t>(buf.size()));
            std::copy(buf.begin(), buf.end(), pf.ptrw());
            Array entry;
            entry.push_back(Vector2((static_cast<float>(i) + 0.5f) * ck, (static_cast<float>(j) + 0.5f) * ck));
            entry.push_back(pf);
            out.push_back(entry);
        }
    }
    return out;
}

PackedFloat32Array SimWorld::get_props() const {
    const sf::GameMap& m = game_.world().map();
    const auto& props = m.props();
    PackedFloat32Array out;
    out.resize(static_cast<int64_t>(props.size()) * 12);
    float* p = out.ptrw();
    for (size_t i = 0; i < props.size(); ++i) {
        const sf::Prop& pr = props[i];
        float g = pr.kind == sf::Prop::BridgeDeck ? sf::GameMap::kBridgeLevel - pr.sz : m.ground_height({pr.x, pr.y});
        if (pr.kind == sf::Prop::Building) {
            // Sit the building on the lowest corner so it never floats on slopes.
            float hw = pr.sx * 0.5f, hd = pr.sy * 0.5f;
            for (sf::Vec2 c : {sf::Vec2{-hw, -hd}, sf::Vec2{hw, -hd}, sf::Vec2{-hw, hd}, sf::Vec2{hw, hd}})
                g = std::min(g, m.ground_height(sf::Vec2{pr.x, pr.y} + c));
        }
        float* o = p + i * 12;
        o[0] = pr.kind; o[1] = pr.x; o[2] = g; o[3] = pr.y;
        o[4] = pr.sx; o[5] = pr.sz; o[6] = pr.sy; o[7] = pr.rot;
        o[8] = pr.style; o[9] = static_cast<float>(pr.seed); o[10] = static_cast<float>(pr.group); o[11] = pr.role;
    }
    return out;
}

double SimWorld::height_at(Vector2 p) const { return game_.world().map().surface_height(to_sf(p)); }

// ---------------------------------------------------------------- dynamic state

Ref<Image> SimWorld::get_fog_image() const {
    const sf::World& w = game_.world();
    const auto& vis = w.visibility(kPlayerTeam);
    PackedByteArray bytes;
    bytes.resize(static_cast<int64_t>(vis.size()));
    uint8_t* p = bytes.ptrw();
    static const uint8_t kLevels[3] = {0, 110, 255};
    for (size_t i = 0; i < vis.size(); ++i) p[i] = reveal_ ? 255 : kLevels[vis[i]];
    return Image::create_from_data(w.map().width(), w.map().height(), false, Image::FORMAT_R8, bytes);
}

Ref<Image> SimWorld::get_minimap_image() const {
    const sf::World& w = game_.world();
    const sf::GameMap& m = w.map();
    const int W = m.width(), H = m.height();
    const auto& vis = w.visibility(kPlayerTeam);
    PackedByteArray bytes;
    bytes.resize(static_cast<int64_t>(W) * H * 3);
    uint8_t* p = bytes.ptrw();
    static const float kFog[3] = {0.18f, 0.55f, 1.0f};
    for (int cy = 0; cy < H; ++cy) {
        for (int cx = 0; cx < W; ++cx) {
            int i = cy * W + cx;
            sf::Terrain t = m.terrain(cx, cy);
            Color c = t == sf::Terrain::Water ? Color(0.20f, 0.35f, 0.55f) : terrain_color(t);
            float f = reveal_ ? 1.0f : kFog[vis[static_cast<size_t>(i)]];
            p[i * 3 + 0] = static_cast<uint8_t>(c.r * f * 255.0f);
            p[i * 3 + 1] = static_cast<uint8_t>(c.g * f * 255.0f);
            p[i * 3 + 2] = static_cast<uint8_t>(c.b * f * 255.0f);
        }
    }
    auto dot = [&](float x, float y, int r, Color c) {
        int cx0 = m.cell_x(x), cy0 = m.cell_y(y);
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx) {
                int cx = cx0 + dx, cy = cy0 + dy;
                if (!m.in_bounds(cx, cy)) continue;
                int i = (cy * W + cx) * 3;
                p[i] = static_cast<uint8_t>(c.r * 255); p[i + 1] = static_cast<uint8_t>(c.g * 255); p[i + 2] = static_cast<uint8_t>(c.b * 255);
            }
    };
    for (const auto& cp : w.capture_points()) {
        Color c = cp.owner < 0 ? Color(0.95f, 0.95f, 0.95f) : kTeamColor[cp.owner].lightened(0.3f);
        dot(cp.pos.x, cp.pos.y, 2, c);
    }
    for (size_t s = 0; s < w.slot_count(); ++s) {
        if (!w.alive[s] || !visible_to_player(s)) continue;
        bool structure = sf::unit_def(static_cast<sf::UnitType>(w.type_of[s])).category == sf::Category::Structure;
        dot(w.x[s], w.y[s], structure ? 2 : 0, kTeamColor[w.team_of[s]].lightened(0.25f));
    }
    return Image::create_from_data(W, H, false, Image::FORMAT_RGB8, bytes);
}

PackedFloat32Array SimWorld::build_instance_buffer(int64_t unit_type, double alpha) const {
    const sf::World& w = game_.world();
    const sf::GameMap& m = w.map();
    PackedFloat32Array out;
    size_t count = 0;
    for (size_t s = 0; s < w.slot_count(); ++s)
        if (w.alive[s] && w.type_of[s] == unit_type && visible_to_player(s)) ++count;
    out.resize(static_cast<int64_t>(count) * 16);
    float* o = out.ptrw();
    for (size_t s = 0; s < w.slot_count(); ++s) {
        if (!w.alive[s] || w.type_of[s] != unit_type || !visible_to_player(s)) continue;
        sf::Vec2 p = interp_pos(s, alpha);
        float h = interp_heading(s, alpha);
        float c = std::cos(h), sn = std::sin(h);
        float y = m.surface_height(p);
        // Basis: X axis = facing (c, 0, s), Y = up, Z = X x Y = (-s, 0, c). Rows of the 3x4 matrix.
        o[0] = c;  o[1] = 0; o[2] = -sn; o[3] = p.x;
        o[4] = 0;  o[5] = 1; o[6] = 0;   o[7] = y;
        o[8] = sn; o[9] = 0; o[10] = c;  o[11] = p.y;
        Color col = kTeamColor[w.team_of[s]];
        o[12] = col.r; o[13] = col.g; o[14] = col.b; o[15] = 1.0f;
        o += 16;
    }
    return out;
}

PackedInt64Array SimWorld::get_unit_ids() const {
    const sf::World& w = game_.world();
    PackedInt64Array out;
    for (size_t s = 0; s < w.slot_count(); ++s)
        if (w.alive[s] && visible_to_player(s)) out.push_back(static_cast<int64_t>(w.id_of(s)));
    return out;
}

PackedFloat32Array SimWorld::get_unit_data(double alpha) const {
    const sf::World& w = game_.world();
    PackedFloat32Array out;
    for (size_t s = 0; s < w.slot_count(); ++s) {
        if (!w.alive[s] || !visible_to_player(s)) continue;
        sf::Vec2 p = interp_pos(s, alpha);
        const sf::UnitDef& d = sf::unit_def(static_cast<sf::UnitType>(w.type_of[s]));
        // flags: bit0 moving, bit1 has orders, bits2-3 stance (0 stand 1 crouch 2 prone),
        //        bits4-5 stance mode (0 auto 1 stand 2 crouch 3 prone)
        int flags = (w.moving[s] ? 1 : 0) | (w.aux_of(s).orders.empty() ? 0 : 2) | (w.stance[s] << 2) |
                    (static_cast<int>(w.aux_of(s).stance_mode) << 4);
        float vals[8] = {p.x, w.map().surface_height(p), p.y, interp_heading(s, alpha), static_cast<float>(w.integrity[s]) / static_cast<float>(d.hits_to_destroy),
                         static_cast<float>(w.team_of[s]), static_cast<float>(w.type_of[s]), static_cast<float>(flags)};
        for (float v : vals) out.push_back(v);
    }
    return out;
}

PackedVector2Array SimWorld::get_order_points(int64_t id) const {
    const sf::World& w = game_.world();
    PackedVector2Array out;
    int s = w.slot_of(static_cast<sf::UnitId>(id));
    if (s < 0 || w.team_of[s] != kPlayerTeam) return out;
    for (const sf::Order& o : w.aux_of(static_cast<size_t>(s)).orders) {
        sf::Vec2 p = o.point;
        if (o.type == sf::OrderType::AttackUnit) {
            int t = w.slot_of(o.target);
            if (t >= 0 && visible_to_player(static_cast<size_t>(t))) p = w.pos(static_cast<size_t>(t));
        }
        out.push_back(Vector2(p.x, p.y));
    }
    return out;
}

PackedFloat32Array SimWorld::take_shot_events() {
    sf::World& w = game_.world();
    const sf::GameMap& m = w.map();
    PackedFloat32Array out;
    for (const sf::ShotEvent& e : w.drain_shots()) {
        bool seen = reveal_ || w.cell_visible(kPlayerTeam, m.cell_x(e.from.x), m.cell_y(e.from.y)) ||
                    w.cell_visible(kPlayerTeam, m.cell_x(e.to.x), m.cell_y(e.to.y));
        if (!seen) continue;
        float to_h = e.cls == sf::WeaponClass::Howitzer ? 0.2f : 1.0f;
        float vals[8] = {e.from.x, m.surface_height(e.from) + muzzle_height(e.cls), e.from.y,
                         e.to.x,   m.surface_height(e.to) + to_h,                e.to.y,
                         static_cast<float>(e.cls), static_cast<float>(e.outcome)};
        for (float v : vals) out.push_back(v);
    }
    return out;
}

PackedFloat32Array SimWorld::take_death_events() {
    sf::World& w = game_.world();
    const sf::GameMap& m = w.map();
    PackedFloat32Array out;
    for (const sf::DeathEvent& e : w.drain_deaths()) {
        if (!reveal_ && e.team != kPlayerTeam && !w.cell_visible(kPlayerTeam, m.cell_x(e.pos.x), m.cell_y(e.pos.y))) continue;
        float vals[6] = {e.pos.x, m.surface_height(e.pos), e.pos.y, e.heading, static_cast<float>(e.type), static_cast<float>(e.team)};
        for (float v : vals) out.push_back(v);
    }
    return out;
}

PackedFloat32Array SimWorld::get_capture_points() const {
    const sf::World& w = game_.world();
    PackedFloat32Array out;
    for (const auto& cp : w.capture_points()) {
        float vals[6] = {cp.pos.x, w.map().surface_height(cp.pos), cp.pos.y, cp.radius, static_cast<float>(cp.owner), cp.progress};
        for (float v : vals) out.push_back(v);
    }
    return out;
}

Dictionary SimWorld::get_team_info(int64_t team) const {
    Dictionary d;
    if (team < 0 || team >= sf::kTeams) return d;
    const sf::TeamState& ts = game_.world().team(static_cast<int>(team));
    d["manpower"] = ts.manpower;
    d["fuel"] = ts.fuel;
    d["income_manpower"] = ts.income_manpower;
    d["income_fuel"] = ts.income_fuel;
    PackedInt32Array q;
    for (const auto& it : ts.queue) q.push_back(static_cast<int32_t>(it.type));
    d["queue"] = q;
    float progress = 0.0f;
    if (!ts.queue.empty()) {
        const sf::UnitDef& def = sf::unit_def(ts.queue.front().type);
        progress = 1.0f - ts.queue.front().remaining / def.build_time;
    }
    d["queue_progress"] = progress;
    d["hq_alive"] = game_.world().valid(ts.hq);
    d["hq_id"] = static_cast<int64_t>(ts.hq);
    d["rally"] = Vector2(ts.rally.x, ts.rally.y);
    return d;
}

Dictionary SimWorld::get_unit_type_info(int64_t unit_type) const {
    Dictionary d;
    if (!sf::unit_registry().valid(static_cast<int>(unit_type))) return d;
    const sf::UnitDef& u = sf::unit_def(static_cast<sf::UnitType>(unit_type));
    d["key"] = String(u.key.c_str());
    d["name"] = String(u.name.c_str());
    d["category"] = static_cast<int64_t>(u.category);
    d["cost_manpower"] = u.cost_manpower;
    d["cost_fuel"] = u.cost_fuel;
    d["build_time"] = u.build_time;
    d["buildable"] = u.buildable;
    d["hits_to_destroy"] = u.hits_to_destroy;
    d["armor_front"] = u.armor_front;
    d["armor_rear"] = u.armor_rear;
    d["penetration"] = u.weapon.penetration;
    d["dispersion"] = u.weapon.dispersion;
    d["range"] = u.weapon.range;
    d["sight"] = u.sight;
    d["speed"] = u.speed;
    d["radius"] = u.radius;
    return d;
}

int64_t SimWorld::pick_unit(Vector2 p, double radius, int64_t team_filter) const {
    return static_cast<int64_t>(game_.world().pick_unit(to_sf(p), static_cast<float>(radius), static_cast<int>(team_filter),
                                                        reveal_ ? -1 : kPlayerTeam));
}

// ---------------------------------------------------------------- skinned infantry

void SimWorld::sync_crowd(const Ref<CrowdAnimator>& anim_ref, double alpha, int64_t unit_type, double dt) {
    if (anim_ref.is_null()) return;
    using A = CrowdAnimator;
    CrowdAnimator& anim = *anim_ref.ptr();
    const sf::World& w = game_.world();
    const uint32_t default_parts = static_cast<uint32_t>(anim.get_default_parts());
    const float turn = std::min(1.0f, static_cast<float>(dt) * 10.0f);  // facing smoothing
    // Walk vs run: pick by real ground speed (authored speeds of the two clips).
    const float walk_speed = std::max(0.1f, anim.state_speed(A::ST_WALK));
    const float run_speed = anim.state_clip(A::ST_RUN) >= 0 ? std::max(walk_speed, anim.state_speed(A::ST_RUN)) : walk_speed;
    const float run_threshold = 0.5f * (walk_speed + run_speed);
    auto is_fire = [](int st) { return st == A::ST_FIRE || st == A::ST_CROUCH_FIRE || st == A::ST_PRONE_FIRE; };

    anim.begin_sync();
    for (size_t s = 0; s < w.slot_count(); ++s) {
        if (!w.alive[s] || !visible_to_player(s)) continue;
        if (w.type_of[s] != unit_type) continue;
        auto type = static_cast<sf::UnitType>(w.type_of[s]);
        const bool infantry = sf::unit_def(type).category == sf::Category::Infantry;
        const sf::UnitAux& a = w.aux_of(s);
        const auto stance = static_cast<sf::Stance>(w.stance[s]);
        const sf::UnitId id = w.id_of(s);
        bool created = false;
        A::Inst& in = anim.inst(anim.acquire_keyed(static_cast<int64_t>(id), created));
        sf::Vec2 p = interp_pos(s, alpha);
        in.y = w.map().surface_height(p);
        in.scale = infantry ? 1.35f : 1.0f;  // readability scale for infantry

        if (created) {
            // Fixed loadout for this unit type (its data file's visual.parts) and a subtle
            // per-unit cloth tint / wear, derived from the id so it never changes.
            uint32_t h = sf::hash_u32(static_cast<uint32_t>(id) * 2654435761u ^ static_cast<uint32_t>(id >> 32));
            uint32_t tint = h & 15u, wear = (h >> 4) % 10u;
            in.variant = default_parts | (tint << 8) | (wear << 12) | (static_cast<uint32_t>(w.team_of[s] & 1) << 19);
            in.last_cooldown = w.cooldown[s];
            in.heading = interp_heading(s, alpha);
            in.last_x = p.x;
            in.last_z = p.y;
            anim.enter_state(in, A::ST_IDLE, 0.0f, 1.0f);
            in.t = static_cast<float>(h % 997u) * 0.003f;  // desynced idle
        }

        // Actual ground velocity of the drawn unit (includes terrain slow-downs and pushes).
        const float vx = p.x - in.last_x, vz = p.y - in.last_z;
        const float ground_speed = dt > 0.0 ? std::sqrt(vx * vx + vz * vz) / static_cast<float>(dt) : 0.0f;
        in.last_x = p.x;
        in.last_z = p.y;
        in.x = p.x;
        in.z = p.y;

        // Facing: infantry walk where they are going (never sideways); otherwise the sim heading
        // (turns towards targets). Smoothed so separation jitter doesn't twitch the body.
        const bool walking = w.moving[s] && ground_speed > 0.3f;
        const float want = (walking && infantry) ? std::atan2(vz, vx) : interp_heading(s, alpha);
        in.heading += sf::wrap_angle(want - in.heading) * turn;

        // ---- logical animation state from simulation state ----
        const bool just_fired = w.cooldown[s] > in.last_cooldown + 0.05f;
        in.last_cooldown = w.cooldown[s];
        const bool has_target = w.valid(a.fire_target);
        const int stand_st[3] = {A::ST_IDLE, A::ST_CROUCH_IDLE, A::ST_PRONE_IDLE};
        const int fire_st[3] = {A::ST_FIRE, A::ST_CROUCH_FIRE, A::ST_PRONE_FIRE};
        const int si = static_cast<int>(stance);
        if (a.stance_timer > 0.0f) {
            // Stance transition: play the enter/exit clip stretched to the sim's transition time.
            const bool down = static_cast<int>(a.stance_to) > static_cast<int>(a.stance_from);
            const sf::Stance key = down ? a.stance_to : a.stance_from;
            int st = key == sf::Stance::Crouch ? (down ? A::ST_CROUCH_ENTER : A::ST_CROUCH_EXIT)
                                               : (down ? A::ST_PRONE_ENTER : A::ST_PRONE_EXIT);
            if (anim.state_clip(st) < 0) st = stand_st[static_cast<int>(a.stance_to)];  // no clip: crossfade
            const float dur = anim.clip_duration(anim.state_clip(st));
            const bool transition_clip = st != stand_st[static_cast<int>(a.stance_to)];
            anim.enter_state(in, st, 0.15f, transition_clip && dur > 0.0f ? dur / std::max(0.05f, a.stance_total) : 1.0f);
        } else if (walking) {
            const int st = ground_speed >= run_threshold && anim.state_clip(A::ST_RUN) >= 0 ? A::ST_RUN : A::ST_WALK;
            const float ref = st == A::ST_RUN ? run_speed : walk_speed;
            anim.enter_state(in, st, 0.2f, std::clamp(ground_speed / ref, 0.4f, 1.8f));
        } else if (just_fired) {
            in.lstate = -1;  // force a restart of the fire clip
            anim.enter_state(in, anim.state_clip(fire_st[si]) >= 0 ? fire_st[si] : A::ST_FIRE, 0.06f, 1.0f);
        } else if (is_fire(in.lstate) && !anim.clip_done(in)) {
            // let the shot (bolt cycling etc.) finish
        } else if (has_target && !a.weapon_ready && stance == sf::Stance::Stand && anim.state_clip(A::ST_READY) >= 0) {
            anim.enter_state(in, A::ST_READY, 0.15f, 1.0f);
        } else if (has_target) {
            // Aiming between shots. Standing: aim clip (fallback: hold the fire clip).
            if (stance == sf::Stance::Stand) {
                if (anim.state_clip(A::ST_AIM) >= 0) anim.enter_state(in, A::ST_AIM, 0.2f, 1.0f);
                else if (!is_fire(in.lstate)) anim.enter_state(in, A::ST_FIRE, 0.2f, 1.0f);
            } else {
                anim.enter_state(in, stand_st[si], 0.2f, 1.0f);
            }
        } else if (stance == sf::Stance::Stand && anim.state_clip(A::ST_STOW) >= 0 &&
                   (in.lstate == A::ST_AIM || is_fire(in.lstate) || in.lstate == A::ST_READY ||
                    (in.lstate == A::ST_STOW && !anim.clip_done(in)))) {
            anim.enter_state(in, A::ST_STOW, 0.2f, 1.0f);  // put the weapon away, then idle
        } else {
            anim.enter_state(in, stand_st[si] , 0.3f, 1.0f);
            if (anim.state_clip(stand_st[si]) < 0) anim.enter_state(in, A::ST_IDLE, 0.3f, 1.0f);
        }

        // Which death to play if the unit is killed before the next sync.
        if (stance == sf::Stance::Prone) in.death_clip = anim.state_clip(A::ST_DEATH_PRONE);  // -1: keep prone pose
        else if (!a.weapon_ready && anim.state_clip(A::ST_DEATH_UNARMED) >= 0) in.death_clip = anim.state_clip(A::ST_DEATH_UNARMED);
        else in.death_clip = anim.state_clip(A::ST_DEATH);
    }
    anim.end_sync([&w](int64_t key) { return !w.valid(static_cast<sf::UnitId>(key)); }, 45.0f);
}

// ---------------------------------------------------------------- commands

void SimWorld::group_cmd(sf::CommandType t, const PackedInt64Array& ids, Vector2 p, bool queue) {
    sf::Command c;
    c.type = t;
    c.team = kPlayerTeam;
    c.point = to_sf(p);
    c.queue = queue;
    c.units.reserve(static_cast<size_t>(ids.size()));
    for (int64_t i = 0; i < ids.size(); ++i) c.units.push_back(static_cast<sf::UnitId>(ids[i]));
    game_.world().submit(std::move(c));
}

void SimWorld::cmd_attack_unit(const PackedInt64Array& ids, int64_t target, bool queue) {
    sf::Command c;
    c.type = sf::CommandType::AttackUnit;
    c.team = kPlayerTeam;
    c.target = static_cast<sf::UnitId>(target);
    c.queue = queue;
    for (int64_t i = 0; i < ids.size(); ++i) c.units.push_back(static_cast<sf::UnitId>(ids[i]));
    game_.world().submit(std::move(c));
}

void SimWorld::cmd_set_stance(const PackedInt64Array& ids, int64_t mode) {
    sf::Command c;
    c.type = sf::CommandType::SetStance;
    c.team = kPlayerTeam;
    c.stance = static_cast<sf::StanceMode>(std::clamp<int64_t>(mode, 0, 3));
    for (int64_t i = 0; i < ids.size(); ++i) c.units.push_back(static_cast<sf::UnitId>(ids[i]));
    game_.world().submit(std::move(c));
}

void SimWorld::cmd_produce(int64_t unit_type) {
    if (!sf::unit_registry().valid(static_cast<int>(unit_type))) return;
    sf::Command c;
    c.type = sf::CommandType::Produce;
    c.team = kPlayerTeam;
    c.produce = static_cast<sf::UnitType>(unit_type);
    game_.world().submit(std::move(c));
}

void SimWorld::cmd_cancel_produce() {
    sf::Command c;
    c.type = sf::CommandType::CancelProduce;
    c.team = kPlayerTeam;
    game_.world().submit(std::move(c));
}

void SimWorld::cmd_set_rally(Vector2 p) {
    sf::Command c;
    c.type = sf::CommandType::SetRally;
    c.team = kPlayerTeam;
    c.point = to_sf(p);
    game_.world().submit(std::move(c));
}

// ---------------------------------------------------------------- bindings

void SimWorld::_bind_methods() {
    ClassDB::bind_method(D_METHOD("new_game", "seed", "ai_opponent", "default_roster"), &SimWorld::new_game, DEFVAL(true), DEFVAL(true));
    ClassDB::bind_method(D_METHOD("set_team_ai", "team", "enabled"), &SimWorld::set_team_ai);
    ClassDB::bind_method(D_METHOD("set_team_resources", "team", "manpower", "fuel"), &SimWorld::set_team_resources);
    ClassDB::bind_method(D_METHOD("get_hq_frame", "team"), &SimWorld::get_hq_frame);
    ClassDB::bind_method(D_METHOD("unit_type_from_name", "name"), &SimWorld::unit_type_from_name);
    ClassDB::bind_method(D_METHOD("spawn_group", "team", "unit_type", "count", "center", "facing", "per_row", "spacing"),
                         &SimWorld::spawn_group, DEFVAL(5), DEFVAL(3.0));
    ClassDB::bind_method(D_METHOD("finish_setup"), &SimWorld::finish_setup);
    ClassDB::bind_method(D_METHOD("advance", "delta"), &SimWorld::advance);
    ClassDB::bind_method(D_METHOD("get_alpha"), &SimWorld::get_alpha);
    ClassDB::bind_method(D_METHOD("set_paused", "paused"), &SimWorld::set_paused);
    ClassDB::bind_method(D_METHOD("is_paused"), &SimWorld::is_paused);
    ClassDB::bind_method(D_METHOD("set_time_scale", "scale"), &SimWorld::set_time_scale);
    ClassDB::bind_method(D_METHOD("get_time_scale"), &SimWorld::get_time_scale);
    ClassDB::bind_method(D_METHOD("get_tick"), &SimWorld::get_tick);
    ClassDB::bind_method(D_METHOD("get_game_time"), &SimWorld::get_game_time);
    ClassDB::bind_method(D_METHOD("get_winner"), &SimWorld::get_winner);
    ClassDB::bind_method(D_METHOD("get_alive_count"), &SimWorld::get_alive_count);
    ClassDB::bind_method(D_METHOD("get_last_tick_ms"), &SimWorld::get_last_tick_ms);
    ClassDB::bind_method(D_METHOD("set_reveal_map", "reveal"), &SimWorld::set_reveal_map);
    ClassDB::bind_method(D_METHOD("get_reveal_map"), &SimWorld::get_reveal_map);

    ClassDB::bind_method(D_METHOD("get_map_info"), &SimWorld::get_map_info);
    ClassDB::bind_method(D_METHOD("set_map", "spec"), &SimWorld::set_map);
    ClassDB::bind_method(D_METHOD("reset_map"), &SimWorld::reset_map);
    ClassDB::bind_method(D_METHOD("validate_map"), &SimWorld::validate_map);
    ClassDB::bind_method(D_METHOD("build_terrain_mesh"), &SimWorld::build_terrain_mesh);
    ClassDB::bind_method(D_METHOD("get_terrain_image"), &SimWorld::get_terrain_image);
    ClassDB::bind_method(D_METHOD("get_splat_images", "px_per_cell"), &SimWorld::get_splat_images, DEFVAL(4));
    ClassDB::bind_method(D_METHOD("get_road_image", "px_per_cell"), &SimWorld::get_road_image, DEFVAL(8));
    ClassDB::bind_method(D_METHOD("get_bridges"), &SimWorld::get_bridges);
    ClassDB::bind_method(D_METHOD("get_clutter_chunks", "spacing_m", "chunk_m"), &SimWorld::get_clutter_chunks, DEFVAL(0.9), DEFVAL(32.0));
    ClassDB::bind_method(D_METHOD("get_props"), &SimWorld::get_props);
    ClassDB::bind_method(D_METHOD("height_at", "pos"), &SimWorld::height_at);

    ClassDB::bind_method(D_METHOD("get_fog_image"), &SimWorld::get_fog_image);
    ClassDB::bind_method(D_METHOD("get_minimap_image"), &SimWorld::get_minimap_image);
    ClassDB::bind_method(D_METHOD("build_instance_buffer", "unit_type", "alpha"), &SimWorld::build_instance_buffer);
    ClassDB::bind_method(D_METHOD("get_unit_ids"), &SimWorld::get_unit_ids);
    ClassDB::bind_method(D_METHOD("get_unit_data", "alpha"), &SimWorld::get_unit_data);
    ClassDB::bind_method(D_METHOD("get_order_points", "id"), &SimWorld::get_order_points);
    ClassDB::bind_method(D_METHOD("take_shot_events"), &SimWorld::take_shot_events);
    ClassDB::bind_method(D_METHOD("take_death_events"), &SimWorld::take_death_events);
    ClassDB::bind_method(D_METHOD("get_capture_points"), &SimWorld::get_capture_points);
    ClassDB::bind_method(D_METHOD("get_team_info", "team"), &SimWorld::get_team_info);
    ClassDB::bind_method(D_METHOD("get_unit_type_info", "unit_type"), &SimWorld::get_unit_type_info);
    ClassDB::bind_method(D_METHOD("get_unit_type_count"), &SimWorld::get_unit_type_count);
    ClassDB::bind_method(D_METHOD("pick_unit", "pos", "radius", "team_filter"), &SimWorld::pick_unit);
    ClassDB::bind_method(D_METHOD("sync_crowd", "animator", "alpha", "unit_type", "dt"), &SimWorld::sync_crowd, DEFVAL(1.0 / 60.0));
    ClassDB::bind_method(D_METHOD("clear_unit_types"), &SimWorld::clear_unit_types);
    ClassDB::bind_method(D_METHOD("reset_unit_types_to_builtin"), &SimWorld::reset_unit_types_to_builtin);
    ClassDB::bind_method(D_METHOD("register_unit_type", "key", "definition"), &SimWorld::register_unit_type);
    ClassDB::bind_method(D_METHOD("set_team_faction", "team", "faction_key", "faction"), &SimWorld::set_team_faction);
    ClassDB::bind_method(D_METHOD("get_team_roster", "team"), &SimWorld::get_team_roster);

    ClassDB::bind_method(D_METHOD("cmd_move", "ids", "pos", "queue"), &SimWorld::cmd_move);
    ClassDB::bind_method(D_METHOD("cmd_attack_move", "ids", "pos", "queue"), &SimWorld::cmd_attack_move);
    ClassDB::bind_method(D_METHOD("cmd_patrol", "ids", "pos", "queue"), &SimWorld::cmd_patrol);
    ClassDB::bind_method(D_METHOD("cmd_attack_unit", "ids", "target", "queue"), &SimWorld::cmd_attack_unit);
    ClassDB::bind_method(D_METHOD("cmd_stop", "ids"), &SimWorld::cmd_stop);
    ClassDB::bind_method(D_METHOD("cmd_hold", "ids"), &SimWorld::cmd_hold);
    ClassDB::bind_method(D_METHOD("cmd_produce", "unit_type"), &SimWorld::cmd_produce);
    ClassDB::bind_method(D_METHOD("cmd_set_stance", "ids", "mode"), &SimWorld::cmd_set_stance);
    ClassDB::bind_method(D_METHOD("cmd_cancel_produce"), &SimWorld::cmd_cancel_produce);
    ClassDB::bind_method(D_METHOD("cmd_set_rally", "pos"), &SimWorld::cmd_set_rally);
}

}  // namespace godot
