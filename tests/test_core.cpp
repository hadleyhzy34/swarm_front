// Minimal dependency-free test runner for the simulation core.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "sf/body_env.h"
#include "sf/env.h"
#include "sf/game.h"
#include "sf/json.h"
#include "sf/obs.h"
#include "sf/unit_loader.h"

using namespace sf;

namespace {
struct TestCase { std::string name; std::function<void()> fn; };
std::vector<TestCase>& registry() { static std::vector<TestCase> r; return r; }
int g_failures = 0;
struct Registrar { Registrar(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); } };

#define TEST(name) static void name(); static Registrar reg_##name(#name, name); static void name()
#define CHECK(cond) do { if (!(cond)) { std::printf("    FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_failures; } } while (0)

size_t find_unit(const World& w, int team, UnitType type, size_t nth = 0) {
    for (size_t s = 0; s < w.slot_count(); ++s)
        if (w.alive[s] && w.team_of[s] == team && w.type_of[s] == static_cast<uint8_t>(type) && nth-- == 0) return s;
    return SIZE_MAX;
}

Command make_cmd(CommandType t, int team, std::vector<UnitId> ids, Vec2 p) {
    Command c;
    c.type = t;
    c.team = static_cast<uint8_t>(team);
    c.units = std::move(ids);
    c.point = p;
    return c;
}
}  // namespace

TEST(map_has_sites_bridges_and_connectivity) {
    GameMap m;
    m.generate(1234);
    CHECK(m.capture_sites().size() == 3);
    int bridges = 0, water = 0;
    for (Terrain t : m.terrain_grid()) { bridges += t == Terrain::Bridge; water += t == Terrain::Water; }
    CHECK(bridges > 0);
    CHECK(water > 0);
    Pathfinder pf;
    pf.bind(&m);
    std::vector<Vec2> path;
    for (MoveClass mc : {MoveClass::Foot, MoveClass::Vehicle}) {
        CHECK(pf.find_path(m.hq_site(0) + Vec2{0, -14}, m.hq_site(1) + Vec2{0, 14}, mc, path));
        CHECK(!path.empty());
    }
}

TEST(road_segments_match_road_cells) {
    // The client draws roads from roads(); they must cover exactly the cells the sim treats as road.
    GameMap m;
    m.generate(42);
    CHECK(!m.roads().empty());
    auto seg_dist = [](Vec2 p, const RoadSegment& r) {
        Vec2 ab = r.b - r.a, ap = p - r.a;
        float t = clamp((ap.x * ab.x + ap.y * ab.y) / std::max(ab.length_sq(), 1e-6f), 0.0f, 1.0f);
        return dist(p, r.a + ab * t);
    };
    for (int cy = 0; cy < m.height(); ++cy) {
        for (int cx = 0; cx < m.width(); ++cx) {
            Terrain t = m.terrain(cx, cy);
            float best = 1e30f;
            for (const RoadSegment& r : m.roads()) best = std::min(best, seg_dist(m.cell_center(cx, cy), r) - r.half_width);
            if (t == Terrain::Road || t == Terrain::Bridge) CHECK(best <= 0.0f);
            else if (t != Terrain::Building) CHECK(best > -m.cell_size() * 0.5f);  // nothing else lies inside a road
        }
    }
}

TEST(path_crosses_river_only_via_passable_cells) {
    GameMap m;
    m.generate(7);
    Pathfinder pf;
    pf.bind(&m);
    std::vector<Vec2> path;
    Vec2 a{60.0f, m.world_h() * 0.5f + 40.0f}, b{60.0f, m.world_h() * 0.5f - 40.0f};
    a = m.nearest_passable(a, MoveClass::Vehicle);
    b = m.nearest_passable(b, MoveClass::Vehicle);
    CHECK(pf.find_path(a, b, MoveClass::Vehicle, path));
    Vec2 prev = a;
    for (Vec2 p : path) {
        CHECK(m.line_passable(prev, p, MoveClass::Vehicle));
        prev = p;
    }
}

TEST(simulation_is_deterministic) {
    auto run = [](uint32_t seed) {
        World w;
        w.new_game(seed);
        ScriptedOpponent a(0), b(1);
        for (int i = 0; i < 20 * 90; ++i) { a.update(w); b.update(w); w.tick(); }
        return w.state_hash();
    };
    uint64_t h1 = run(42), h2 = run(42), h3 = run(43);
    CHECK(h1 == h2);
    CHECK(h1 != h3);
}

TEST(move_order_reaches_destination) {
    World w;
    w.new_game(5);
    size_t s = find_unit(w, 0, UnitType::Rifleman);
    CHECK(s != SIZE_MAX);
    Vec2 goal = w.map().nearest_passable(w.pos(s) + Vec2{-30.0f, -20.0f}, MoveClass::Foot);
    w.submit(make_cmd(CommandType::Move, 0, {w.id_of(s)}, goal));
    for (int i = 0; i < 20 * 25; ++i) w.tick();
    CHECK(dist(w.pos(s), goal) < 3.0f);
    CHECK(w.aux_of(s).orders.empty());
}

TEST(tank_beats_riflemen_and_deaths_are_reported) {
    World w;
    w.new_game(9);
    size_t r = find_unit(w, 0, UnitType::Rifleman);
    Vec2 p = w.pos(r);
    w.spawn(UnitType::HeavyTank, 1, w.map().nearest_passable(p + Vec2{0.0f, -25.0f}, MoveClass::Vehicle), kPi * 0.5f);
    size_t deaths = 0;
    for (int i = 0; i < 20 * 40; ++i) { w.tick(); deaths += w.drain_deaths().size(); }
    CHECK(deaths > 0);
}

TEST(visibility_starts_local) {
    World w;
    w.new_game(3);
    const GameMap& m = w.map();
    Vec2 own = m.hq_site(0), enemy = m.hq_site(1);
    CHECK(w.cell_visible(0, m.cell_x(own.x), m.cell_y(own.y) - 4));
    CHECK(!w.cell_visible(0, m.cell_x(enemy.x), m.cell_y(enemy.y)));
    CHECK(w.visibility(0)[m.idx(m.cell_x(enemy.x), m.cell_y(enemy.y))] == 0);
}

TEST(capture_point_flips_to_occupier) {
    World w;
    w.new_game(11);
    const auto& caps = w.capture_points();
    // Nearest point to team 0's HQ.
    size_t best = 0;
    for (size_t i = 1; i < caps.size(); ++i)
        if (dist(caps[i].pos, w.map().hq_site(0)) < dist(caps[best].pos, w.map().hq_site(0))) best = i;
    std::vector<UnitId> ids;
    for (size_t s = 0; s < w.slot_count(); ++s)
        if (w.alive[s] && w.team_of[s] == 0 && w.type_of[s] == static_cast<uint8_t>(UnitType::Rifleman)) ids.push_back(w.id_of(s));
    w.submit(make_cmd(CommandType::Move, 0, ids, caps[best].pos));
    for (int i = 0; i < 20 * 90; ++i) w.tick();
    CHECK(w.capture_points()[best].owner == 0);
}

TEST(production_spawns_units) {
    World w;
    w.new_game(2);
    size_t before = w.alive_count();
    Command c;
    c.type = CommandType::Produce;
    c.team = 0;
    c.produce = UnitType::Rifleman;
    w.submit(c);
    for (int i = 0; i < 20 * 6; ++i) w.tick();
    CHECK(w.alive_count() == before + 1);
}

// Empirical hit rate of a stationary rifleman against a stationary rifleman in the open.
TEST(rifle_hit_rate_matches_dispersion_model) {
    // Analytic expectation at 25 m with dispersion 0.035 rad (sigma = 0.875 m):
    // P(|lateral| < 0.5 m radius) * P(|vertical| < 0.85 m half-height) = 0.43 * 0.67 = 0.29
    int kills = 0, trials = 0;
    for (int i = 0; i < 600 && trials < 300; ++i) {
        World d;
        d.new_game(static_cast<uint32_t>(1000 + i));
        const GameMap& m = d.map();
        Vec2 a = m.nearest_passable(m.hq_site(0) + Vec2{-40.0f, -30.0f}, MoveClass::Foot);
        Vec2 b = a + Vec2{0.0f, -25.0f};
        bool open = true;  // only count duels in the open (no trees/buildings on or behind the line)
        for (float t = -1.0f; t <= 40.0f; t += 0.5f) {
            Terrain tt = m.terrain_at(a + Vec2{0.0f, -t});
            if (tt == Terrain::Forest || tt == Terrain::Building || tt == Terrain::Water) { open = false; break; }
        }
        if (!open) continue;
        UnitId shooter = d.spawn(UnitType::Rifleman, 0, a, -kPi * 0.5f);
        UnitId target = d.spawn(UnitType::Rifleman, 1, b, kPi * 0.5f);
        Command c;
        c.type = CommandType::AttackUnit;
        c.team = 0;
        c.units = {shooter};
        c.target = target;
        d.submit(c);
        bool done = false;
        for (int k = 0; k < 3 * kTickRate && !done; ++k) {
            d.tick();
            for (auto& s : d.drain_shots()) {
                if (dist(s.from, a) < 1.0f) { kills += s.outcome == ShotOutcome::Kill; ++trials; done = true; break; }
            }
        }
    }
    float rate = trials ? static_cast<float>(kills) / static_cast<float>(trials) : 0.0f;
    std::printf("    rifle first-shot kill rate at 25 m in the open: %.2f over %d duels (model: 0.29)\n", rate, trials);
    CHECK(trials >= 100);
    CHECK(rate > 0.20f && rate < 0.38f);
}

TEST(small_arms_never_penetrate_tank_armour) {
    World w;
    w.new_game(4);
    Vec2 p = w.map().nearest_passable(w.map().hq_site(0) + Vec2{-40.0f, -30.0f}, MoveClass::Vehicle);
    w.spawn(UnitType::MediumTank, 1, p, 0.0f);
    for (int i = 0; i < 6; ++i)
        w.spawn(UnitType::MachineGunner, 0, w.map().nearest_passable(p + Vec2{-20.0f + 3.0f * i, 18.0f}, MoveClass::Foot), 0.0f);
    int deflected = 0;
    bool tank_died_to_mg = false;
    for (int i = 0; i < 20 * 10; ++i) {
        w.tick();
        for (auto& s : w.drain_shots()) {
            if (s.cls == WeaponClass::MachineGun) {
                deflected += s.outcome == ShotOutcome::Deflected;
                tank_died_to_mg |= s.outcome == ShotOutcome::Kill && dist(s.to, p) < 4.0f;
            }
        }
    }
    CHECK(deflected > 0);
    CHECK(!tank_died_to_mg);
}

TEST(registry_adds_data_driven_type_usable_by_any_team) {
    UnitDef sniper = unit_def(UnitType::Rifleman);
    sniper.key = "test_sniper";
    sniper.name = "Test Sniper";
    sniper.weapon.range = 70.0f;
    sniper.weapon.dispersion = 0.006f;
    int id = unit_registry().add(sniper);
    CHECK(id >= 7);
    CHECK(unit_registry().find("test_sniper") == id);
    CHECK(unit_registry().find("Test Sniper") == id);
    World w;
    w.new_game(3);
    for (int team = 0; team < kTeams; ++team) {
        UnitId u = w.spawn(static_cast<UnitType>(id), team, w.map().hq_site(team) + w.hq_forward(team) * 20.0f, 0.0f);
        CHECK(w.valid(u));
        CHECK(unit_def(static_cast<UnitType>(w.type_of[w.slot_of(u)])).weapon.range == 70.0f);
    }
    unit_registry().reset_to_builtin();  // leave the registry as other tests expect
}

TEST(faction_roster_limits_production) {
    World w;
    FactionDef f;
    f.key = "tanks_only";
    f.roster = {UnitType::MediumTank};
    w.set_faction(0, f);
    w.new_game(2);
    CHECK(w.can_produce(0, UnitType::MediumTank));
    CHECK(!w.can_produce(0, UnitType::Rifleman));
    CHECK(w.can_produce(1, UnitType::Rifleman));  // team 1 has no faction: everything buildable
    size_t before = w.alive_count();
    Command c;
    c.type = CommandType::Produce;
    c.team = 0;
    c.produce = UnitType::Rifleman;
    w.submit(c);
    for (int i = 0; i < 20 * 6; ++i) w.tick();
    CHECK(w.alive_count() == before);  // rejected: not in roster
}

namespace {
UnitType register_stance_rifleman() {
    UnitDef d = unit_def(UnitType::Rifleman);
    d.key = "test_stance_rifleman";
    d.fire_on_move = false;
    d.ready_time = 0.5f;
    d.crouch = {true, 0.62f, 0.8f, 0.7f, 1.0f, 0.95f, 0.9f};
    d.prone = {true, 0.30f, 0.6f, 0.4f, 0.85f, 2.0f, 1.85f};
    return static_cast<UnitType>(unit_registry().add(d));
}
}  // namespace

TEST(auto_stance_goes_prone_under_fire_and_stands_to_move) {
    UnitType t = register_stance_rifleman();
    World w;
    w.new_game(31);
    Vec2 a = w.map().nearest_passable(w.map().hq_site(0) + Vec2{-40.0f, -30.0f}, MoveClass::Foot);
    UnitId me = w.spawn(t, 0, a, -kPi * 0.5f);
    UnitId enemy = w.spawn(UnitType::Rifleman, 1, a + Vec2{0.0f, -28.0f}, kPi * 0.5f);
    int s = w.slot_of(me);
    bool went_prone = false;
    for (int i = 0; i < 20 * 8 && w.valid(me); ++i) {
        w.tick();
        went_prone |= w.stance[static_cast<size_t>(s)] == static_cast<uint8_t>(Stance::Prone);
    }
    CHECK(went_prone || !w.valid(me));
    if (w.valid(me) && w.valid(enemy)) {
        // An explicit move order makes it get up (exit time) before walking.
        Command c;
        c.type = CommandType::Move;
        c.team = 0;
        c.units = {me};
        c.point = a + Vec2{25.0f, 0.0f};
        w.submit(c);
        for (int i = 0; i < 20 * 5; ++i) w.tick();
        if (w.valid(me)) CHECK(w.stance[static_cast<size_t>(w.slot_of(me))] == static_cast<uint8_t>(Stance::Stand));
    }
    unit_registry().reset_to_builtin();
}

TEST(prone_targets_are_harder_to_hit) {
    UnitType t = register_stance_rifleman();
    auto kill_rate = [&](StanceMode mode) {
        int kills = 0, shots = 0;
        for (int i = 0; i < 160; ++i) {
            World d;
            d.new_game(static_cast<uint32_t>(2000 + i));
            Vec2 a = d.map().nearest_passable(d.map().hq_site(0) + Vec2{-40.0f, -30.0f}, MoveClass::Foot);
            UnitId target = d.spawn(t, 1, a + Vec2{0.0f, -25.0f}, kPi * 0.5f);
            Command st;
            st.type = CommandType::SetStance;
            st.team = 1;
            st.units = {target};
            st.stance = mode;
            d.submit(st);
            for (int k = 0; k < 20 * 3; ++k) d.tick();  // let it settle into the stance
            UnitId shooter = d.spawn(UnitType::Rifleman, 0, a, -kPi * 0.5f);
            Command c;
            c.type = CommandType::AttackUnit;
            c.team = 0;
            c.units = {shooter};
            c.target = target;
            d.submit(c);
            d.drain_shots();
            for (int k = 0; k < 20 * 3; ++k) {
                d.tick();
                bool done = false;
                for (auto& sh : d.drain_shots())
                    if (dist(sh.from, a) < 1.0f) { ++shots; kills += sh.outcome == ShotOutcome::Kill; done = true; break; }
                if (done) break;
            }
        }
        return shots ? static_cast<float>(kills) / shots : 0.0f;
    };
    float stand = kill_rate(StanceMode::Stand), prone = kill_rate(StanceMode::Prone);
    std::printf("    first-shot kill rate at 25 m: standing %.2f, prone %.2f\n", stand, prone);
    CHECK(prone < stand * 0.75f);
    unit_registry().reset_to_builtin();
}

TEST(pick_unit_with_revealed_map_does_not_read_out_of_bounds) {
    World w;
    w.new_game(8);
    Vec2 enemy_hq = w.map().hq_site(1);
    // Viewer -1 = revealed map / observer: must see the enemy HQ without touching fog arrays.
    CHECK(w.pick_unit(enemy_hq, 6.0f, 1, -1) != kNoUnit);
    CHECK(w.pick_unit(enemy_hq, 6.0f, -1, -1) != kNoUnit);
    CHECK(w.pick_unit(Vec2{-50.0f, 9999.0f}, 2.0f, -1, -1) == kNoUnit);  // off-map click
    size_t s = static_cast<size_t>(w.slot_of(w.team(1).hq));
    CHECK(w.unit_visible_to(s, -1));
    CHECK(w.cell_visible(-1, 10, 10));
}

// ---------------------------------------------------------------- maps (docs/02_tutorials/02_MAPS.md)

namespace {
int count_terrain(const GameMap& m, Terrain t) {
    int n = 0;
    for (Terrain c : m.terrain_grid()) n += c == t;
    return n;
}
int buildings_with_style(const GameMap& m, const std::string& style, Vec2 c = {0, 0}, float r = 1e9f) {
    int n = 0;
    for (const Prop& p : m.props())
        n += p.kind == Prop::Building && m.styles()[p.style] == style && dist(Vec2{p.x, p.y}, c) <= r;
    return n;
}
void print_problems(const std::vector<std::string>& v, const char* what, uint32_t seed) {
    for (const auto& s : v) std::printf("    %s seed %u: %s\n", what, seed, s.c_str());
}
}  // namespace

TEST(default_map_is_valid) {
    GameMap m;
    m.generate(1944);
    auto problems = validate_map(m);
    print_problems(problems, "river_crossing", 1944);
    CHECK(problems.empty());
    CHECK(buildings_with_style(m, "church") == 2);  // nave + tower
    CHECK(m.capture_sites().size() == 3);
}

TEST(custom_spec_places_every_feature) {
    MapSpec s;
    s.name = "test";
    s.field_cover = 0.0f;
    s.forest_cover = 0.0f;
    MapSpec::River river;
    river.points = {{-10, 100}, {330, 100}};
    river.width = 12;
    s.rivers.push_back(river);
    MapSpec::Road road;
    road.points = {{151, 10}, {151, 310}};
    road.bridge = 2;
    s.roads.push_back(road);
    MapSpec::Area lake;
    lake.kind = MapSpec::Area::Lake;
    lake.center = {250, 250};
    lake.radius = 12;
    lake.edge_noise = 0;
    MapSpec::Area wood;
    wood.kind = MapSpec::Area::Forest;
    wood.center = {60, 40};
    wood.radius = 22;
    wood.style = "conifer";
    wood.edge_noise = 0;
    MapSpec::Area field;
    field.kind = MapSpec::Area::Field;
    field.polygon = {{200, 140}, {300, 140}, {300, 200}, {200, 200}};
    field.edge_noise = 0;
    s.areas = {lake, wood, field};
    MapSpec::Building church;
    church.center = {100, 200};
    church.size = {10, 14};
    church.height = 9;
    church.style = "church";
    s.buildings.push_back(church);
    MapSpec::Village v;
    v.center = {60, 260};
    v.radius = 34;
    v.houses = 6;
    v.style = "test_style";
    s.villages.push_back(v);
    s.hq = {Vec2{180, 300}, Vec2{180, 20}};
    s.capture_points = {{151, 160}};

    GameMap m;
    m.build(s, 3);
    CHECK(m.name() == "test");
    CHECK(m.terrain_at({40, 100}) == Terrain::Water);
    CHECK(m.terrain_at({151, 100}) == Terrain::Bridge);
    CHECK(m.terrain_at({151, 160}) == Terrain::Road);
    CHECK(m.roads().size() == 1 && m.roads()[0].bridge == 2);
    CHECK(m.terrain_at({250, 250}) == Terrain::Water);
    CHECK(m.terrain_at({60, 40}) == Terrain::Forest);
    CHECK(m.terrain_at({250, 170}) == Terrain::Field);
    CHECK(m.terrain_at({100, 200}) == Terrain::Building);
    CHECK(buildings_with_style(m, "church") == 1);
    CHECK(buildings_with_style(m, "test_style", v.center, v.radius + 6.0f) >= 4);
    int conifers = 0;
    for (const Prop& p : m.props()) conifers += p.kind == Prop::Tree && m.styles()[p.style] == "conifer";
    CHECK(conifers > 20);
    CHECK(m.hq_site(1).x == 180.0f && m.capture_sites().size() == 1);
    auto problems = validate_map(m);
    print_problems(problems, "custom", 3);
    CHECK(problems.empty());
}

TEST(explicit_building_on_a_road_is_reported) {
    MapSpec s;
    MapSpec::Road road;
    road.points = {{161, 0}, {161, 320}};
    s.roads.push_back(road);
    MapSpec::Building b;
    b.center = {161, 200};
    s.buildings.push_back(b);
    s.hq = {Vec2{176, 292}, Vec2{144, 28}};
    s.capture_points = {{160, 160}};
    GameMap m;
    m.build(s, 1);
    CHECK(m.build_warnings().size() == 1);
    CHECK(validate_map(m).size() == 1);
}

TEST(symmetric_spec_mirrors_features) {
    MapSpec s;
    s.symmetric = true;
    MapSpec::Road road;
    road.points = {{21, 281}, {151, 201}};
    s.roads.push_back(road);
    MapSpec::Village v;
    v.center = {70, 230};
    v.houses = 5;
    s.villages.push_back(v);
    s.hq = {Vec2{176, 292}, Vec2{}};
    s.capture_points = {{60, 240}, {160, 160}};
    GameMap m;
    m.build(s, 9);
    CHECK(m.hq_site(1) == (Vec2{144, 28}));
    CHECK(m.capture_sites().size() == 3);  // flank, centre (once), mirrored flank
    CHECK(m.capture_sites()[2] == (Vec2{260, 80}));
    CHECK(m.roads().size() == 2);
    CHECK(m.terrain_at({86, 241}) == Terrain::Road);
    CHECK(m.terrain_at({320 - 86, 320 - 241}) == Terrain::Road);
    CHECK(buildings_with_style(m, "village", {70, 230}, 40) >= 3);
    CHECK(buildings_with_style(m, "village", {250, 90}, 40) >= 3);
}

TEST(random_maps_are_playable) {
    int rivers = 0, churches = 0, farms = 0, annexes = 0, lakes = 0;
    for (uint32_t seed = 1; seed <= 40; ++seed) {
        MapSpec spec = random_map_spec(seed);
        GameMap m;
        m.build(spec, seed);
        auto problems = validate_map(m);
        print_problems(problems, "random", seed);
        CHECK(problems.empty());
        CHECK(buildings_with_style(m, "village") >= 8);
        CHECK(m.capture_sites().size() == 3);
        if (!spec.rivers.empty()) {
            ++rivers;
            CHECK(count_terrain(m, Terrain::Bridge) > 0);
        }
        churches += buildings_with_style(m, "church") > 0;
        farms += buildings_with_style(m, "barn") > 0;
        for (const Prop& p : m.props()) annexes += p.kind == Prop::Building && p.role == Prop::Annex;
        for (const auto& a : spec.areas) lakes += a.kind == MapSpec::Area::Lake;
    }
    std::printf("    40 random maps: %d with a river, %d with a church, %d with farms, %d lakes, %d annexes\n", rivers, churches, farms, lakes, annexes);
    CHECK(rivers > 20 && rivers < 40);
    CHECK(churches > 10 && farms > 10 && annexes > 40 && lakes > 3);
}

TEST(map_build_is_deterministic_and_seeds_differ) {
    GameMap a, b, c;
    MapSpec random;
    random.random = true;
    a.build(random, 77);
    b.build(random, 77);
    c.build(random, 78);
    CHECK(a.terrain_grid() == b.terrain_grid());
    CHECK(a.props().size() == b.props().size());
    bool same_props = a.props().size() == b.props().size();
    for (size_t i = 0; same_props && i < a.props().size(); ++i)
        same_props = a.props()[i].x == b.props()[i].x && a.props()[i].seed == b.props()[i].seed && a.props()[i].style == b.props()[i].style;
    CHECK(same_props);
    CHECK(a.terrain_grid() != c.terrain_grid());
}

TEST(buildings_keep_clear_of_roads_and_water) {
    for (uint32_t seed = 1; seed <= 20; ++seed) {
        GameMap m;
        m.build(random_map_spec(seed), seed);
        for (const Prop& p : m.props()) {
            if (p.kind != Prop::Building) continue;
            CHECK(m.terrain_at({p.x, p.y}) == Terrain::Building);
            CHECK(m.water_distance({p.x, p.y}) > 5.0f);
            // One cell of margin around the footprint: never road, bridge or water.
            for (float dx : {-p.sx * 0.5f - 1.0f, p.sx * 0.5f + 1.0f})
                for (float dy : {-p.sy * 0.5f - 1.0f, 0.0f, p.sy * 0.5f + 1.0f}) {
                    Terrain t = m.terrain_at({p.x + dx, p.y + dy});
                    CHECK(t != Terrain::Road && t != Terrain::Bridge && t != Terrain::Water);
                }
            CHECK(p.group >= 0 && static_cast<size_t>(p.group) < m.props().size());
            CHECK(m.props()[static_cast<size_t>(p.group)].role == Prop::Main);
        }
    }
}

TEST(prop_seeds_are_unique) {
    // Every building (and tree) gets its own 24-bit appearance seed: no two look-alikes by construction.
    GameMap m;
    m.build(random_map_spec(5), 5);
    std::vector<uint32_t> seeds;
    for (const Prop& p : m.props())
        if (p.kind != Prop::BridgeDeck) seeds.push_back(p.seed);
    std::sort(seeds.begin(), seeds.end());
    CHECK(std::adjacent_find(seeds.begin(), seeds.end()) == seeds.end());
    CHECK(seeds.back() < (1u << 24));
}

// ---------------------------------------------------------------- agents (docs/01_milestones/02_AI_AGENTS.md)

namespace {

bool same_obs(const ObsStorage& a, const ObsStorage& b) {
    return a.dynamic == b.dynamic && a.self == b.self && a.entities == b.entities && a.pose == b.pose &&
           a.self_type == b.self_type && a.ent_type == b.ent_type && a.enemy_idx == b.enemy_idx &&
           a.ally_idx == b.ally_idx && a.agent == b.agent && a.needs_decision == b.needs_decision &&
           a.agent_reset == b.agent_reset && a.action_mask == b.action_mask;
}

int count_agents(const ObsStorage& o) {
    int n = 0;
    for (uint8_t a : o.agent) n += a;
    return n;
}

// Deterministic action fuzzer for tests (not an agent): a valid action for every agent, drawn from the mask.
struct RandomPolicy {
    Rng rng{12345};
    std::vector<int32_t> type, cell, target, stance;
    ActionArrays act(const ObsStorage& o, const ObsLayout& l) {
        const size_t S = static_cast<size_t>(l.slots);
        type.assign(S, 0); cell.assign(S, 0); target.assign(S, 0); stance.assign(S, 0);
        for (size_t s = 0; s < S; ++s) {
            if (!o.agent[s]) continue;
            int valid[kActionTypes], n = 0;
            for (int a = 0; a < kActionTypes; ++a)
                if (o.action_mask[s * kActionTypes + a]) valid[n++] = a;
            type[s] = valid[rng.next_u32() % static_cast<uint32_t>(n)];
            cell[s] = static_cast<int32_t>(rng.next_u32() % static_cast<uint32_t>(l.move_cells));
            target[s] = 0;
            stance[s] = static_cast<int32_t>(rng.next_u32() % kStanceChoices);
        }
        return {type.data(), cell.data(), target.data(), stance.data()};
    }
};

}  // namespace

// Both sides' buffers for an Env, plus reward/done arrays.
struct SideStore {
    explicit SideStore(const ObsLayout& l)
        : o{ObsStorage(l), ObsStorage(l)},
          reward{std::vector<float>(static_cast<size_t>(l.slots)), std::vector<float>(static_cast<size_t>(l.slots))},
          done{std::vector<uint8_t>(static_cast<size_t>(l.slots)), std::vector<uint8_t>(static_cast<size_t>(l.slots))} {}
    SideBuffers bufs() { return {o[0].buffers(), o[1].buffers()}; }
    std::array<float*, kTeams> r() { return {reward[0].data(), reward[1].data()}; }
    std::array<uint8_t*, kTeams> d() { return {done[0].data(), done[1].data()}; }
    ObsStorage o[kTeams];
    std::vector<float> reward[kTeams];
    std::vector<uint8_t> done[kTeams];
};

namespace {
EnvConfig blocks_config() {  // the M2 layout: two blocks 180 m apart, out of contact at the start
    EnvConfig ec;
    ec.spawn = SpawnLayout::Blocks;
    return ec;
}
}  // namespace

TEST(battle_first_observation) {
    Env env(blocks_config());  // 160 riflemen + 40 machine gunners per side
    const ObsLayout l = env.layout();
    CHECK(l.slots >= 402);
    CHECK(l.static_w == 160 && l.static_h == 160 && l.dyn_w == 80 && l.dyn_h == 80);
    SideStore st(l);
    std::vector<float> stat(static_cast<size_t>(l.static_c) * l.static_h * l.static_w);
    env.reset(1, st.bufs(), stat.data());
    for (int t = 0; t < kTeams; ++t) {
        const ObsStorage& o = st.o[t];
        CHECK(count_agents(o) == 200);  // the HQ is not an agent
        int allies = 0, enemies = 0;
        for (int s = 0; s < l.slots; ++s) {
            const float* e = &o.entities[static_cast<size_t>(s) * l.ent_f];
            allies += e[kEfAlly] > 0.5f;
            enemies += e[kEfEnemy] > 0.5f;
            if (!o.agent[static_cast<size_t>(s)]) continue;
            CHECK(env.world().team_of[static_cast<size_t>(s)] == t);
            CHECK(o.needs_decision[static_cast<size_t>(s)] == 1 && o.agent_reset[static_cast<size_t>(s)] == 1);
        }
        CHECK(allies == 201);  // 200 agents + own HQ
        CHECK(enemies == 0);   // front rows 180 m apart, sight 42 m
    }
    const size_t plane = static_cast<size_t>(l.static_w) * l.static_h;
    for (size_t i = 0; i < plane; i += 97) {
        float sum = 0.0f;
        for (int c = 0; c < static_cast<int>(Terrain::Count); ++c) sum += stat[static_cast<size_t>(c) * plane + i];
        CHECK(sum == 1.0f);
    }
}

TEST(kills_are_credited_to_the_shooter) {
    World w;
    w.new_game(5, false);
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const Vec2 p = w.map().nearest_passable({100.0f, 60.0f}, MoveClass::Foot);
    const UnitId shooter = w.spawn(rif, 0, p, 0.0f);
    const UnitId victim = w.spawn(rif, 1, w.map().nearest_passable(p + Vec2{12.0f, 0.0f}, MoveClass::Foot), kPi);
    w.submit(make_cmd(CommandType::Hold, 1, {victim}, {}));
    w.refresh_visibility();
    DeathEvent death{};
    bool found = false;
    for (int i = 0; i < 20 * kTickRate && !found; ++i) {
        w.tick();
        for (const DeathEvent& d : w.drain_deaths())
            if (d.team == 1) { death = d; found = true; }
        if (!w.valid(shooter)) break;
    }
    CHECK(found);
    CHECK(found && death.killer == shooter);
}

TEST(obs_hidden_enemy_does_not_leak) {
    World w;
    w.new_game(3, false);
    const int rif = unit_registry().find("rifleman");
    const Vec2 a{60.0f, 60.0f};
    w.spawn(static_cast<UnitType>(rif), 0, w.map().nearest_passable(a, MoveClass::Foot), 0.0f);
    const UnitId enemy = w.spawn(static_cast<UnitType>(rif), 1, w.map().nearest_passable({260.0f, 250.0f}, MoveClass::Foot), 1.0f);
    const size_t e = static_cast<size_t>(w.slot_of(enemy));
    w.refresh_visibility();
    CHECK(!w.unit_visible_to(e, 0));

    ObsConfig cfg;
    ObservationBuilder b1(cfg), b2(cfg), b3(cfg);
    const ObsLayout l = b1.layout(w);
    ObsStorage o1(l), o2(l), o3(l);
    b1.build(w, 0, o1.buffers());

    // Change everything about the hidden enemy: position (still hidden), heading, stance, orders.
    w.x[e] -= 30.0f;
    w.heading[e] = -2.0f;
    w.stance[e] = static_cast<uint8_t>(Stance::Prone);
    Command c = make_cmd(CommandType::Move, 1, {enemy}, {200.0f, 280.0f});
    w.submit(c);
    w.refresh_visibility();
    CHECK(!w.unit_visible_to(e, 0));
    b2.build(w, 0, o2.buffers());
    CHECK(same_obs(o1, o2));

    // Sanity: the same test notices an enemy that IS visible.
    w.x[e] = a.x + 15.0f;
    w.y[e] = a.y;
    w.refresh_visibility();
    CHECK(w.unit_visible_to(e, 0));
    b3.build(w, 0, o3.buffers());
    CHECK(!same_obs(o1, o3));
    // HQs occupy the first slots; find our rifleman's slot.
    int me = -1;
    for (int s = 0; s < l.slots; ++s)
        if (o3.agent[static_cast<size_t>(s)]) me = s;
    CHECK(me >= 0 && o3.enemy_idx[static_cast<size_t>(me) * l.k_enemy] == static_cast<int32_t>(e));
    CHECK(o3.entities[e * l.ent_f + kEfEnemy] == 1.0f);
    CHECK(o3.entities[e * l.ent_f + kEfOrder0 + 1] == 0.0f);  // enemy orders never visible
}

TEST(obs_move_cell_geometry) {
    ObsConfig cfg;
    const int L = cfg.crop_cells;
    const int ahead = (L - 1) * L + L / 2;  // last row (furthest forward), centre column
    Vec2 p = ObservationBuilder::move_cell_to_world(cfg, {100.0f, 100.0f}, 0.0f, ahead);
    CHECK(std::fabs(p.x - 147.0f) < 1e-3f && std::fabs(p.y - 101.0f) < 1e-3f);
    p = ObservationBuilder::move_cell_to_world(cfg, {100.0f, 100.0f}, kPi * 0.5f, ahead);
    CHECK(std::fabs(p.x - 99.0f) < 1e-3f && std::fabs(p.y - 147.0f) < 1e-3f);
    p = ObservationBuilder::move_cell_to_world(cfg, {100.0f, 100.0f}, 0.0f, L * L);  // context crop, first cell
    CHECK(std::fabs(p.x + 24.0f) < 1e-3f && std::fabs(p.y + 24.0f) < 1e-3f);
}

TEST(actions_become_orders) {
    Env env(blocks_config());
    const ObsLayout l = env.layout();
    SideStore st(l);
    env.reset(2, st.bufs());
    const ObsStorage& o = st.o[0];
    const size_t S = static_cast<size_t>(l.slots);
    std::vector<int32_t> type(S, 0), cell(S, 0), target(S, 0), stance(S, 0), keep(S, 0);
    int mover = -1, holder = -1, bad = -1;
    for (int s = 0; s < l.slots; ++s) {
        if (!o.agent[static_cast<size_t>(s)]) continue;
        if (mover < 0) mover = s;
        else if (holder < 0) holder = s;
        else if (bad < 0) bad = s;
    }
    const int L = env.obs_config().crop_cells;
    type[static_cast<size_t>(mover)] = static_cast<int32_t>(ActionType::Move);
    cell[static_cast<size_t>(mover)] = (L - 1) * L + L / 2;
    type[static_cast<size_t>(holder)] = static_cast<int32_t>(ActionType::Hold);
    type[static_cast<size_t>(bad)] = static_cast<int32_t>(ActionType::AttackUnit);  // no enemy visible: masked
    const float* pose = &o.pose[static_cast<size_t>(mover) * 3];
    const Vec2 want = env.world().map().nearest_passable(
        ObservationBuilder::move_cell_to_world(env.obs_config(), {pose[0], pose[1]}, pose[2], cell[static_cast<size_t>(mover)]),
        MoveClass::Foot);
    const ActionArrays a0{type.data(), cell.data(), target.data(), stance.data()};
    const ActionArrays a1{keep.data(), keep.data(), keep.data(), keep.data()};
    StepInfo info = env.step({a0, a1}, st.bufs(), st.r(), st.d());
    CHECK(info.apply[0].decided == 200 && info.apply[0].commands == 2 && info.apply[0].invalid == 1);
    CHECK(info.apply[1].decided == 200 && info.apply[1].commands == 0);
    const UnitAux& am = env.world().aux_of(static_cast<size_t>(mover));
    CHECK(!am.orders.empty() && am.orders.front().type == OrderType::Move);
    CHECK(!am.orders.empty() && (am.orders.front().point - want).length() < 1e-3f);
    const UnitAux& ah = env.world().aux_of(static_cast<size_t>(holder));
    CHECK(!ah.orders.empty() && ah.orders.front().type == OrderType::Hold);
    // Nobody died: every agent got exactly the survival bonus.
    CHECK(st.reward[0][static_cast<size_t>(mover)] == env.config().w_alive);
    CHECK(st.done[0][static_cast<size_t>(mover)] == 0);
}

TEST(decisions_follow_the_schedule) {
    Env env(blocks_config());  // decision_interval 10 ticks, step_ticks 5
    const ObsLayout l = env.layout();
    SideStore st(l);
    env.reset(4, st.bufs());
    std::vector<int32_t> keep(static_cast<size_t>(l.slots), 0);
    const ActionArrays k{keep.data(), keep.data(), keep.data(), keep.data()};
    auto needing = [&](int t) { int n = 0; for (size_t s = 0; s < st.o[t].agent.size(); ++s) n += st.o[t].agent[s] && st.o[t].needs_decision[s]; return n; };
    CHECK(needing(0) == 200 && needing(1) == 200);
    env.step({k, k}, st.bufs(), st.r(), st.d());  // tick 5: nothing due
    CHECK(needing(0) == 0 && needing(1) == 0);
    env.step({k, k}, st.bufs(), st.r(), st.d());  // tick 10: periodic decision for everyone
    CHECK(needing(0) == 200 && needing(1) == 200);
}

TEST(battle_rewards_add_up) {
    // Random valid actions on both sides until units die; check the books balance every step.
    EnvConfig ec;
    ec.units = {{"rifleman", 40}, {"machine_gunner", 10}};
    ec.spawn = SpawnLayout::Blocks;
    ec.start_distance = 25.0f;  // close enough to fight at once
    Env env(ec);
    const ObsLayout l = env.layout();
    SideStore st(l);
    RandomPolicy p0, p1;
    p1.rng.reseed(777);
    env.reset(9, st.bufs());
    int total_losses = 0, credited = 0;
    for (int i = 0; i < 200 && !env.episode_over(); ++i) {
        int before[kTeams] = {count_agents(st.o[0]), count_agents(st.o[1])};
        StepInfo info = env.step({p0.act(st.o[0], l), p1.act(st.o[1], l)}, st.bufs(), st.r(), st.d());
        for (int t = 0; t < kTeams; ++t) {
            CHECK(info.agents[t] == before[t] - info.losses[t]);
            int dones = 0;
            for (uint8_t d : st.done[t]) dones += d;
            if (!info.episode_over) CHECK(dones == info.losses[t]);
            total_losses += info.losses[t];
            credited += info.kills[t];
        }
    }
    CHECK(total_losses > 0);
    CHECK(credited > 0 && credited <= total_losses);
}

TEST(env_is_deterministic_and_replays) {
    auto run = [](uint64_t* hash, double* total, Replay* rep) {
        EnvConfig ec;
        ec.units = {{"rifleman", 40}, {"machine_gunner", 10}};
        ec.spawn = SpawnLayout::Blocks;
        ec.start_distance = 30.0f;
        Env env(ec);
        const ObsLayout l = env.layout();
        SideStore st(l);
        RandomPolicy p0, p1;
        p1.rng.reseed(99);
        env.reset(7, st.bufs());
        *total = 0.0;
        for (int i = 0; i < 300 && !env.episode_over(); ++i) {
            env.step({p0.act(st.o[0], l), p1.act(st.o[1], l)}, st.bufs(), st.r(), st.d());
            for (int t = 0; t < kTeams; ++t)
                for (float r : st.reward[t]) *total += r;
        }
        *hash = env.world().state_hash();
        *rep = env.replay();
    };
    uint64_t h1, h2;
    double r1, r2;
    Replay rep1, rep2;
    run(&h1, &r1, &rep1);
    run(&h2, &r2, &rep2);
    CHECK(h1 == h2);
    CHECK(r1 == r2);
    CHECK(rep1.commands.size() == rep2.commands.size() && rep1.commands.size() > 10);
    CHECK(rep1.run_headless() == h1);  // the recorded (spawns, commands) reproduce the game exactly
    CHECK(rep1.to_json().find("\"commands\"") != std::string::npos);
}

TEST(uniform_spawn_is_even_and_interleaved) {
    Env env;  // default: 160 riflemen + 40 machine gunners per side, uniform layout
    const ObsLayout l = env.layout();
    SideStore st(l);
    env.reset(11, st.bufs());
    const World& w = env.world();
    struct U { Vec2 p; int team; int type; };
    std::vector<U> us;
    for (size_t s = 0; s < w.slot_count(); ++s)
        if (w.alive[s] && unit_def(static_cast<UnitType>(w.type_of[s])).category != Category::Structure)
            us.push_back({w.pos(s), w.team_of[s], w.type_of[s]});
    CHECK(us.size() == 400);
    int per[kTeams][2] = {};
    const int mg = unit_registry().find("machine_gunner");
    for (const U& u : us) ++per[u.team][u.type == mg];
    CHECK(per[0][0] == 160 && per[1][0] == 160 && per[0][1] == 40 && per[1][1] == 40);
    const float d = env.spawn_spacing();
    CHECK(d > 10.0f && d < 20.0f);  // 400 units over ~300 x 300 m of mostly passable ground
    // Spread over the whole map, nobody stacked, and each unit's nearest neighbours include an enemy.
    float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f;
    int mixed = 0, close_enemy = 0;
    float min_nn = 1e9f;
    for (size_t i = 0; i < us.size(); ++i) {
        minx = std::min(minx, us[i].p.x); maxx = std::max(maxx, us[i].p.x);
        miny = std::min(miny, us[i].p.y); maxy = std::max(maxy, us[i].p.y);
        std::vector<std::pair<float, int>> nn;
        for (size_t j = 0; j < us.size(); ++j)
            if (j != i) nn.push_back({dist(us[i].p, us[j].p), us[j].team});
        std::partial_sort(nn.begin(), nn.begin() + 4, nn.end());
        min_nn = std::min(min_nn, nn[0].first);
        bool enemy = false;
        for (int k = 0; k < 4; ++k) enemy |= nn[static_cast<size_t>(k)].second != us[i].team;
        mixed += enemy;
        float ne = 1e9f;
        for (const auto& [dd, team] : nn) if (team != us[i].team) ne = std::min(ne, dd);
        close_enemy += ne < 2.0f * d;
    }
    const float W = w.map().world_w(), H = w.map().world_h();
    CHECK(maxx - minx > 0.85f * W && maxy - miny > 0.85f * H);
    CHECK(min_nn > 0.3f * d);
    CHECK(mixed >= 390);
    CHECK(close_enemy >= 390);
    // Seeded: the same seed gives the same layout, another seed a different one.
    Env e2;
    SideStore s2(l);
    e2.reset(11, s2.bufs());
    CHECK(e2.world().state_hash() == w.state_hash());
    e2.reset(12, s2.bufs());
    CHECK(e2.world().state_hash() != w.state_hash());
}

// ---------------------------------------------------------------- M3 body env (ego-centric agents)

namespace {
struct BodyActions {
    std::vector<float> cont;
    std::vector<int32_t> disc;
    explicit BodyActions(int S) : cont(static_cast<size_t>(kTeams * S * kContCount), 0.0f), disc(static_cast<size_t>(kTeams * S * kDiscCount), 0) {}
};

// Test driver (a data generator, not an opponent): every agent turns its weapon to the first enemy it sees and
// pulls the trigger once the target is inside the aim arc.
void aim_at_first_seen_enemy(const BodyEnv& env, BodyActions& a) {
    const int S = env.slots(), K = env.config().sight_k;
    std::fill(a.cont.begin(), a.cont.end(), 0.0f);
    std::fill(a.disc.begin(), a.disc.end(), 0);
    for (int t = 0; t < kTeams; ++t)
        for (int s = 0; s < S; ++s) {
            const size_t i = static_cast<size_t>(t * S + s);
            if (!env.agent()[i]) continue;
            const float* p = env.proprio() + i * kProprioCount;
            for (int k = 0; k < env.sight_count()[i]; ++k) {
                const int u = env.sight()[i * static_cast<size_t>(K) + static_cast<size_t>(k)];
                const float* e = env.entities() + static_cast<size_t>(u) * kEntityCount;
                if (static_cast<int>(e[kEnTeam]) == t || e[kEnStructure] > 0.0f) continue;
                const float dx = e[kEnX] - p[kPrPosX], dy = e[kEnY] - p[kPrPosY];
                const float rel = wrap_angle(std::atan2(dy, dx) - std::atan2(p[kPrHeadingSin], p[kPrHeadingCos]));
                const float pitch = std::atan2(e[kEnZ] + 1.18f - (p[kPrGroundZ] + p[kPrEyeHeight] - 0.1f), std::sqrt(dx * dx + dy * dy));
                float* c = a.cont.data() + i * kContCount;
                c[kContAimYaw] = clamp(rel / kMaxAimYaw, -1.0f, 1.0f);
                c[kContAimPitch] = clamp(pitch / kMaxAimPitch, -1.0f, 1.0f);
                c[kContTurn] = std::fabs(rel) > 0.8f * kMaxAimYaw ? (rel > 0 ? 1.0f : -1.0f) : 0.0f;
                a.disc[i * kDiscCount + kDiscTrigger] = std::fabs(rel) < kMaxAimYaw && std::fabs(p[kPrAimYaw] - rel) < 0.05f;
                break;
            }
        }
}
}  // namespace

TEST(body_env_agents_hold_fire_without_a_trigger) {
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", 60}};
    BodyEnv env(cfg);
    const int S = env.slots();
    BodyActions a(S);
    int agents0 = 0;
    for (int i = 0; i < kTeams * S; ++i) agents0 += env.agent()[i];
    CHECK(agents0 == 120);
    std::vector<float> x0(env.proprio(), env.proprio() + static_cast<size_t>(kTeams * S * kProprioCount));
    int shots = 0;
    bool only_alive_bonus = true;
    for (int k = 0; k < 100; ++k) {  // 10 s, enemies all around, nobody pulls a trigger
        const BodyStepInfo info = env.step(a.cont.data(), a.disc.data());
        shots += info.shots[0] + info.shots[1];
        for (int i = 0; i < kTeams * S; ++i)
            if (env.agent()[i]) only_alive_bonus = only_alive_bonus && env.reward()[i] == cfg.task_reward[kTaskSurvive].alive;
    }
    CHECK(shots == 0 && only_alive_bonus);
    bool still = true;
    for (int i = 0; i < kTeams * S; ++i)
        if (env.agent()[i]) still = still && env.proprio()[static_cast<size_t>(i) * kProprioCount + kPrPosX] == x0[static_cast<size_t>(i) * kProprioCount + kPrPosX];
    CHECK(still);
}

TEST(body_env_aim_rate_holds_and_deadzone_stills) {
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", 20}};
    cfg.aim_rate = true;
    cfg.deadzone = 0.15f;
    BodyEnv env(cfg);
    const int S = env.slots();
    int i0 = -1;
    for (int i = 0; i < kTeams * S && i0 < 0; ++i)
        if (env.agent()[i]) i0 = i;
    CHECK(i0 >= 0);
    BodyActions a(S);
    float* c = a.cont.data() + static_cast<size_t>(i0) * kContCount;
    auto pr = [&](int f) { return env.proprio()[static_cast<size_t>(i0) * kProprioCount + f]; };
    c[kContAimYaw] = 1.0f;  // swing left at full rate for 0.3 s: 4 rad/s x 0.3 s = 1.2 rad, clamped to 60 deg
    for (int k = 0; k < 3; ++k) env.step(a.cont.data(), a.disc.data());
    CHECK(std::fabs(pr(kPrAimYaw) - kMaxAimYaw) < 1e-4f);
    c[kContAimYaw] = 0.1f;   // inside the deadzone: hold
    c[kContTurn] = 0.1f;
    c[kContMoveFwd] = 0.1f;
    const float x0 = pr(kPrPosX), y0 = pr(kPrPosY), hc = pr(kPrHeadingCos);
    for (int k = 0; k < 10; ++k) env.step(a.cont.data(), a.disc.data());
    CHECK(std::fabs(pr(kPrAimYaw) - kMaxAimYaw) < 1e-4f);
    CHECK(pr(kPrPosX) == x0 && pr(kPrPosY) == y0 && pr(kPrHeadingCos) == hc);
    CHECK(pr(kPrAimStill) > 0.9f);  // aim settled while held
    c[kContAimYaw] = -0.5f;  // swing back right: (0.5 - 0.15) / 0.85 x 0.4 rad per step
    env.step(a.cont.data(), a.disc.data());
    CHECK(std::fabs(pr(kPrAimYaw) - (kMaxAimYaw - 0.4f * 0.35f / 0.85f)) < 1e-3f);
}

TEST(body_env_keep_finishes_a_stance_change_and_stays) {
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    BodyEnvConfig cfg;
    cfg.units = {{"german_rifleman_v1", 10}};
    BodyEnv env(cfg);
    const int S = env.slots();
    int i0 = -1;
    for (int i = 0; i < kTeams * S && i0 < 0; ++i)
        if (env.agent()[i]) i0 = i;
    BodyActions a(S);
    for (int i = 0; i < kTeams * S; ++i) a.disc[static_cast<size_t>(i) * kDiscCount + kDiscStance] = kStanceKeep;
    int32_t* st = a.disc.data() + static_cast<size_t>(i0) * kDiscCount + kDiscStance;
    auto pr = [&](int f) { return env.proprio()[static_cast<size_t>(i0) * kProprioCount + f]; };
    *st = static_cast<int32_t>(Stance::Prone);  // one step "go prone", then keep
    env.step(a.cont.data(), a.disc.data());
    CHECK(pr(kPrStanceChange) > 0.0f && pr(kPrStand) == 1.0f && pr(kPrTargetProne) == 1.0f);
    *st = kStanceKeep;
    for (int k = 0; k < 60; ++k) env.step(a.cont.data(), a.disc.data());  // 6 s: down in ~2 s, then stays down
    CHECK(pr(kPrProne) == 1.0f && pr(kPrStanceChange) == 0.0f && pr(kPrTargetProne) == 1.0f);
}

TEST(body_env_rewards_each_agent_for_its_own_shots) {
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", 80}};
    cfg.spawn_extent = 0.5f;  // dense: contact everywhere
    TaskReward& rw = cfg.task_reward[kTaskSurvive];  // every agent SURVIVEs; count kills here to test the credit
    rw.kill = 1.0f;
    rw.outside = 0.0f;
    BodyEnv env(cfg);
    const int S = env.slots();
    BodyActions a(S);
    double reward_sum = 0.0;
    int kills = 0, fk = 0, deaths = 0, shots = 0, hits = 0;
    for (int k = 0; k < 300 && !env.episode_over(); ++k) {
        aim_at_first_seen_enemy(env, a);
        std::vector<uint8_t> was(env.agent(), env.agent() + kTeams * S);
        const BodyStepInfo info = env.step(a.cont.data(), a.disc.data());
        for (int t = 0; t < kTeams; ++t) {
            kills += info.kills[t]; fk += info.friendly_kills[t]; deaths += info.deaths[t];
            shots += info.shots[t]; hits += info.hits[t];
        }
        for (int i = 0; i < kTeams * S; ++i) {
            reward_sum += env.reward()[i];
            if (!was[static_cast<size_t>(i)]) CHECK(env.reward()[i] == 0.0f);  // only agents are rewarded
        }
    }
    // Per-agent counters add up to the step totals, and the rewards to the per-agent terms.
    long ck = 0, cf = 0, cd = 0, cs = 0, ch = 0, ca = 0;
    for (int i = 0; i < kTeams * S; ++i) {
        ck += env.kills()[i]; cf += env.friendly_kills()[i]; cd += env.died()[i];
        cs += env.shots()[i]; ch += env.hits()[i]; ca += env.steps_alive()[i];
    }
    std::printf("    body env 80 v 80, aim-at-first-seen driver: %d shots, %d hits, %d kills, %d friendly kills\n", shots, hits, kills, fk);
    CHECK(shots > 100 && kills > 10);
    CHECK(ck == kills && cf == fk && cd == deaths && cs == shots && ch == hits);
    const double want = rw.kill * kills - rw.friendly * fk - rw.death * deaths + rw.alive * static_cast<double>(ca);
    CHECK(std::fabs(reward_sum - want) < 1e-3);
}

TEST(body_env_is_deterministic) {
    auto run = []() {
        BodyEnvConfig cfg;
        cfg.units = {{"rifleman", 40}};
        cfg.spawn_extent = 0.5f;
        BodyEnv env(cfg);
        env.reset(5);
        BodyActions a(env.slots());
        for (int k = 0; k < 150 && !env.episode_over(); ++k) {
            aim_at_first_seen_enemy(env, a);
            env.step(a.cont.data(), a.disc.data());
        }
        return env.world().state_hash();
    };
    CHECK(run() == run());
}

TEST(body_env_exports_map_layers_and_sight) {
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", 100}};
    BodyEnv env(cfg);
    CHECK(BodyEnv::proprio_names().size() == kProprioCount && BodyEnv::entity_names().size() == kEntityCount &&
          BodyEnv::static_names().size() == kSlCount);
    const World& w = env.world();
    const GameMap& m = w.map();
    const int W = env.static_w(), H = env.static_h();
    auto layer = [&](int l, int cx, int cy) { return env.static_layers()[(static_cast<size_t>(l) * H + cy) * W + cx]; };
    int building_cells = 0, mismatch = 0, walls = 0, hedges = 0;
    for (int cy = 0; cy < H; ++cy)
        for (int cx = 0; cx < W; ++cx) {
            const bool b = layer(kSlBuilding, cx, cy) > 0.0f;
            building_cells += b;
            // building props cover Building cells (HQ footprints are Building cells without a prop)
            mismatch += b && m.terrain(cx, cy) != Terrain::Building;
            walls += layer(kSlWall, cx, cy) > 0.0f;
            hedges += layer(kSlHedge, cx, cy) > 0.0f;
            float onehot = 0.0f;
            for (int t = 0; t < static_cast<int>(Terrain::Count); ++t) onehot += layer(kSlTerrain0 + t, cx, cy);
            mismatch += onehot != 1.0f;
        }
    std::printf("    static layers: %d building cells, %d wall cells, %d hedge cells\n", building_cells, walls, hedges);
    CHECK(building_cells > 100 && walls > 20 && hedges > 50 && mismatch == 0);
    // Sight lists match World::unit_sees; seen units are known to the side.
    World& wm = env.world();
    const int S = env.slots(), K = cfg.sight_k;
    int listed = 0;
    bool ok = true;
    for (int t = 0; t < kTeams; ++t)
        for (int s = 0; s < S; ++s) {
            const size_t i = static_cast<size_t>(t * S + s);
            for (int k = 0; k < env.sight_count()[i]; ++k) {
                const int u = env.sight()[i * static_cast<size_t>(K) + static_cast<size_t>(k)];
                ok = ok && wm.unit_sees(static_cast<size_t>(s), static_cast<size_t>(u)) && env.known()[static_cast<size_t>(t * S + u)];
                ++listed;
            }
        }
    CHECK(ok && listed > 200);
}


namespace {
// First agent of side 0 with `clear` metres of open, cover-free ground straight ahead; -1 if none.
int agent_with_open_ground_ahead(BodyEnv& env, float clear) {
    const World& w = env.world();
    const int S = env.slots();
    for (int s = 0; s < S; ++s) {
        if (!env.agent()[s]) continue;
        const Vec2 p = w.pos(static_cast<size_t>(s)), f = dir_from_angle(w.heading[static_cast<size_t>(s)]);
        bool ok = true;
        for (float t = 0.0f; t <= clear && ok; t += 0.5f) {
            const Vec2 q = p + f * t;
            ok = w.map().passable_at(q, MoveClass::Foot) && w.map().terrain_at(q) != Terrain::Forest && !w.cover_blocks(q, 1.5f);
        }
        if (ok) return s;
    }
    return -1;
}

void drive_forward(BodyActions& a, int i) {
    a.cont[static_cast<size_t>(i) * kContCount + kContMoveFwd] = 1.0f;
    a.disc[static_cast<size_t>(i) * kDiscCount + kDiscSpeed] = static_cast<int32_t>(SpeedMode::Run);
}
}  // namespace

TEST(body_env_walls_and_hedges_block_soldiers) {
    for (const uint8_t kind : {static_cast<uint8_t>(Prop::Wall), static_cast<uint8_t>(Prop::Hedge)}) {
        BodyEnvConfig cfg;
        cfg.units = {{"rifleman", 20}};
        BodyEnv env(cfg);
        const int s = agent_with_open_ground_ahead(env, 14.0f);
        CHECK(s >= 0);
        if (s < 0) return;
        World& w = env.world();
        const Vec2 p0 = w.pos(static_cast<size_t>(s)), f = dir_from_angle(w.heading[static_cast<size_t>(s)]);
        Prop pr{kind, 0, 0, 8.0f, 0.5f, 1.2f, w.heading[static_cast<size_t>(s)] + 0.5f * kPi};  // across the way, 5 m ahead
        pr.x = p0.x + f.x * 5.0f;
        pr.y = p0.y + f.y * 5.0f;
        w.add_cover(pr);
        BodyActions a(env.slots());
        for (int i = 0; i < kTeams * env.slots(); ++i) a.disc[static_cast<size_t>(i) * kDiscCount + kDiscStance] = kStanceKeep;
        drive_forward(a, s);
        for (int k = 0; k < 40; ++k) env.step(a.cont.data(), a.disc.data());  // 4 s at run: ~13 m without the wall
        const float ahead = (w.pos(static_cast<size_t>(s)) - p0).dot(f);
        const float stop = 5.0f - 0.25f - unit_def(static_cast<UnitType>(w.type_of[static_cast<size_t>(s)])).radius;
        std::printf("    %s across the way at 5 m: stopped %.2f m ahead (body edge at %.2f)\n",
                    kind == Prop::Wall ? "wall" : "hedge", ahead, stop);
        CHECK(ahead > stop - 0.6f && ahead <= stop + 0.01f);
        const uint8_t bm = env.bumps()[static_cast<size_t>(s)];          // contact readout of the last step
        CHECK((bm & World::kBumpTerrain) && (bm & World::kBumpBlocked) && !(bm & World::kBumpUnit));
    }
}

TEST(body_env_move_to_goals_are_reachable_and_idle_only_costs_time) {
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", 40}};
    cfg.tasks.p_move_to = 1.0f;
    BodyEnv env(cfg);
    const int S = env.slots();
    const World& w = env.world();
    int agents = 0, moving = 0;
    bool ok = true;
    for (int t = 0; t < kTeams; ++t)
        for (int s = 0; s < S; ++s) {
            const size_t i = static_cast<size_t>(t * S + s);
            if (!env.agent()[i]) continue;
            ++agents;
            const AgentTask& tk = env.task_of(t, s);
            if (tk.verb != kTaskMoveTo) continue;
            ++moving;
            const float straight = (tk.anchor - w.pos(static_cast<size_t>(s))).length();
            ok = ok && straight <= cfg.tasks.goal_max + 0.01f && env.task_geodesic()[i] >= straight - 1.5f &&
                 env.task()[i * kTkCount + kTkVerb] == static_cast<float>(kTaskMoveTo);
        }
    std::printf("    %d of %d agents got a reachable MOVE_TO\n", moving, agents);
    CHECK(ok && moving >= agents * 9 / 10);
    BodyActions a(S);
    for (int i = 0; i < kTeams * S; ++i) a.disc[static_cast<size_t>(i) * kDiscCount + kDiscStance] = kStanceKeep;
    bool idle = true;
    for (int k = 0; k < 5; ++k) {
        env.step(a.cont.data(), a.disc.data());
        for (int t = 0; t < kTeams; ++t)
            for (int s = 0; s < S; ++s) {
                const size_t i = static_cast<size_t>(t * S + s);
                if (env.agent()[i] && env.task_of(t, s).verb == kTaskMoveTo)
                    idle = idle && env.reward()[i] == -cfg.task_reward[kTaskMoveTo].time;
            }
    }
    CHECK(idle);  // standing still: no progress, only the time cost (no survival bonus in MOVE_TO)
}

TEST(body_env_move_to_arrives_and_hands_over_to_survive) {
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", 20}};
    BodyEnv env(cfg);
    const int s = agent_with_open_ground_ahead(env, 14.0f);
    CHECK(s >= 0);
    if (s < 0) return;
    const World& w = env.world();
    const Vec2 p0 = w.pos(static_cast<size_t>(s)), f = dir_from_angle(w.heading[static_cast<size_t>(s)]);
    CHECK(env.set_task(0, s, kTaskMoveTo, p0 + f * 10.0f, 3.0f));
    const float d0 = env.task_of(0, s).d0;
    CHECK(d0 > 9.0f && d0 < 11.5f);
    BodyActions a(env.slots());
    for (int i = 0; i < kTeams * env.slots(); ++i) a.disc[static_cast<size_t>(i) * kDiscCount + kDiscStance] = kStanceKeep;
    drive_forward(a, s);
    double sum = 0.0;
    int n = 0;
    for (; n < 60 && env.task_of(0, s).verb == kTaskMoveTo; ++n) {
        env.step(a.cont.data(), a.disc.data());
        sum += env.reward()[s];
    }
    const TaskReward& rw = cfg.task_reward[kTaskMoveTo];
    const double progress = sum - rw.arrive + rw.time * n;  // what the progress term paid
    std::printf("    MOVE_TO 10 m: arrived after %d steps, progress paid %.3f (d0 %.2f m)\n", n, progress, d0);
    CHECK(env.task_of(0, s).verb == kTaskSurvive && env.tasks_done()[s] == 1);
    CHECK(progress > 0.6 && progress <= 1.0);
    CHECK((env.task_of(0, s).anchor - (p0 + f * 10.0f)).length() < 1e-4f);  // SURVIVE where it was sent
}

TEST(body_env_move_to_pays_only_new_best_progress) {
    // Walking away from the goal costs only time; walking back over the lost ground pays nothing until the agent is
    // closer than it has ever been.
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", 20}};
    BodyEnv env(cfg);
    const int s = agent_with_open_ground_ahead(env, 14.0f);
    CHECK(s >= 0);
    if (s < 0) return;
    const World& w = env.world();
    const Vec2 p0 = w.pos(static_cast<size_t>(s)), f = dir_from_angle(w.heading[static_cast<size_t>(s)]);
    CHECK(env.set_task(0, s, kTaskMoveTo, p0 + f * 10.0f, 3.0f));
    const float d0 = env.task_of(0, s).d0;
    const TaskReward& rw = cfg.task_reward[kTaskMoveTo];
    BodyActions a(env.slots());
    for (int i = 0; i < kTeams * env.slots(); ++i) a.disc[static_cast<size_t>(i) * kDiscCount + kDiscStance] = kStanceKeep;
    drive_forward(a, s);
    a.cont[static_cast<size_t>(s) * kContCount + kContMoveFwd] = -1.0f;  // back away from the goal
    double away = 0.0;
    for (int n = 0; n < 30; ++n) {
        env.step(a.cont.data(), a.disc.data());
        away += env.reward()[s] + rw.time;  // what the progress term paid
    }
    const float d_away = env.task_of(0, s).d_prev;
    a.cont[static_cast<size_t>(s) * kContCount + kContMoveFwd] = 1.0f;  // now walk to it
    double back = 0.0;
    int n = 0;
    for (; n < 120 && env.task_of(0, s).verb == kTaskMoveTo; ++n) {
        env.step(a.cont.data(), a.disc.data());
        back += env.reward()[s] + rw.time;
    }
    back -= rw.arrive;
    std::printf("    MOVE_TO 10 m: backed off to %.1f m (paid %.3f), then arrived in %d steps (paid %.3f)\n", d_away,
                away, n, back);
    CHECK(d_away > d0 + 1.0f);                       // it really walked away
    CHECK(std::fabs(away) < 1e-6);                   // ... and that cost only time
    CHECK(env.task_of(0, s).verb == kTaskSurvive);   // arrived
    CHECK(back > (d0 - 3.5f) / d0 && back < (d0 - 2.0f) / d0);  // only the ground beyond the best distance paid
}

TEST(body_env_body_arm_choices_gate_the_continuous_actions) {
    // body_arm action set: the body choice decides whether the move counts, the arm choice whether the turn and the
    // weapon swing count; keep holds the mode; no deadzone needed.
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);  // a type that can lie down
    BodyEnvConfig cfg;
    cfg.units = {{"german_rifleman_v1", 20}};
    cfg.one_side = true;
    cfg.aim_rate = true;
    cfg.body_arm = true;
    BodyEnv env(cfg);
    const int s = agent_with_open_ground_ahead(env, 14.0f);
    CHECK(s >= 0);
    if (s < 0) return;
    const World& w = env.world();
    const size_t us = static_cast<size_t>(s);
    BodyActions a(env.slots());
    float* c = a.cont.data() + us * kContCount;
    int32_t* d = a.disc.data() + us * kDiscCount;
    auto run = [&](int steps) { for (int n = 0; n < steps; ++n) env.step(a.cont.data(), a.disc.data()); };
    auto mode = [&]() {
        const float* p = env.proprio() + us * kProprioCount;
        for (int m = 0; m < kModeCount; ++m) if (p[kPrModeWalk + m] > 0.5f) return m;
        return -1;
    };
    CHECK(mode() == kModeStand);
    // stand + a move input: no translation; arm nothing + turn input: turns in place
    d[kDiscBody] = kBodyStand;
    c[kContMoveFwd] = 1.0f;
    c[kContTurn] = 0.1f;  // small: a deadzone of 0.25 would have swallowed it
    Vec2 p0 = w.pos(us);
    float h0 = w.heading[us];
    run(5);
    CHECK((w.pos(us) - p0).length() < 0.05f);
    CHECK(std::fabs(wrap_angle(w.heading[us] - h0)) > 0.3f);
    // aim: the turn no longer counts, the weapon swings
    d[kDiscArm] = kArmAim;
    c[kContAimYaw] = 0.5f;
    h0 = w.heading[us];
    run(3);
    CHECK(std::fabs(wrap_angle(w.heading[us] - h0)) < 1e-4f);
    CHECK(env.proprio()[us * kProprioCount + kPrAimYaw] > 0.2f);
    // walk (chosen every step): moves; aim is ignored on the move (the weapon stays where it was)
    const float yaw = env.proprio()[us * kProprioCount + kPrAimYaw];
    c[kContTurn] = 0.0f;
    d[kDiscBody] = kBodyWalk;
    p0 = w.pos(us);
    run(10);
    CHECK(mode() == kModeWalk);
    const float walked = (w.pos(us) - p0).length();
    CHECK(walked > 1.0f);
    CHECK(std::fabs(env.proprio()[us * kProprioCount + kPrAimYaw] - yaw) < 1e-4f);
    // run is faster than walk
    d[kDiscBody] = kBodyRun;
    p0 = w.pos(us);
    run(10);
    CHECK(mode() == kModeRun && (w.pos(us) - p0).length() > 1.5f * walked);
    // prone: lies down and stays put
    d[kDiscBody] = kBodyProne;
    run(40);
    p0 = w.pos(us);
    run(5);
    std::printf("    body_arm: walked %.2f m in 1 s; prone %d, still %.3f m\n", walked, w.stance[us],
                (w.pos(us) - p0).length());
    CHECK(mode() == kModeProne && w.stance[us] == static_cast<uint8_t>(Stance::Prone));
    CHECK((w.pos(us) - p0).length() < 0.05f);
    unit_registry().reset_to_builtin();
}

TEST(body_env_dummies_are_passive_scenery_that_can_be_shot) {
    // Passive dummies (M3 §6): side-1 units that are not agents, never move, keep their posture; agents can kill them.
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);  // a type that crouches and lies
    BodyEnvConfig cfg;
    cfg.units = {{"german_rifleman_v1", 60}};
    cfg.one_side = true;
    cfg.dummies = 60;
    cfg.spawn_extent = 0.4f;
    cfg.max_ticks = 2000;
    BodyEnv env(cfg);
    const int S = env.slots();
    const World& w = env.world();
    int agents = 0, dummies = 0, postures[3] = {0, 0, 0};
    std::vector<std::pair<size_t, Vec2>> start;
    for (int t = 0; t < kTeams; ++t)
        for (int s = 0; s < S; ++s) agents += env.agent()[static_cast<size_t>(t * S + s)];
    for (size_t s = 0; s < w.slot_count(); ++s)
        if (w.alive[s] && w.team_of[s] == 1 &&
            unit_def(static_cast<UnitType>(w.type_of[s])).category != Category::Structure) {  // not the inert HQ
            ++dummies;
            ++postures[std::min<int>(w.stance[s], 2)];
            start.emplace_back(s, w.pos(s));
        }
    CHECK(agents == 60 && dummies == 60);
    CHECK(postures[0] > 5 && postures[1] > 5 && postures[2] > 5);
    BodyActions a(S);
    int kills = 0;
    for (int n = 0; n < 300; ++n) {
        aim_at_first_seen_enemy(env, a);
        const BodyStepInfo info = env.step(a.cont.data(), a.disc.data());
        kills += info.kills[0];
        if (info.episode_over) break;
    }
    int moved = 0, alive = 0;
    float max_shift = 0.0f;
    for (const auto& [s, p0] : start)
        if (w.alive[s]) {
            ++alive;
            const float m = (w.pos(s) - p0).length();
            max_shift = std::max(max_shift, m);
            moved += m > 0.01f;
        }
    std::printf("    60 dummies (%d standing, %d crouched, %d prone): %d killed by a scripted test driver in 30 s, "
                "%d of the rest shifted (at most %.2f m)\n", postures[0], postures[1], postures[2], kills, moved, max_shift);
    CHECK(kills > 0 && alive + kills == 60);
    CHECK(max_shift < 1.0f);  // no walking; units spawned overlapping are pushed apart by the sim's separation
    unit_registry().reset_to_builtin();
}

namespace {
// Test driver (verification only): agent i turns and aims at the unit in slot u and fires once the aim is on it.
void aim_at_slot(const BodyEnv& env, BodyActions& a, size_t i, int u) {
    const float* p = env.proprio() + i * kProprioCount;
    const float* e = env.entities() + static_cast<size_t>(u) * kEntityCount;
    const float dx = e[kEnX] - p[kPrPosX], dy = e[kEnY] - p[kPrPosY];
    const float rel = wrap_angle(std::atan2(dy, dx) - std::atan2(p[kPrHeadingSin], p[kPrHeadingCos]));
    const float tz = e[kEnZ] + (e[kEnStance] > 1.5f ? 0.15f : e[kEnStance] > 0.5f ? 0.72f : 1.18f);
    const float pitch = std::atan2(tz - (p[kPrGroundZ] + p[kPrEyeHeight] - 0.1f), std::sqrt(dx * dx + dy * dy));
    float* c = a.cont.data() + i * kContCount;
    c[kContAimYaw] = clamp(rel / kMaxAimYaw, -1.0f, 1.0f);
    c[kContAimPitch] = clamp(pitch / kMaxAimPitch, -1.0f, 1.0f);
    c[kContTurn] = std::fabs(rel) > 0.8f * kMaxAimYaw ? (rel > 0 ? 1.0f : -1.0f) : 0.0f;
    a.disc[i * kDiscCount + kDiscTrigger] = std::fabs(rel) < kMaxAimYaw && std::fabs(p[kPrAimYaw] - rel) < 0.05f;
}

BodyEnvConfig dummy_world(int agents, int dummies) {
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    BodyEnvConfig cfg;
    cfg.units = {{"german_rifleman_v1", agents}};
    cfg.one_side = true;
    cfg.dummies = dummies;
    cfg.spawn_extent = 0.4f;
    cfg.max_ticks = 4000;
    return cfg;
}
}  // namespace

TEST(body_env_kill_at_pays_the_target_kill_and_hands_over) {
    // KILL_AT: the target's slot is exported in the task row; hits on the target and its kill pay; then SURVIVE.
    BodyEnvConfig cfg = dummy_world(40, 40);
    BodyEnv env(cfg);
    World& w = env.world();
    const int S = env.slots();
    int s = -1, target = -1;  // an agent and a dummy 8-25 m from it that it sees
    for (int a = 0; a < S && s < 0; ++a) {
        if (!env.agent()[static_cast<size_t>(a)]) continue;
        for (size_t u = 0; u < w.slot_count() && s < 0; ++u) {
            if (!w.alive[u] || w.team_of[u] != 1 || unit_def(static_cast<UnitType>(w.type_of[u])).category == Category::Structure)
                continue;
            const float d = (w.pos(u) - w.pos(static_cast<size_t>(a))).length();
            if (d > 8.0f && d < 25.0f && w.unit_sees(static_cast<size_t>(a), u)) { s = a; target = static_cast<int>(u); }
        }
    }
    CHECK(s >= 0);
    if (s < 0) { unit_registry().reset_to_builtin(); return; }
    CHECK(env.set_kill_task(0, s, target));
    const size_t i = static_cast<size_t>(s);
    CHECK(static_cast<int>(env.task()[i * kTkCount + kTkTarget]) == target);
    CHECK(static_cast<int>(env.task()[i * kTkCount + kTkVerb]) == kTaskKillAt);
    const TaskReward& rw = cfg.task_reward[kTaskKillAt];
    BodyActions a(S);
    double sum = 0.0;
    int n = 0;
    for (; n < 400 && env.task_of(0, s).verb == kTaskKillAt; ++n) {
        std::fill(a.cont.begin(), a.cont.end(), 0.0f);
        std::fill(a.disc.begin(), a.disc.end(), 0);
        for (int k = 0; k < kTeams * S; ++k) a.disc[static_cast<size_t>(k) * kDiscCount + kDiscStance] = kStanceKeep;
        aim_at_slot(env, a, i, target);
        env.step(a.cont.data(), a.disc.data());
        sum += env.reward()[i];
    }
    const int hits = env.hits()[i];
    std::printf("    KILL_AT: target killed after %d steps with %d hits of %d shots; return %.3f\n", n, hits,
                env.shots()[i], sum);
    CHECK(env.task_of(0, s).verb == kTaskSurvive && env.tasks_done()[i] == 1 && !w.alive[static_cast<size_t>(target)]);
    CHECK(std::fabs(sum - (rw.target_kill + rw.hit * hits - rw.time * (n - 1))) < 0.01);  // the kill step pays no time
    CHECK(static_cast<int>(env.task()[i * kTkCount + kTkTarget]) == -1);
    CHECK(env.target_hits()[i] == hits);  // the driver only shot at its target
    unit_registry().reset_to_builtin();
}

TEST(body_env_engage_from_places_have_an_enemy_in_range) {
    // ENGAGE_FROM: the generator puts the place 10-60 m from the agent with an enemy 15-40 m from the place.
    BodyEnvConfig cfg = dummy_world(80, 80);
    cfg.tasks.p_engage_from = 1.0f;
    BodyEnv env(cfg);
    const World& w = env.world();
    const int S = env.slots();
    int given = 0, ok = 0, agents = 0;
    for (int s = 0; s < S; ++s) {
        if (!env.agent()[static_cast<size_t>(s)]) continue;
        ++agents;
        const AgentTask& tk = env.task_of(0, s);
        if (tk.verb != kTaskEngageFrom) continue;
        ++given;
        const float d = (tk.anchor - w.pos(static_cast<size_t>(s))).length();
        float nearest = 1e9f;
        for (size_t u = 0; u < w.slot_count(); ++u)
            if (w.alive[u] && w.team_of[u] == 1 && unit_def(static_cast<UnitType>(w.type_of[u])).category != Category::Structure)
                nearest = std::min(nearest, (w.pos(u) - tk.anchor).length());
        ok += d >= 10.0f && d <= 60.0f && nearest <= 40.0f && tk.radius == 5.0f;
    }
    std::printf("    ENGAGE_FROM: %d of %d agents got one, %d with the place and an enemy in range\n", given, agents, ok);
    CHECK(given >= agents * 3 / 4 && ok == given);
    unit_registry().reset_to_builtin();
}

TEST(body_env_engage_from_kills_pay_inside_the_area_only) {
    // The same kill pays nothing from outside the area and +kill once the agent has walked into it.
    auto run = [](bool go_inside, double* kill_reward, int* done) {
        BodyEnvConfig cfg = dummy_world(40, 40);
        BodyEnv env(cfg);
        World& w = env.world();
        const int S = env.slots();
        int s = -1, target = -1;
        for (int a = 0; a < S && s < 0; ++a) {
            if (!env.agent()[static_cast<size_t>(a)]) continue;
            for (size_t u = 0; u < w.slot_count() && s < 0; ++u) {
                if (!w.alive[u] || w.team_of[u] != 1 ||
                    unit_def(static_cast<UnitType>(w.type_of[u])).category == Category::Structure)
                    continue;
                const float d = (w.pos(u) - w.pos(static_cast<size_t>(a))).length();
                if (d > 14.0f && d < 25.0f && w.unit_sees(static_cast<size_t>(a), u)) { s = a; target = static_cast<int>(u); }
            }
        }
        if (s < 0) return false;
        const size_t i = static_cast<size_t>(s);
        const Vec2 p0 = w.pos(i), to_t = (w.pos(static_cast<size_t>(target)) - p0) * (1.0f / (w.pos(static_cast<size_t>(target)) - p0).length());
        // inside: a place 7 m towards the target (radius 5: walk ~2 m); outside: 30 m the other way
        const Vec2 place = go_inside ? p0 + to_t * 7.0f : w.map().nearest_passable(p0 - to_t * 30.0f, MoveClass::Foot);
        if (!env.set_task(0, s, kTaskEngageFrom, place, 5.0f)) return false;
        BodyActions a(S);
        *kill_reward = 0.0;
        for (int n = 0; n < 500 && w.alive[static_cast<size_t>(target)]; ++n) {
            std::fill(a.cont.begin(), a.cont.end(), 0.0f);
            std::fill(a.disc.begin(), a.disc.end(), 0);
            for (int k = 0; k < kTeams * S; ++k) a.disc[static_cast<size_t>(k) * kDiscCount + kDiscStance] = kStanceKeep;
            if (go_inside && !env.task_of(0, s).arrived) {  // walk to the place first (no firing)
                const float* pr = env.proprio() + i * kProprioCount;
                const Vec2 d = env.task_of(0, s).anchor - Vec2{pr[kPrPosX], pr[kPrPosY]};
                const float c = pr[kPrHeadingCos], sn = pr[kPrHeadingSin], l = std::max(d.length(), 1e-3f);
                a.cont[i * kContCount + kContMoveFwd] = (d.x * c + d.y * sn) / l;
                a.cont[i * kContCount + kContMoveLeft] = (-d.x * sn + d.y * c) / l;
            } else {
                aim_at_slot(env, a, i, target);
            }
            const int before = env.kills()[i];
            env.step(a.cont.data(), a.disc.data());
            if (env.kills()[i] > before) *kill_reward += env.reward()[i];
        }
        *done = env.tasks_done()[i];
        unit_registry().reset_to_builtin();
        return !w.alive[static_cast<size_t>(target)];
    };
    double out_r = 0.0, in_r = 0.0;
    int out_done = 0, in_done = 0;
    const bool out_ok = run(false, &out_r, &out_done), in_ok = run(true, &in_r, &in_done);
    std::printf("    ENGAGE_FROM: the kill step pays %.3f from outside (successes %d), %.3f from inside (successes %d)\n",
                out_r, out_done, in_r, in_done);
    CHECK(out_ok && in_ok);
    CHECK(out_r < 0.2 && out_done == 0);   // outside: only the time cost (and hits don't count either)
    CHECK(in_r > 0.8 && in_done == 1);     // inside: +1 for the kill (+0.1 for the hit)
    unit_registry().reset_to_builtin();
}

TEST(body_env_aim_command_is_one_committed_action_and_only_aiming_gives_precision) {
    // aim_command: arm = aim with a direction starts a commitment (actions ignored, proprio "aiming" = 1) that lasts
    // the swing plus aim_settle_hold; precision (aim_still) builds only while aimed; arm = nothing lowers the weapon.
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    BodyEnvConfig cfg;
    cfg.units = {{"german_rifleman_v1", 20}};
    cfg.one_side = true;
    cfg.aim_rate = true;
    cfg.body_arm = true;
    cfg.aim_command = true;
    BodyEnv env(cfg);
    int s = -1;
    for (int k = 0; k < env.slots() && s < 0; ++k) if (env.agent()[static_cast<size_t>(k)]) s = k;
    const size_t i = static_cast<size_t>(s);
    BodyActions a(env.slots());
    float* c = a.cont.data() + i * kContCount;
    int32_t* d = a.disc.data() + i * kDiscCount;
    auto pr = [&](int f) { return env.proprio()[i * kProprioCount + f]; };
    d[kDiscBody] = kBodyStand;
    d[kDiscArm] = kArmAim;
    c[kContAimYaw] = 0.5f;                       // aim 30 deg to the left
    env.step(a.cont.data(), a.disc.data());
    CHECK(pr(kPrAiming) == 1.0f);
    d[kDiscArm] = kArmNothing;                   // ignored while committed
    c[kContAimYaw] = -1.0f;
    c[kContTurn] = 1.0f;
    const float h0 = env.world().heading[i];
    int steps = 1;
    while (pr(kPrAiming) == 1.0f && steps < 40) { env.step(a.cont.data(), a.disc.data()); ++steps; }
    std::printf("    aim command: committed for %d steps, aimed at %.1f deg, held still %.2f s\n", steps,
                pr(kPrAimYaw) * 57.3f, pr(kPrAimStill));
    CHECK(steps >= 6 && steps <= 10);            // ~0.13 s swing + 0.6 s hold, at 0.1 s per step
    CHECK(std::fabs(pr(kPrAimYaw) - 0.5f * kMaxAimYaw) < 1e-3f);
    CHECK(pr(kPrAimStill) >= 0.59f && pr(kPrAimed) == 1.0f);
    CHECK(std::fabs(wrap_angle(env.world().heading[i] - h0)) < 1e-4f);  // the turn input was ignored
    // nothing: the weapon is lowered, precision is lost (the turn counts again)
    c[kContTurn] = 0.0f;
    env.step(a.cont.data(), a.disc.data());
    CHECK(pr(kPrAimStill) == 0.0f && pr(kPrAimed) == 0.0f && pr(kPrAiming) == 0.0f);
    for (int n = 0; n < 40 && pr(kPrCooldown) > 0.0f; ++n) env.step(a.cont.data(), a.disc.data());  // weapon down
    CHECK(pr(kPrAimStill) == 0.0f);
    // trigger straight after: a hip shot (almost no settle time)
    d[kDiscArm] = kArmTrigger;
    env.step(a.cont.data(), a.disc.data());
    std::printf("    hip shot: shots %d, aim still %.2f, cooldown %.2f, weapon ready %.2f\n", env.shots()[i],
                pr(kPrAimStill), pr(kPrCooldown), pr(kPrWeaponReady));
    CHECK(env.shots()[i] == 1 && pr(kPrAimStill) < 0.15f);
    unit_registry().reset_to_builtin();
}

TEST(body_env_simple_sights_raise_fire_drop_and_raise_after_reload) {
    // simple_sights (user decision 2026-11-29): raising takes 0.3 s and ignores the trigger meanwhile; once up, the
    // trigger fires an aimed shot; the shot drops the sights, and aim can't raise them again until the rifle reloaded.
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    BodyEnvConfig cfg;
    cfg.units = {{"german_rifleman_v1", 20}};
    cfg.one_side = true;
    cfg.body_arm = cfg.crosshair = cfg.simple_sights = true;
    BodyEnv env(cfg);
    int s = -1;
    for (int k = 0; k < env.slots() && s < 0; ++k) if (env.agent()[static_cast<size_t>(k)]) s = k;
    const size_t i = static_cast<size_t>(s);
    BodyActions a(env.slots());
    int32_t* d = a.disc.data() + i * kDiscCount;
    auto pr = [&](int f) { return env.proprio()[i * kProprioCount + f]; };
    d[kDiscBody] = kBodyStand;
    for (int n = 0; n < 40 && pr(kPrCooldown) > 0.0f; ++n) env.step(a.cont.data(), a.disc.data());
    d[kDiscArm] = kArmAim;
    env.step(a.cont.data(), a.disc.data());                    // raising: 1 of 3 steps
    d[kDiscArm] = kArmTrigger;                                 // ignored while raising: no shot, the raise goes on
    env.step(a.cont.data(), a.disc.data());
    CHECK(env.shots()[i] == 0 && pr(kPrAimed) == 0.0f);
    env.step(a.cont.data(), a.disc.data());
    CHECK(env.shots()[i] == 0 && pr(kPrAimed) == 1.0f);        // up after 0.3 s
    env.step(a.cont.data(), a.disc.data());                    // up: the trigger fires an aimed shot
    CHECK(env.shots()[i] == 1);
    d[kDiscArm] = kArmAim;
    env.step(a.cont.data(), a.disc.data());                    // the shot dropped the sights; reloading: can't raise
    const float down_while_reloading = pr(kPrAiming);
    int steps = 0;
    while (pr(kPrAimed) == 0.0f && steps < 40) { env.step(a.cont.data(), a.disc.data()); ++steps; }
    std::printf("    simple sights: after the shot raise progress %.2f while reloading; up again after %d steps\n",
                down_while_reloading, steps + 1);
    CHECK(down_while_reloading == 0.0f);
    CHECK(steps + 1 >= 18 && steps + 1 <= 24);                 // 1.8 s reload (+-10%) then 0.3 s raise
    unit_registry().reset_to_builtin();
}

TEST(body_env_ads_turn_scale_slows_turn_and_pitch_once_the_sights_are_up) {
    // ads_turn_scale (user decision 2026-11-29, px6): full rates while raising, the scaled rates once the sights are up
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    BodyEnvConfig cfg;
    cfg.units = {{"german_rifleman_v1", 20}};
    cfg.one_side = true;
    cfg.body_arm = cfg.crosshair = cfg.simple_sights = true;
    cfg.ads_turn_scale = 1.0f / 6.0f;
    BodyEnv env(cfg);
    int s = -1;
    for (int k = 0; k < env.slots() && s < 0; ++k) if (env.agent()[static_cast<size_t>(k)]) s = k;
    const size_t i = static_cast<size_t>(s);
    BodyActions a(env.slots());
    float* c = a.cont.data() + i * kContCount;
    int32_t* d = a.disc.data() + i * kDiscCount;
    auto pr = [&](int f) { return env.proprio()[i * kProprioCount + f]; };
    const UnitDef& ud = unit_def(static_cast<UnitType>(env.world().type_of[i]));
    d[kDiscBody] = kBodyStand;
    for (int n = 0; n < 40 && pr(kPrCooldown) > 0.0f; ++n) env.step(a.cont.data(), a.disc.data());   // reloaded
    d[kDiscArm] = kArmAim;
    c[kContTurn] = 0.5f;
    float h0 = env.world().heading[i];
    env.step(a.cont.data(), a.disc.data());                    // raising: full rate
    const float raising = wrap_angle(env.world().heading[i] - h0);
    c[kContTurn] = 0.0f;
    env.step(a.cont.data(), a.disc.data());
    env.step(a.cont.data(), a.disc.data());
    CHECK(pr(kPrAimed) == 1.0f);
    c[kContTurn] = 0.5f;
    c[kContAimPitch] = 1.0f;
    h0 = env.world().heading[i];
    const float p0 = pr(kPrAimPitch);
    env.step(a.cont.data(), a.disc.data());                    // up: 1/6 of the rates
    const float up = wrap_angle(env.world().heading[i] - h0), pitched = pr(kPrAimPitch) - p0;
    std::printf("    ads turn scale: turned %.4f rad raising, %.4f up (expected %.4f); pitch %.4f (expected %.4f)\n",
                raising, up, 0.25f * ud.turn_rate * 0.1f / 6.0f, pitched, 0.15f / 6.0f);
    CHECK(std::fabs(raising - 0.25f * ud.turn_rate * 0.1f) < 0.02f);
    CHECK(std::fabs(up - 0.25f * ud.turn_rate * 0.1f / 6.0f) < 0.004f);
    CHECK(std::fabs(pitched - 0.15f / 6.0f) < 0.003f);
    CHECK(pr(kPrAimed) == 1.0f);                               // turning doesn't drop the sights
    unit_registry().reset_to_builtin();
}

TEST(body_env_crosshair_turns_aims_down_sights_and_fires_anywhere) {
    // crosshair: no aim yaw offset; turn and look pitch are rates (a * |a|) in every mode; arm = aim raises the sights
    // standing still (ads_raise 0.3 s), aim or trigger keep them up, nothing / moving lowers them; precision (aimed)
    // only with the sights up; trigger fires without them (hip).
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    BodyEnvConfig cfg;
    cfg.units = {{"german_rifleman_v1", 20}};
    cfg.one_side = true;
    cfg.body_arm = true;
    cfg.crosshair = true;
    BodyEnv env(cfg);
    int s = -1;
    for (int k = 0; k < env.slots() && s < 0; ++k) if (env.agent()[static_cast<size_t>(k)]) s = k;
    const size_t i = static_cast<size_t>(s);
    BodyActions a(env.slots());
    float* c = a.cont.data() + i * kContCount;
    int32_t* d = a.disc.data() + i * kDiscCount;
    auto pr = [&](int f) { return env.proprio()[i * kProprioCount + f]; };
    const UnitDef& ud = unit_def(static_cast<UnitType>(env.world().type_of[i]));
    // turning at half input while raising the sights: 0.5 * |0.5| * turn rate * 0.1 s, the sights still come up
    d[kDiscBody] = kBodyStand;
    d[kDiscArm] = kArmAim;
    c[kContAimYaw] = 1.0f;                       // ignored: no aim offset
    c[kContTurn] = 0.5f;
    const float h0 = env.world().heading[i];
    env.step(a.cont.data(), a.disc.data());
    const float turned = wrap_angle(env.world().heading[i] - h0);
    std::printf("    crosshair: turned %.3f rad (expected %.3f), aiming %.2f, aim yaw %.3f\n", turned,
                0.25f * ud.turn_rate * 0.1f, pr(kPrAiming), pr(kPrAimYaw));
    CHECK(std::fabs(turned - 0.25f * ud.turn_rate * 0.1f) < 0.02f);
    CHECK(pr(kPrAimYaw) == 0.0f);
    CHECK(pr(kPrAiming) > 0.3f && pr(kPrAiming) < 0.4f && pr(kPrAimed) == 0.0f);
    c[kContTurn] = 0.0f;
    env.step(a.cont.data(), a.disc.data());
    env.step(a.cont.data(), a.disc.data());
    CHECK(pr(kPrAiming) == 1.0f && pr(kPrAimed) == 1.0f);       // up after 0.3 s
    // look pitch: full input = 1 * 1.5 rad/s * 0.1 s, clamped at 15 deg
    c[kContAimPitch] = 1.0f;
    env.step(a.cont.data(), a.disc.data());
    CHECK(std::fabs(pr(kPrAimPitch) - 0.15f) < 0.02f);
    env.step(a.cont.data(), a.disc.data());
    CHECK(std::fabs(pr(kPrAimPitch) - kMaxAimPitch) < 1e-3f);
    c[kContAimPitch] = 0.0f;
    // trigger keeps the sights up and fires an aimed shot
    for (int n = 0; n < 40 && pr(kPrCooldown) > 0.0f; ++n) env.step(a.cont.data(), a.disc.data());
    d[kDiscArm] = kArmTrigger;
    env.step(a.cont.data(), a.disc.data());
    CHECK(env.shots()[i] == 1 && pr(kPrAimed) == 1.0f);
    // walking lowers them, and aim can't raise them on the move
    d[kDiscBody] = kBodyWalk;
    d[kDiscArm] = kArmAim;
    c[kContMoveFwd] = 1.0f;
    env.step(a.cont.data(), a.disc.data());
    CHECK(pr(kPrAiming) == 0.0f && pr(kPrAimed) == 0.0f);
    // standing again, trigger without the sights: a hip shot (no precision)
    d[kDiscBody] = kBodyStand;
    c[kContMoveFwd] = 0.0f;
    d[kDiscArm] = kArmNothing;
    for (int n = 0; n < 60 && (pr(kPrCooldown) > 0.0f || pr(kPrWeaponReady) < 1.0f); ++n)
        env.step(a.cont.data(), a.disc.data());
    const int shots = env.shots()[i];
    d[kDiscArm] = kArmTrigger;
    env.step(a.cont.data(), a.disc.data());
    std::printf("    crosshair: hip shot fired %d, aimed %.0f\n", env.shots()[i] - shots, pr(kPrAimed));
    CHECK(env.shots()[i] == shots + 1 && pr(kPrAimed) == 0.0f && pr(kPrAiming) == 0.0f);
    unit_registry().reset_to_builtin();
}

TEST(body_env_crouch_walk_run_steer_and_strafe_speed) {
    // User decisions 2026-11-29: crouch walk = a 7th body option (move crouched, no posture change from crouch, weapon
    // kept up); run_steer: running is forward only, steered by turning; strafe_speed: sideways / backwards slower.
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    BodyEnvConfig cfg;
    cfg.units = {{"german_rifleman_v1", 2}};
    cfg.one_side = true;
    cfg.body_arm = cfg.crosshair = cfg.crouch_walk = cfg.run_steer = true;
    cfg.strafe_speed = 0.6f;
    BodyEnv env(cfg);
    int s = -1;
    for (int k = 0; k < env.slots() && s < 0; ++k) if (env.agent()[static_cast<size_t>(k)]) s = k;
    const size_t i = static_cast<size_t>(s);
    BodyActions a(env.slots());
    float* c = a.cont.data() + i * kContCount;
    int32_t* d = a.disc.data() + i * kDiscCount;
    auto pr = [&](int f) { return env.proprio()[i * kProprioCount + f]; };
    auto run_for = [&](int n) { for (int k = 0; k < n; ++k) env.step(a.cont.data(), a.disc.data()); };
    d[kDiscBody] = kBodyCrouch;
    run_for(15);                                               // 0.95 s down
    CHECK(pr(kPrCrouch) == 1.0f && pr(kPrStanceChange) == 0.0f && pr(kPrModeCrouch) == 1.0f);
    d[kDiscBody] = kBodyCrouchWalk;
    c[kContMoveFwd] = 1.0f;
    env.step(a.cont.data(), a.disc.data());
    CHECK(pr(kPrStanceChange) == 0.0f && pr(kPrModeCrouchWalk) == 1.0f);  // same posture: no change
    run_for(5);
    const float fwd = pr(kPrVelFwd);
    CHECK(pr(kPrCrouch) == 1.0f && pr(kPrWeaponReady) == 1.0f);
    c[kContMoveFwd] = 0.0f;
    c[kContMoveLeft] = 1.0f;
    run_for(5);
    const float side = pr(kPrVelLeft);
    c[kContMoveLeft] = 0.0f;
    c[kContMoveFwd] = -1.0f;
    run_for(5);
    const float back = -pr(kPrVelFwd);
    d[kDiscBody] = kBodyRun;                                   // crouch -> stand 0.9 s, then run
    c[kContMoveFwd] = -1.0f;
    run_for(12);
    const float run_back = std::fabs(pr(kPrVelFwd)) + std::fabs(pr(kPrVelLeft));
    c[kContMoveFwd] = 1.0f;
    c[kContMoveLeft] = 1.0f;                                   // clipped to (0.71, 0.71): the left part is ignored
    run_for(5);
    const float run_fwd = pr(kPrVelFwd), run_left = pr(kPrVelLeft);
    std::printf("    crouch walk fwd %.2f side %.2f back %.2f m/s; run back %.2f, run fwd+left %.2f / %.2f m/s\n",
                fwd, side, back, run_back, run_fwd, run_left);
    CHECK(fwd > 0.9f && fwd < 1.4f);                           // 0.35 x 3.5 m/s
    CHECK(std::fabs(side / fwd - 0.6f) < 0.1f && std::fabs(back / fwd - 0.6f) < 0.1f);
    CHECK(run_back < 0.05f);
    CHECK(run_fwd > 2.0f && std::fabs(run_left) < 0.05f);      // 0.71 x 3.5 m/s forward
    // crouch_walk off: the 7th option is clamped to prone
    BodyEnvConfig cfg2 = cfg;
    cfg2.crouch_walk = false;
    BodyEnv env2(cfg2);
    BodyActions a2(env2.slots());
    a2.disc[i * kDiscCount + kDiscBody] = kBodyCrouchWalk;
    env2.step(a2.cont.data(), a2.disc.data());
    CHECK(env2.proprio()[i * kProprioCount + kPrModeProne] == 1.0f);
    unit_registry().reset_to_builtin();
}

TEST(body_env_attack_area_generator_puts_an_enemy_inside) {
    BodyEnvConfig cfg = dummy_world(80, 80);
    cfg.tasks.p_attack_area = 1.0f;
    BodyEnv env(cfg);
    const World& w = env.world();
    const int S = env.slots();
    int given = 0, ok = 0, agents = 0;
    for (int s = 0; s < S; ++s) {
        if (!env.agent()[static_cast<size_t>(s)]) continue;
        ++agents;
        const AgentTask& tk = env.task_of(0, s);
        if (tk.verb != kTaskAttackArea) continue;
        ++given;
        const float d = (tk.anchor - w.pos(static_cast<size_t>(s))).length();
        int inside = 0;
        for (size_t u = 0; u < w.slot_count(); ++u)
            if (w.alive[u] && w.team_of[u] == 1 && unit_def(static_cast<UnitType>(w.type_of[u])).category != Category::Structure)
                inside += (w.pos(u) - tk.anchor).length() <= tk.radius;
        ok += inside >= 1 && tk.radius >= 5.0f && tk.radius <= 15.0f && d >= 10.0f - 7.5f && d <= 40.0f + 7.5f;
    }
    std::printf("    ATTACK_AREA: %d of %d agents got one, %d with an enemy inside a 5-15 m area 10-40 m away\n", given,
                agents, ok);
    CHECK(given >= agents * 3 / 4 && ok == given);
    unit_registry().reset_to_builtin();
}

TEST(body_env_attack_area_pays_kills_inside_the_area_only) {
    // The same kill pays +kill (and counts as success) when the victim is inside the task's area, nothing otherwise.
    auto run = [](bool target_inside, double* kill_reward, int* done, double* idle_cost) {
        BodyEnvConfig cfg = dummy_world(40, 40);
        BodyEnv env(cfg);
        World& w = env.world();
        const int S = env.slots();
        int s = -1, target = -1;
        for (int a = 0; a < S && s < 0; ++a) {
            if (!env.agent()[static_cast<size_t>(a)]) continue;
            for (size_t u = 0; u < w.slot_count() && s < 0; ++u) {
                if (!w.alive[u] || w.team_of[u] != 1 ||
                    unit_def(static_cast<UnitType>(w.type_of[u])).category == Category::Structure)
                    continue;
                const float d = (w.pos(u) - w.pos(static_cast<size_t>(a))).length();
                if (d > 8.0f && d < 20.0f && w.unit_sees(static_cast<size_t>(a), u)) { s = a; target = static_cast<int>(u); }
            }
        }
        if (s < 0) return false;
        const size_t i = static_cast<size_t>(s);
        const Vec2 tp = w.pos(static_cast<size_t>(target));
        const Vec2 centre = target_inside ? tp + Vec2{1.0f, 0.0f} : tp + Vec2{0.0f, 25.0f};
        if (!env.set_task(0, s, kTaskAttackArea, centre, 6.0f)) return false;
        BodyActions a(S);
        *kill_reward = 0.0;
        for (int k = 0; k < kTeams * S; ++k) a.disc[static_cast<size_t>(k) * kDiscCount + kDiscStance] = kStanceKeep;
        env.step(a.cont.data(), a.disc.data());          // one idle step: the time cost
        *idle_cost = -env.reward()[i];
        for (int n = 0; n < 500 && w.alive[static_cast<size_t>(target)]; ++n) {
            std::fill(a.cont.begin(), a.cont.end(), 0.0f);
            std::fill(a.disc.begin(), a.disc.end(), 0);
            for (int k = 0; k < kTeams * S; ++k) a.disc[static_cast<size_t>(k) * kDiscCount + kDiscStance] = kStanceKeep;
            aim_at_slot(env, a, i, target);
            const int before = env.kills()[i];
            env.step(a.cont.data(), a.disc.data());
            if (env.kills()[i] > before) *kill_reward += env.reward()[i];
        }
        *done = env.tasks_done()[i];
        unit_registry().reset_to_builtin();
        return !w.alive[static_cast<size_t>(target)];
    };
    double out_r = 0.0, in_r = 0.0, idle_in = 0.0, idle_out = 0.0;
    int out_done = 0, in_done = 0;
    const bool out_ok = run(false, &out_r, &out_done, &idle_out), in_ok = run(true, &in_r, &in_done, &idle_in);
    std::printf("    ATTACK_AREA: kill step pays %.3f outside (successes %d), %.3f inside (successes %d); idle %.4f\n",
                out_r, out_done, in_r, in_done, -idle_in);
    CHECK(out_ok && in_ok);
    CHECK(out_r < 0.2 && out_done == 0);
    CHECK(in_r > 0.8 && in_done == 1);
    CHECK(std::fabs(idle_in + 0.002) < 1e-6);  // v2: the survival bonus, no time cost
    unit_registry().reset_to_builtin();
}

TEST(body_env_attack_area_ends_on_its_budget_or_when_cleared) {
    // ATTACK_AREA v2 (user decision 2026-11-29): the task hands over to SURVIVE when its step budget is spent, or (with
    // attack_end_cleared) when no live enemy is left inside the area; area_enemies / area_kills are the readouts.
    BodyEnvConfig cfg = dummy_world(40, 40);
    cfg.tasks.attack_budget_s = 1.0f;
    cfg.tasks.attack_end_cleared = true;
    BodyEnv env(cfg);
    World& w = env.world();
    const int S = env.slots();
    int s = -1, target = -1;
    for (int a = 0; a < S && s < 0; ++a) {
        if (!env.agent()[static_cast<size_t>(a)]) continue;
        for (size_t u = 0; u < w.slot_count() && s < 0; ++u) {
            if (!w.alive[u] || w.team_of[u] != 1 || unit_def(static_cast<UnitType>(w.type_of[u])).category == Category::Structure)
                continue;
            const float d = (w.pos(u) - w.pos(static_cast<size_t>(a))).length();
            if (d > 8.0f && d < 20.0f) { s = a; target = static_cast<int>(u); }
        }
    }
    CHECK(s >= 0);
    if (s < 0) return;
    const size_t i = static_cast<size_t>(s);
    BodyActions a(S);
    for (int k = 0; k < kTeams * S; ++k) a.disc[static_cast<size_t>(k) * kDiscCount + kDiscStance] = kStanceKeep;
    // budget: an area with an enemy in it, nobody shoots; 1 s = 10 control steps
    CHECK(env.set_task(0, s, kTaskAttackArea, w.pos(static_cast<size_t>(target)), 3.0f));
    const int enemies = env.area_enemies()[i];
    int steps = 0;
    while (env.task_of(0, s).verb == kTaskAttackArea && steps < 30) { env.step(a.cont.data(), a.disc.data()); ++steps; }
    std::printf("    ATTACK_AREA budget 1 s: handed over after %d steps; %d enemies inside at issue\n", steps, enemies);
    CHECK(enemies >= 1);
    CHECK(steps >= 9 && steps <= 11);
    CHECK(env.task_of(0, s).verb == kTaskSurvive);
    // cleared: an area with no enemy in it ends at once
    CHECK(env.set_task(0, s, kTaskAttackArea, w.pos(i) + Vec2{0.0f, 30.0f}, 1.0f));
    if (env.area_enemies()[i] == enemies) {
        env.step(a.cont.data(), a.disc.data());
        CHECK(env.task_of(0, s).verb == kTaskSurvive);
    }
    unit_registry().reset_to_builtin();
}

TEST(aimed_spread_scales_the_shot_spread_with_the_sights_up) {
    // ads_spread (user decision 2026-11-29): with the sights up, a settled shot's spread is multiplied by it. Duels in
    // the open at 20 m, shooter aimed and held still 1.5 s: 0.5 hits a standing rifleman far more often than 1.0
    // (Monte Carlo with the hitboxes: 17% -> 43% for the v1 rifle).
    auto rate = [](float mult, int* trials_out) {
        int hits = 0, trials = 0;
        for (int i = 0; i < 600 && trials < 200; ++i) {
            World d;
            d.new_game(static_cast<uint32_t>(3000 + i));
            const GameMap& m = d.map();
            const Vec2 a = m.nearest_passable(m.hq_site(0) + Vec2{-40.0f, -30.0f}, MoveClass::Foot);
            const Vec2 b = a + Vec2{0.0f, -20.0f};
            bool open = true;
            for (float t = -1.0f; t <= 35.0f; t += 0.5f) {
                const Terrain tt = m.terrain_at(a + Vec2{0.0f, -t});
                if (tt == Terrain::Forest || tt == Terrain::Building || tt == Terrain::Water) { open = false; break; }
            }
            if (!open) continue;
            const UnitId shooter = d.spawn(UnitType::Rifleman, 0, a, -kPi * 0.5f);
            d.spawn(UnitType::Rifleman, 1, b, kPi * 0.5f);
            d.set_controlled(shooter, true);
            const float dz = (m.surface_height(b) + 1.18f) - (m.surface_height(a) + 1.45f);
            UnitControl uc;
            uc.aim_gated = uc.aimed = true;
            uc.aimed_spread = mult;
            uc.aim_pitch = std::atan2(dz, 20.0f);
            bool done = false;
            for (int k = 0; k < 4 * kTickRate && !done; ++k) {
                uc.trigger = k >= 30;  // 1.5 s held still with the sights up
                d.set_control(shooter, uc);
                d.tick();
                for (auto& s : d.drain_shots()) {
                    if (dist(s.from, a) < 1.0f) {
                        hits += s.outcome == ShotOutcome::Kill || s.outcome == ShotOutcome::Hit;
                        ++trials;
                        done = true;
                        break;
                    }
                }
            }
        }
        *trials_out = trials;
        return trials ? static_cast<float>(hits) / static_cast<float>(trials) : 0.0f;
    };
    int n1 = 0, n2 = 0;
    const float full = rate(1.0f, &n1), half = rate(0.5f, &n2);
    std::printf("    aimed first-shot hit rate at 20 m: %.2f (spread x1, %d duels), %.2f (x0.5, %d duels)\n", full, n1,
                half, n2);
    CHECK(n1 >= 100 && n2 >= 100);
    CHECK(half > 1.6f * full);
}

TEST(body_env_geodesic_goes_around_walls) {
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", 20}};
    BodyEnv env(cfg);
    const int s = agent_with_open_ground_ahead(env, 14.0f);
    CHECK(s >= 0);
    if (s < 0) return;
    World& w = env.world();
    const Vec2 p0 = w.pos(static_cast<size_t>(s)), f = dir_from_angle(w.heading[static_cast<size_t>(s)]);
    const Vec2 goal = p0 + f * 10.0f;
    CHECK(env.set_task(0, s, kTaskMoveTo, goal, 3.0f));
    const float open = env.task_of(0, s).d0;
    Prop pr{Prop::Wall, p0.x + f.x * 5.0f, p0.y + f.y * 5.0f, 24.0f, 0.5f, 1.0f, w.heading[static_cast<size_t>(s)] + 0.5f * kPi};
    w.add_cover(pr);
    env.refresh_map();  // the goal handed out before keeps its task; its field is recomputed
    const float kept = env.task_of(0, s).d_prev;
    CHECK(env.set_task(0, s, kTaskMoveTo, goal, 3.0f));
    const float around = env.task_of(0, s).d0;
    std::printf("    walking distance 10 m ahead: %.1f m open, %.1f m behind a 24 m wall\n", open, around);
    CHECK(open < 11.5f && around > 22.0f && std::fabs(kept - around) < 1e-3f);
    CHECK(!env.set_task(0, s, kTaskMoveTo, Vec2{pr.x, pr.y}, 3.0f));  // a goal inside the wall is refused
}

TEST(body_env_survive_costs_time_outside_the_area) {
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", 10}};
    BodyEnv env(cfg);
    int s = -1;
    for (int k = 0; k < env.slots() && s < 0; ++k)
        if (env.agent()[k]) s = k;
    const Vec2 p = env.world().pos(static_cast<size_t>(s));
    CHECK(env.set_task(0, s, kTaskSurvive, p + Vec2{15.0f, 0.0f}, 10.0f));  // 5 m outside a 10 m area
    BodyActions a(env.slots());
    for (int i = 0; i < kTeams * env.slots(); ++i) a.disc[static_cast<size_t>(i) * kDiscCount + kDiscStance] = kStanceKeep;
    env.step(a.cont.data(), a.disc.data());
    const TaskReward& rw = cfg.task_reward[kTaskSurvive];
    CHECK(std::fabs(env.reward()[s] - (rw.alive - rw.outside * 0.5f)) < 1e-6f);
    CHECK(env.task()[static_cast<size_t>(s) * kTkCount + kTkElapsed] > 0.09f);
}

// ---------------------------------------------------------------- data files (JSON)

TEST(json_parser) {
    std::string err;
    Json j = Json::parse(R"({"a": 1.5, "b": [true, false, null, "x\"yé\n"], "c": {"d": -2e3}})", &err);
    CHECK(err.empty() && j.is_object());
    CHECK(j.get_num("a", 0) == 1.5);
    CHECK(j["b"].size() == 4 && j["b"][0].boolean() && !j["b"][1].boolean(true) && j["b"][2].is_null());
    CHECK(j["b"][3].str() == "x\"y\xc3\xa9\n");
    CHECK(j["c"].get_num("d", 0) == -2000.0);
    CHECK(j["missing"]["deeper"].num(7.0) == 7.0);  // missing keys are Null, accessors fall back
    for (const char* bad : {"{", "[1,]", "{\"a\" 1}", "tru", "\"unterminated", "{} x"}) {
        std::string e;
        CHECK(Json::parse(bad, &e).is_null());
        CHECK(!e.empty());
    }
}

TEST(unit_types_load_from_game_data) {
    std::vector<std::string> errors;
    const int n = load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    CHECK(errors.empty());
    CHECK(n == 10 && unit_type_count() == 10);
    // Same order as GameData.register() in Godot: sorted by key.
    for (int i = 1; i < unit_type_count(); ++i)
        CHECK(unit_def(static_cast<UnitType>(i - 1)).key < unit_def(static_cast<UnitType>(i)).key);
    const int id = unit_registry().find("german_rifleman_v1");
    CHECK(id >= 0);
    if (id >= 0) {
        const UnitDef& d = unit_def(static_cast<UnitType>(id));
        CHECK(d.has_stances() && d.prone.available && d.crouch.available);
        CHECK(std::fabs(d.prone.height - 0.3f) < 1e-6f && std::fabs(d.prone.enter_time - 2.05f) < 1e-6f);
        CHECK(std::fabs(d.weapon.range - 34.0f) < 1e-6f && d.weapon.cls == WeaponClass::SmallArms);
        CHECK(std::fabs(d.ready_time - 0.45f) < 1e-6f && d.cost_manpower == 60.0f);
    }
    unit_registry().reset_to_builtin();  // other tests use the built-in types
}

// ---------------------------------------------------------------- body control + aimed 3D rays (M3 E1)

namespace {

// An open, nearly flat lane from `p` along +x of length `len` (grass/field/road, no props within 4 m).
bool find_open_lane(const World& w, float len, Vec2* out) {
    const GameMap& m = w.map();
    for (float y0 = 20.0f; y0 < m.world_h() - 20.0f; y0 += 6.0f)
        for (float x0 = 20.0f; x0 + len < m.world_w() - 20.0f; x0 += 6.0f) {
            bool ok = true;
            for (int t = 0; t < kTeams; ++t) ok = ok && dist(m.hq_site(t), {x0 + 0.5f * len, y0}) > 70.0f;  // HQs fire
            const float h0 = m.ground_height({x0, y0});
            for (float dx = -2.0f; dx <= len + 2.0f && ok; dx += 1.0f)
                for (float dy = -3.0f; dy <= 3.0f && ok; dy += 1.0f) {
                    const Vec2 q{x0 + dx, y0 + dy};
                    const Terrain tt = m.terrain_at(q);
                    ok = (tt == Terrain::Grass || tt == Terrain::Field || tt == Terrain::Road) &&
                         std::fabs(m.ground_height(q) - h0) < 0.3f;
                }
            for (const Prop& pr : m.props())
                if (ok && pr.x > x0 - 6 && pr.x < x0 + len + 6 && std::fabs(pr.y - y0) < 6) ok = false;
            if (ok) { *out = {x0, y0}; return true; }
        }
    return false;
}

// Ray from shooter slot s's muzzle to a point `z_above` metres over target slot t's ground position.
World::RayHit ray_at(World& w, size_t s, size_t t, float z_above, float yaw_offset = 0.0f, float fwd = 0.0f) {
    const float o[3] = {w.x[s], w.y[s], w.map().surface_height(w.pos(s)) + w.muzzle_height(s)};
    const Vec2 tp = w.pos(t) + dir_from_angle(w.heading[t]) * fwd;
    float d[3] = {tp.x - o[0], tp.y - o[1], w.map().surface_height(w.pos(t)) + z_above - o[2]};
    const float yaw = std::atan2(d[1], d[0]) + yaw_offset, hl = std::sqrt(d[0] * d[0] + d[1] * d[1]);
    d[0] = std::cos(yaw) * hl;
    d[1] = std::sin(yaw) * hl;
    const float l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    for (float& v : d) v /= l;
    return w.trace_ray(o, d, 60.0f, s, false);
}

}  // namespace

TEST(controlled_units_ignore_orders_and_hold_fire) {
    World w;
    w.new_game(11, false);
    Vec2 p;
    CHECK(find_open_lane(w, 20.0f, &p));
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const UnitId a = w.spawn(rif, 0, p, 0.0f), b = w.spawn(rif, 1, p + Vec2{12.0f, 0.0f}, kPi);
    w.set_controlled(a, true);
    w.set_controlled(b, true);
    w.submit(make_cmd(CommandType::Move, 0, {a}, p + Vec2{0.0f, 30.0f}));
    w.refresh_visibility();
    size_t shots = 0;
    for (int i = 0; i < 60; ++i) { w.tick(); shots += w.drain_shots().size(); }
    CHECK(shots == 0);                                   // enemies 12 m apart, nobody pulls the trigger
    CHECK((w.pos(static_cast<size_t>(w.slot_of(a))) - p).length() < 0.5f);  // the Move order was ignored
}

TEST(body_control_walk_strafe_turn) {
    World w;
    w.new_game(12, false);
    Vec2 p;
    CHECK(find_open_lane(w, 30.0f, &p));
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const UnitId id = w.spawn(rif, 0, p, 0.0f);
    const size_t s = static_cast<size_t>(w.slot_of(id));
    const UnitDef& d = unit_def(rif);
    w.set_controlled(id, true);
    const float tm = w.map().speed_mult(w.map().cell_x(p.x), w.map().cell_y(p.y), MoveClass::Foot);
    UnitControl c;
    c.move = {1.0f, 0.0f};
    w.set_control(id, c);
    for (int i = 0; i < kTickRate; ++i) w.tick();       // 1 s of walking forward (+x)
    CHECK(std::fabs((w.x[s] - p.x) - 0.45f * d.speed * tm) < 0.15f);
    CHECK(std::fabs(w.y[s] - p.y) < 0.05f);
    c.move = {0.0f, 1.0f};                               // strafe left = +y when facing +x
    const float y0 = w.y[s];
    w.set_control(id, c);
    for (int i = 0; i < kTickRate; ++i) w.tick();
    CHECK(w.y[s] - y0 > 0.3f * d.speed * tm);
    c.move = {};
    c.turn = 0.1f;
    const float h0 = w.heading[s];
    w.set_control(id, c);
    for (int i = 0; i < 10; ++i) w.tick();
    CHECK(std::fabs(wrap_angle(w.heading[s] - h0) - 0.1f * d.turn_rate * 10 * kDt) < 1e-3f);
}

TEST(solid_bodies_block_controlled_soldiers) {
    // User decision 2026-12-02: with solid bodies a controlled soldier can't walk into another unit (it stops at the
    // bodies' spacing, as at a wall) and may walk away; without, it shoves the other one along.
    for (const bool solid : {false, true}) {
        World w;
        w.new_game(12, false);
        w.set_solid_bodies(solid);
        Vec2 p;
        CHECK(find_open_lane(w, 30.0f, &p));
        const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
        const UnitId ia = w.spawn(rif, 0, p, 0.0f), ib = w.spawn(rif, 0, p + Vec2{4.0f, 0.0f}, 0.0f);
        const size_t a = static_cast<size_t>(w.slot_of(ia)), b = static_cast<size_t>(w.slot_of(ib));
        w.set_controlled(ia, true);
        w.set_controlled(ib, true);
        w.refresh_visibility();
        UnitControl c;
        c.move = {1.0f, 0.0f};
        w.set_control(ia, c);
        for (int i = 0; i < 5 * kTickRate; ++i) w.tick();                // 5 s walking at the other (~6 m free)
        const float gap = (w.pos(b) - w.pos(a)).length(), spacing = 2.0f * unit_def(rif).radius + 0.2f;
        std::printf("    solid %d: walked %.2f m, gap %.2f m (spacing %.2f), other moved %.2f m, bump %d\n", solid,
                    w.x[a] - p.x, gap, spacing, (w.pos(b) - (p + Vec2{4.0f, 0.0f})).length(), w.bump[a]);
        if (solid) {
            CHECK(gap >= spacing - 0.05f && (w.pos(b) - (p + Vec2{4.0f, 0.0f})).length() < 0.05f);
            CHECK((w.bump[a] & World::kBumpUnit) && (w.bump[a] & World::kBumpBlocked));
            c.move = {-1.0f, 0.0f};                                      // walking away is allowed
            w.set_control(ia, c);
            const float x0 = w.x[a];
            for (int i = 0; i < kTickRate; ++i) w.tick();
            CHECK(x0 - w.x[a] > 0.3f && !(w.bump[a] & World::kBumpBlocked));
        } else {
            CHECK(w.x[a] - p.x > 4.0f && (w.pos(b) - (p + Vec2{4.0f, 0.0f})).length() > 1.0f);   // shoved along
        }
    }
}


TEST(stance_follows_control_and_prone_crawls) {
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    World w;
    w.new_game(13, false);
    Vec2 p;
    CHECK(find_open_lane(w, 20.0f, &p));
    const auto gr = static_cast<UnitType>(unit_registry().find("german_rifleman_v1"));
    const UnitId id = w.spawn(gr, 0, p, 0.0f);
    const size_t s = static_cast<size_t>(w.slot_of(id));
    w.set_controlled(id, true);
    UnitControl c;
    c.stance = Stance::Prone;
    w.set_control(id, c);
    const int enter = static_cast<int>(std::ceil(unit_def(gr).prone.enter_time / kDt)) + 2;
    for (int i = 0; i < enter; ++i) w.tick();
    CHECK(w.stance[s] == static_cast<uint8_t>(Stance::Prone));
    CHECK(w.muzzle_height(s) < 0.3f);
    const float x0 = w.x[s];
    c.move = {1.0f, 0.0f};
    w.set_control(id, c);
    for (int i = 0; i < kTickRate; ++i) w.tick();
    const float tm = w.map().speed_mult(w.map().cell_x(p.x), w.map().cell_y(p.y), MoveClass::Foot);
    CHECK(std::fabs((w.x[s] - x0) - 0.15f * unit_def(gr).speed * tm) < 0.1f);  // crawling
    unit_registry().reset_to_builtin();
}

TEST(aimed_rays_hit_the_part_aimed_at) {
    std::vector<std::string> errors;
    load_unit_types_dir(std::string(SF_SOURCE_DIR) + "/game/data/units", &errors);
    World w;
    w.new_game(14, false);
    Vec2 p;
    CHECK(find_open_lane(w, 25.0f, &p));
    const auto gr = static_cast<UnitType>(unit_registry().find("german_rifleman_v1"));
    const size_t a = static_cast<size_t>(w.slot_of(w.spawn(gr, 0, p, 0.0f)));
    const size_t b = static_cast<size_t>(w.slot_of(w.spawn(gr, 1, p + Vec2{20.0f, 0.0f}, kPi * 0.5f)));
    w.refresh_visibility();  // rebuilds the spatial hash the ray uses to find units
    // standing target (1.7 m): legs 0-0.9, torso 0.91-1.45, head 1.45-1.75
    CHECK(ray_at(w, a, b, 1.60f).part == BodyPart::Head);
    CHECK(ray_at(w, a, b, 1.15f).part == BodyPart::Torso);
    CHECK(ray_at(w, a, b, 0.40f).part == BodyPart::Legs);
    World::RayHit miss = ray_at(w, a, b, 1.15f, 0.03f);   // 1.7 degrees off: passes beside him
    CHECK(miss.kind != HitKind::Unit);
    // crouched: head near 1.05 m; prone: body lies along the heading, head 0.75 m forward and 0.15 m up
    w.stance[b] = static_cast<uint8_t>(Stance::Crouch);
    CHECK(ray_at(w, a, b, 1.05f).part == BodyPart::Head);
    CHECK(ray_at(w, a, b, 1.40f).kind != HitKind::Unit);  // over a crouching man's head
    w.stance[b] = static_cast<uint8_t>(Stance::Prone);
    CHECK(ray_at(w, a, b, 0.15f, 0.0f, 0.75f).part == BodyPart::Head);
    CHECK(ray_at(w, a, b, 0.70f).kind != HitKind::Unit);  // over a prone man
    unit_registry().reset_to_builtin();
}

TEST(friendlies_in_the_line_of_fire_block_the_round) {
    // No friendly fire: a round that reaches a teammate stops there like cover and harms nobody (rounds that miss
    // the teammate wide may still go on to the enemy).
    World w;
    w.new_game(15, false);
    Vec2 p;
    CHECK(find_open_lane(w, 25.0f, &p));
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const UnitId ia = w.spawn(rif, 0, p, 0.0f);
    const UnitId iff = w.spawn(rif, 0, p + Vec2{8.0f, 0.0f}, 0.0f);
    const UnitId ie = w.spawn(rif, 1, p + Vec2{20.0f, 0.0f}, kPi);
    const size_t a = static_cast<size_t>(w.slot_of(ia)), f = static_cast<size_t>(w.slot_of(iff));
    const size_t e = static_cast<size_t>(w.slot_of(ie));
    w.refresh_visibility();  // rebuilds the spatial hash the ray uses to find units
    const World::RayHit h = ray_at(w, a, e, 1.15f);
    CHECK(h.kind == HitKind::Unit && h.unit == static_cast<int>(f));  // the geometry: the friend is in the way
    for (UnitId id : {ia, iff, ie}) w.set_controlled(id, true);
    const float dz = (w.map().surface_height(w.pos(f)) + 1.18f) - (w.map().surface_height(w.pos(a)) + w.muzzle_height(a));
    UnitControl c;
    c.aim_pitch = std::atan2(dz, 8.0f);
    c.trigger = true;
    w.set_control(ia, c);
    int shots = 0, at_friend = 0, own_deaths = 0;
    for (int i = 0; i < 30 * kTickRate; ++i) {
        w.tick();
        for (const ShotEvent& ev : w.drain_shots()) {
            ++shots;
            const Vec2 d = ev.to - w.pos(f);
            if (ev.hit == HitKind::Unit && d.length() < 1.0f) {  // the round ended on the friend's body
                ++at_friend;
                CHECK(ev.outcome == ShotOutcome::Blocked && ev.target == -1);
            }
        }
        for (const DeathEvent& d : w.drain_deaths()) own_deaths += d.team == 0;
    }
    std::printf("    %d shots, %d stopped by the friend unharmed, %d own-side deaths\n", shots, at_friend, own_deaths);
    CHECK(shots >= 5 && at_friend >= 3);
    CHECK(own_deaths == 0 && w.integrity[f] > 0);
}

TEST(buildings_stop_aimed_rays) {
    World w;
    w.new_game(16, false);
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const Prop* house = nullptr;
    for (const Prop& pr : w.map().props())
        if (pr.kind == Prop::Building && pr.sz > 4.0f && pr.sx > 5.0f && pr.sy > 5.0f) { house = &pr; break; }
    CHECK(house != nullptr);
    if (!house) return;
    const Vec2 c{house->x, house->y};
    const float r = 0.5f * std::max(house->sx, house->sy) + 4.0f;
    const size_t a = static_cast<size_t>(w.slot_of(w.spawn(rif, 0, w.map().nearest_passable(c - Vec2{r, 0.0f}, MoveClass::Foot), 0.0f)));
    const size_t b = static_cast<size_t>(w.slot_of(w.spawn(rif, 1, w.map().nearest_passable(c + Vec2{r, 0.0f}, MoveClass::Foot), kPi)));
    w.refresh_visibility();  // rebuilds the spatial hash the ray uses to find units
    CHECK(ray_at(w, a, b, 1.15f).kind == HitKind::Building);
}

TEST(trigger_pulls_kill_and_credit_the_shooter) {
    World w;
    w.new_game(17, false);
    Vec2 p;
    CHECK(find_open_lane(w, 20.0f, &p));
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const UnitId a = w.spawn(rif, 0, p, 0.0f), b = w.spawn(rif, 1, p + Vec2{12.0f, 0.0f}, kPi * 0.5f);
    const size_t sa = static_cast<size_t>(w.slot_of(a)), sb = static_cast<size_t>(w.slot_of(b));
    w.set_controlled(a, true);
    w.set_controlled(b, true);
    // Aim at the target's torso centre.
    const float dz = (w.map().surface_height(w.pos(sb)) + 1.18f) - (w.map().surface_height(w.pos(sa)) + w.muzzle_height(sa));
    UnitControl c;
    c.aim_pitch = std::atan2(dz, 12.0f);
    c.trigger = true;
    w.set_control(a, c);
    w.refresh_visibility();
    bool killed = false;
    int unit_hits = 0;
    for (int i = 0; i < 40 * kTickRate && !killed; ++i) {
        w.tick();
        for (const ShotEvent& ev : w.drain_shots()) unit_hits += ev.hit == HitKind::Unit;
        for (const DeathEvent& d : w.drain_deaths())
            if (d.team == 1) { killed = true; CHECK(d.killer == a); }
    }
    CHECK(killed);
    CHECK(unit_hits >= 1);
}

TEST(maps_have_low_cover) {
    GameMap m;
    m.generate(5);
    int hedges = 0, walls = 0, bad = 0;
    for (const Prop& pr : m.props()) {
        if (pr.kind != Prop::Hedge && pr.kind != Prop::Wall) continue;
        (pr.kind == Prop::Hedge ? hedges : walls)++;
        const Terrain t = m.terrain_at({pr.x, pr.y});
        bad += !(t == Terrain::Grass || t == Terrain::Field) && pr.kind == Prop::Wall;
        for (int team = 0; team < kTeams; ++team) bad += dist(m.hq_site(team), {pr.x, pr.y}) < 30.0f;
        bad += pr.kind == Prop::Wall ? (pr.sz < 0.85f || pr.sz > 1.2f) : (pr.sz < 1.25f || pr.sz > 1.85f);
    }
    std::printf("    river_crossing seed 5: %d hedges, %d stone walls\n", hedges, walls);
    CHECK(hedges > 20 && walls > 15 && bad == 0);
    MapSpec bare = river_crossing_spec();
    bare.hedgerows = 0.0f;
    bare.stone_walls = 0.0f;
    GameMap b;
    b.build(bare, 5);
    CHECK(b.props().size() + static_cast<size_t>(hedges + walls) == m.props().size());  // nothing else moved
}

namespace {
// Shooter (standing) at p, crouching target 20 m east, an optional cover prop 1 m in front of the target whose top
// is `top` m above the target's ground. Returns {cover, legs, torso, head} hit counts over rays aimed at heights
// 0.05 .. 1.30 m on the target.
std::array<int, 4> rays_at_crouched(uint32_t seed, int kind, float top, bool soft, int repeats = 1) {
    World w;
    w.new_game(seed, false);
    Vec2 p;
    if (!find_open_lane(w, 24.0f, &p)) return {-1, -1, -1, -1};
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const size_t s = static_cast<size_t>(w.slot_of(w.spawn(rif, 0, p, 0.0f)));
    const size_t t = static_cast<size_t>(w.slot_of(w.spawn(rif, 1, p + Vec2{20.0f, 0.0f}, kPi * 0.5f)));
    w.stance[t] = static_cast<uint8_t>(Stance::Crouch);
    if (kind >= 0) {
        const Vec2 c = p + Vec2{19.0f, 0.0f};
        const float sz = w.map().surface_height(w.pos(t)) + top - w.map().ground_height(c);
        w.add_cover(Prop{static_cast<uint8_t>(kind), c.x, c.y, 4.0f, kind == Prop::Hedge ? 1.0f : 0.5f, sz, kPi * 0.5f});
    }
    w.refresh_visibility();
    std::array<int, 4> n{};
    for (int r = 0; r < repeats; ++r)
        for (float z = 0.05f; z <= 1.30f; z += 0.05f) {
            const float o[3] = {w.x[s], w.y[s], w.map().surface_height(w.pos(s)) + w.muzzle_height(s)};
            float d[3] = {w.x[t] - o[0], w.y[t] - o[1], w.map().surface_height(w.pos(t)) + z - o[2]};
            const float l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            for (float& v : d) v /= l;
            const World::RayHit h = w.trace_ray(o, d, 60.0f, s, soft);
            if (h.kind == HitKind::Cover) ++n[0];
            if (h.kind == HitKind::Unit && static_cast<size_t>(h.unit) == t)
                ++n[h.part == BodyPart::Legs ? 1 : h.part == BodyPart::Torso ? 2 : 3];
        }
    return n;
}
}  // namespace

TEST(low_wall_leaves_only_the_head_exposed) {
    const auto open = rays_at_crouched(31, -1, 0.0f, false);
    CHECK(open[0] == 0 && open[1] > 0 && open[2] > 0 && open[3] > 0);
    const auto wall = rays_at_crouched(31, Prop::Wall, 0.97f, false);  // crouched head spans 0.94 .. 1.18 m
    std::printf("    crouched target, 20 m: open legs/torso/head %d/%d/%d; behind a 0.97 m wall: cover %d, head %d\n",
                open[1], open[2], open[3], wall[0], wall[3]);
    CHECK(wall[1] == 0 && wall[2] == 0);  // legs and torso can't be hit
    CHECK(wall[3] > 0 && wall[0] > 0);
}

TEST(hedges_soak_up_rounds) {
    // 1 m of hedge: P(stop) = 1 - exp(-1.2) = 0.70 for rounds aimed below its top, through the target's torso.
    const auto h = rays_at_crouched(32, Prop::Hedge, 1.6f, true, 20);
    const auto open = rays_at_crouched(32, -1, 0.0f, true, 20);
    const int through = h[1] + h[2] + h[3], total = open[1] + open[2] + open[3];
    const float stop = 1.0f - static_cast<float>(through) / static_cast<float>(total);
    std::printf("    hedge stopped %.2f of %d rounds that would have hit\n", stop, total);
    CHECK(total > 200 && stop > 0.55f && stop < 0.85f);
    // Without soft props (sight probes, later), a hedge doesn't stop anything.
    const auto probe = rays_at_crouched(32, Prop::Hedge, 1.6f, false);
    CHECK(probe[0] == 0);
}

TEST(destroyed_vehicles_leave_wrecks_that_stop_rounds) {
    World w;
    w.new_game(33, false);
    Vec2 p;
    CHECK(find_open_lane(w, 24.0f, &p));
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const auto tank = static_cast<UnitType>(unit_registry().find("medium_tank"));
    const size_t s = static_cast<size_t>(w.slot_of(w.spawn(rif, 0, p, 0.0f)));
    const size_t t = static_cast<size_t>(w.slot_of(w.spawn(rif, 1, p + Vec2{20.0f, 0.0f}, kPi * 0.5f)));
    const size_t v = static_cast<size_t>(w.slot_of(w.spawn(tank, 1, p + Vec2{16.0f, 0.0f}, kPi * 0.5f)));
    w.stance[t] = static_cast<uint8_t>(Stance::Prone);
    w.refresh_visibility();
    CHECK(ray_at(w, s, t, 0.12f).kind == HitKind::Unit && ray_at(w, s, t, 0.12f).unit == static_cast<int>(v));  // the hull
    w.integrity[v] = 0;
    w.tick();
    CHECK(!w.alive[v] && w.wrecks().size() == 1);
    CHECK(ray_at(w, s, t, 0.12f).kind == HitKind::Cover);  // the wreck still shelters the prone soldier
    const uint64_t h1 = w.state_hash();
    w.new_game(33, false);
    CHECK(w.wrecks().empty() && w.state_hash() != h1);
}

namespace {
// Standing observer at p facing east, target 20 m east in `st`, optional cover 1 m in front of the target with its
// top `top` m above the target's ground.
bool sees_behind(uint32_t seed, int kind, float top, Stance st, float obs_heading = 0.0f, float range = 20.0f) {
    World w;
    w.new_game(seed, false);
    Vec2 p;
    if (!find_open_lane(w, 24.0f, &p)) return false;
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const size_t s = static_cast<size_t>(w.slot_of(w.spawn(rif, 0, p, obs_heading)));
    const size_t t = static_cast<size_t>(w.slot_of(w.spawn(rif, 1, p + Vec2{range, 0.0f}, kPi * 0.5f)));
    w.stance[t] = static_cast<uint8_t>(st);
    if (kind >= 0) {
        const Vec2 c = p + Vec2{range - 1.0f, 0.0f};
        const float sz = w.map().surface_height(w.pos(t)) + top - w.map().ground_height(c);
        w.add_cover(Prop{static_cast<uint8_t>(kind), c.x, c.y, 4.0f, kind == Prop::Hedge ? 1.0f : 0.5f, sz, kPi * 0.5f});
    }
    w.refresh_visibility();
    return w.unit_sees(s, t);
}
}  // namespace

TEST(sight_from_eye_height_respects_cover) {
    for (Stance st : {Stance::Stand, Stance::Crouch, Stance::Prone}) CHECK(sees_behind(41, -1, 0.0f, st));
    // A 1.5 m hedge: a standing man's head shows over it; crouched or prone he is hidden.
    CHECK(sees_behind(41, Prop::Hedge, 1.5f, Stance::Stand));
    CHECK(!sees_behind(41, Prop::Hedge, 1.5f, Stance::Crouch));
    CHECK(!sees_behind(41, Prop::Hedge, 1.5f, Stance::Prone));
    // A 0.97 m wall: a crouched head shows, prone is hidden.
    CHECK(sees_behind(41, Prop::Wall, 0.97f, Stance::Crouch));
    CHECK(!sees_behind(41, Prop::Wall, 0.97f, Stance::Prone));
}

TEST(sight_has_a_field_of_view_and_range) {
    CHECK(!sees_behind(42, -1, 0.0f, Stance::Stand, kPi));             // 20 m behind the observer
    CHECK(sees_behind(42, -1, 0.0f, Stance::Stand, kPi, 3.0f));        // close enough to notice in any direction
    CHECK(sees_behind(42, -1, 0.0f, Stance::Stand, 0.9f));             // 52 deg off the heading: inside the 60 deg
    CHECK(!sees_behind(42, -1, 0.0f, Stance::Stand, 1.2f));            // 69 deg: outside
    World w;
    w.new_game(42, false);
    const auto rif = static_cast<size_t>(unit_registry().find("rifleman"));
    const float range = unit_def(static_cast<UnitType>(rif)).sight;
    Vec2 p;
    CHECK(find_open_lane(w, 24.0f, &p));
    std::printf("    rifleman sight range %.0f m\n", range);
    // units_seen_by agrees with unit_sees, nearest first.
    const size_t s = static_cast<size_t>(w.slot_of(w.spawn(static_cast<UnitType>(rif), 0, p, 0.0f)));
    for (int i = 1; i <= 6; ++i) w.spawn(static_cast<UnitType>(rif), i % 2, p + Vec2{3.5f * static_cast<float>(i), 0.0f}, 0.0f);
    w.spawn(static_cast<UnitType>(rif), 1, w.map().nearest_passable(p + Vec2{range + 15.0f, 0.0f}, MoveClass::Foot), 0.0f);
    w.refresh_visibility();
    std::vector<uint32_t> seen;
    w.units_seen_by(s, seen);
    bool sorted = true, agree = true;
    for (size_t i = 0; i < seen.size(); ++i) {
        agree = agree && w.unit_sees(s, seen[i]);
        if (i) sorted = sorted && dist(w.pos(s), w.pos(seen[i - 1])) <= dist(w.pos(s), w.pos(seen[i]));
    }
    CHECK(seen.size() == 6 && sorted && agree);  // the 7th is out of range
}

TEST(body_control_is_deterministic) {
    auto run = [] {
        World w;
        w.new_game(18, false);
        Vec2 p;
        find_open_lane(w, 20.0f, &p);
        const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
        std::vector<UnitId> ids;
        for (int i = 0; i < 6; ++i) ids.push_back(w.spawn(rif, i % 2, p + Vec2{static_cast<float>(i % 2) * 15.0f, static_cast<float>(i) * 2.0f}, i % 2 ? kPi : 0.0f));
        for (UnitId id : ids) w.set_controlled(id, true);
        Rng r(5);
        for (int t = 0; t < 200; ++t) {
            if (t % 2 == 0)
                for (UnitId id : ids) {
                    UnitControl c;
                    c.move = {r.range(-1.0f, 1.0f), r.range(-1.0f, 1.0f)};
                    c.turn = r.range(-0.3f, 0.3f);
                    c.aim_yaw = r.range(-0.3f, 0.3f);
                    c.trigger = r.next_float() < 0.5f;
                    w.set_control(id, c);
                }
            w.tick();
            w.drain_shots();
            w.drain_deaths();
        }
        return w.state_hash();
    };
    CHECK(run() == run());
}

int main() {
    for (auto& t : registry()) {
        int before = g_failures;
        t.fn();
        std::printf("[%s] %s\n", g_failures == before ? " OK " : "FAIL", t.name.c_str());
    }
    std::printf("%zu tests, %d failed checks\n", registry().size(), g_failures);
    return g_failures == 0 ? 0 : 1;
}
