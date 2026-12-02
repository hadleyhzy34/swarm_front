#include "sf/world.h"

#include <algorithm>
#include <cstring>

namespace sf {

namespace {
constexpr int kVisInterval = 2;          // visibility layers recomputed at 10 Hz
constexpr float kStartManpower = 300.0f;
constexpr float kStartFuel = 120.0f;
constexpr size_t kMaxQueue = 8;
constexpr size_t kMaxBufferedEvents = 8192;
constexpr int kPathBudgetPerTick = 24;

inline const UnitDef& def(uint8_t type) { return unit_def(static_cast<UnitType>(type)); }
}  // namespace

// ---------------------------------------------------------------- setup

void World::new_game(uint32_t seed, bool default_roster) {
    map_.build(map_spec_, seed);
    pathfinder_.bind(&map_);
    build_prop_index();
    wrecks_.clear();
    rng_.reseed(seed);
    tick_ = 0;
    winner_ = -1;
    alive_count_ = 0;

    for (auto* v : {&x, &y, &heading, &cooldown, &prev_x, &prev_y, &prev_heading, &next_x_, &next_y_}) v->clear();
    for (auto* v : {&team_of, &type_of, &alive, &moving, &stance, &controlled, &bump}) v->clear();
    gen.clear();
    integrity.clear();
    aux_.clear();
    free_slots_.clear();
    pending_.clear();
    shots_.clear();
    deaths_.clear();

    captures_.clear();
    for (Vec2 site : map_.capture_sites()) captures_.push_back({site});

    for (auto& v : vis_) v.assign(static_cast<size_t>(map_.width()) * map_.height(), 0);
    bw_ = static_cast<int>(std::ceil(map_.world_w() / kBucket));
    bh_ = static_cast<int>(std::ceil(map_.world_h() / kBucket));
    bucket_start_.assign(static_cast<size_t>(bw_) * bh_ + 1, 0);
    bucket_cursor_.assign(static_cast<size_t>(bw_) * bh_, 0);

    const Vec2 centre{map_.world_w() * 0.5f, map_.world_h() * 0.5f};
    for (int t = 0; t < kTeams; ++t) {
        TeamState& ts = teams_[t];
        ts = TeamState{};
        ts.faction = factions_[t];
        ts.manpower = kStartManpower;
        ts.fuel = kStartFuel;
        Vec2 hq = map_.hq_site(t);
        Vec2 fwd = (centre - hq).normalized();
        int hq_type = unit_registry().valid(ts.faction.hq_type) ? ts.faction.hq_type : unit_registry().find("hq");
        if (hq_type >= 0) ts.hq = spawn(static_cast<UnitType>(hq_type), t, hq, angle_of(fwd));
        ts.rally = map_.nearest_passable(hq + fwd * 22.0f, MoveClass::Foot);

        if (!default_roster) continue;
        // Default starting company (used when no scenario file is given), looked up by key.
        static const char* kRoster[] = {
            "medium_tank", "medium_tank", "field_howitzer", "rifleman", "rifleman", "rifleman", "rifleman",
            "rifleman", "rifleman", "machine_gunner", "machine_gunner", "anti_tank", "anti_tank",
        };
        Vec2 lat = fwd.perp();
        int i = 0;
        for (const char* key : kRoster) {
            int type = unit_registry().find(key);
            if (type < 0) continue;
            int row = i / 5, col = i % 5;
            Vec2 p = hq + fwd * (14.0f + 6.0f * static_cast<float>(row)) + lat * (static_cast<float>(col - 2) * 5.0f);
            auto ut = static_cast<UnitType>(type);
            spawn(ut, t, spawn_point_near(p, unit_def(ut).move_class, t), angle_of(fwd));
            ++i;
        }
    }
    rebuild_spatial();
    update_visibility();
}

void World::set_resources(int team, float manpower, float fuel) {
    if (team < 0 || team >= kTeams) return;
    teams_[team].manpower = manpower;
    teams_[team].fuel = fuel;
}

void World::set_faction(int team, FactionDef faction) {
    if (team < 0 || team >= kTeams) return;
    factions_[team] = std::move(faction);
    teams_[team].faction = factions_[team];
}

bool World::can_produce(int team, UnitType type) const {
    if (team < 0 || team >= kTeams || !unit_registry().valid(static_cast<int>(type))) return false;
    if (!unit_def(type).buildable) return false;
    const auto& roster = teams_[team].faction.roster;
    return roster.empty() || std::find(roster.begin(), roster.end(), type) != roster.end();
}

Vec2 World::hq_forward(int team) const {
    Vec2 centre{map_.world_w() * 0.5f, map_.world_h() * 0.5f};
    return (centre - map_.hq_site(team)).normalized();
}

UnitId World::spawn(UnitType type, int team, Vec2 p, float h) {
    uint32_t s;
    if (!free_slots_.empty()) {
        s = free_slots_.back();
        free_slots_.pop_back();
        ++gen[s];
    } else {
        s = static_cast<uint32_t>(x.size());
        for (auto* v : {&x, &y, &heading, &cooldown, &prev_x, &prev_y, &prev_heading, &next_x_, &next_y_}) v->push_back(0.0f);
        for (auto* v : {&team_of, &type_of, &alive, &moving, &stance, &controlled, &bump}) v->push_back(0);
        gen.push_back(1);
        integrity.push_back(0);
        aux_.emplace_back();
    }
    const UnitDef& d = unit_def(type);
    x[s] = prev_x[s] = next_x_[s] = p.x;
    y[s] = prev_y[s] = next_y_[s] = p.y;
    heading[s] = prev_heading[s] = h;
    integrity[s] = static_cast<uint16_t>(d.hits_to_destroy);
    cooldown[s] = has_weapon(d) ? rng_.range(0.0f, d.weapon.reload) : 0.0f;
    team_of[s] = static_cast<uint8_t>(team);
    type_of[s] = static_cast<uint8_t>(type);
    alive[s] = 1;
    moving[s] = 0;
    stance[s] = static_cast<uint8_t>(Stance::Stand);
    controlled[s] = 0;
    aux_[s] = UnitAux{};
    aux_[s].weapon_ready = d.ready_time <= 0.0f;
    ++alive_count_;
    return make_id(s, gen[s]);
}

Vec2 World::spawn_point_near(Vec2 p, MoveClass mc, int /*team*/) {
    Vec2 j{rng_.range(-1.5f, 1.5f), rng_.range(-1.5f, 1.5f)};
    return map_.nearest_passable(p + j, mc, 16);
}

// ---------------------------------------------------------------- queries

bool World::valid(UnitId id) const {
    if (id == kNoUnit) return false;
    uint32_t s = id_slot(id);
    return s < x.size() && alive[s] && gen[s] == id_gen(id);
}

bool World::cell_visible(int t, int cx, int cy) const {
    if (t < 0 || t >= kTeams) return map_.in_bounds(cx, cy);  // no fog
    return map_.in_bounds(cx, cy) && vis_[t][map_.idx(cx, cy)] == 2;
}

bool World::unit_visible_to(size_t s, int viewer) const {
    if (viewer < 0 || viewer >= kTeams) return true;  // no fog (e.g. revealed map / observer)
    if (team_of[s] == viewer) return true;
    int cx = map_.cell_x(x[s]), cy = map_.cell_y(y[s]);
    if (!map_.in_bounds(cx, cy)) return false;
    uint8_t v = vis_[viewer][map_.idx(cx, cy)];
    // Structures stay on the map once discovered ("last known"); mobile units need live vision.
    return v == 2 || (v == 1 && def(type_of[s]).category == Category::Structure);
}

UnitId World::pick_unit(Vec2 p, float radius, int team_filter, int viewer) const {
    UnitId best = kNoUnit;
    float best_d = 1e30f;
    query_radius(p, radius + 5.0f, [&](size_t s) {
        if (team_filter >= 0 && team_of[s] != team_filter) return;
        if (!unit_visible_to(s, viewer)) return;
        float d = dist(p, pos(s)) - def(type_of[s]).radius;
        if (d <= radius && d < best_d) { best_d = d; best = id_of(s); }
    });
    return best;
}

uint64_t World::state_hash() const {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](const void* data, size_t n) {
        auto* b = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    };
    mix(&tick_, sizeof(tick_));
    for (size_t s = 0; s < x.size(); ++s) {
        if (!alive[s]) continue;
        mix(&x[s], 4); mix(&y[s], 4); mix(&heading[s], 4); mix(&integrity[s], 2);
        mix(&team_of[s], 1); mix(&type_of[s], 1); mix(&stance[s], 1); mix(&controlled[s], 1);
    }
    for (auto& t : teams_) { mix(&t.manpower, 4); mix(&t.fuel, 4); }
    for (auto& c : captures_) mix(&c.progress, 4);
    for (const Wreck& w : wrecks_) { mix(&w.x, 4); mix(&w.y, 4); }
    return h;
}

// ---------------------------------------------------------------- tick

void World::tick() {
    ++tick_;
    std::copy(x.begin(), x.end(), prev_x.begin());
    std::copy(y.begin(), y.end(), prev_y.begin());
    std::copy(heading.begin(), heading.end(), prev_heading.begin());
    if (shots_.size() > kMaxBufferedEvents) shots_.clear();
    if (deaths_.size() > kMaxBufferedEvents) deaths_.clear();

    path_budget_ = kPathBudgetPerTick;
    for (const Command& c : pending_) apply_command(c);
    pending_.clear();

    update_economy();
    rebuild_spatial();
    if (tick_ % kVisInterval == 0) update_visibility();
    update_captures();
    update_orders();
    update_stances();
    update_combat();
    update_movement();
    cleanup_and_victory();
}

// ---------------------------------------------------------------- commands

void World::push_order(size_t s, const Order& o, bool queue) {
    UnitAux& a = aux_[s];
    if (!queue) {
        a.orders.clear();
        a.has_path = false;
        a.engage = kNoUnit;
    }
    a.orders.push_back(o);
}

void World::pop_order(size_t s) {
    UnitAux& a = aux_[s];
    if (!a.orders.empty()) a.orders.pop_front();
    a.has_path = false;
    a.engage = kNoUnit;
    a.stuck_ticks = 0;
}

void World::apply_command(const Command& c) {
    if (c.team >= kTeams) return;
    TeamState& ts = teams_[c.team];
    auto own_slots = [&](bool mobile_only) {
        std::vector<size_t> out;
        for (UnitId id : c.units) {
            int s = slot_of(id);
            if (s < 0 || team_of[s] != c.team) continue;
            if (mobile_only && def(type_of[s]).speed <= 0.0f) continue;
            out.push_back(static_cast<size_t>(s));
        }
        return out;
    };

    switch (c.type) {
        case CommandType::Move: issue_group(c, OrderType::Move); break;
        case CommandType::AttackMove: issue_group(c, OrderType::AttackMove); break;
        case CommandType::Patrol: issue_group(c, OrderType::Patrol); break;
        case CommandType::AttackUnit: {
            int t = slot_of(c.target);
            if (t < 0 || team_of[t] == c.team) break;
            for (size_t s : own_slots(false)) {
                if (!has_weapon(def(type_of[s]))) continue;
                Order o{OrderType::AttackUnit, pos(static_cast<size_t>(t)), {}, c.target};
                push_order(s, o, c.queue);
            }
        } break;
        case CommandType::Stop:
            for (size_t s : own_slots(false)) { aux_[s].orders.clear(); pop_order(s); }
            break;
        case CommandType::Hold:
            for (size_t s : own_slots(false)) push_order(s, Order{OrderType::Hold, pos(s)}, false);
            break;
        case CommandType::Produce: {
            if (!can_produce(c.team, c.produce)) break;
            const UnitDef& d = unit_def(c.produce);
            if (ts.queue.size() >= kMaxQueue || !valid(ts.hq)) break;
            if (ts.manpower < d.cost_manpower || ts.fuel < d.cost_fuel) break;
            ts.manpower -= d.cost_manpower;
            ts.fuel -= d.cost_fuel;
            ts.queue.push_back({c.produce, d.build_time});
        } break;
        case CommandType::CancelProduce:
            if (!ts.queue.empty()) {
                const UnitDef& d = unit_def(ts.queue.back().type);
                ts.manpower += d.cost_manpower;
                ts.fuel += d.cost_fuel;
                ts.queue.pop_back();
            }
            break;
        case CommandType::SetRally:
            ts.rally = map_.nearest_passable(c.point, MoveClass::Foot);
            break;
        case CommandType::SetStance:
            for (size_t s : own_slots(false)) aux_[s].stance_mode = c.stance;
            break;
    }
}

// Group orders keep the group's shape (or form a grid if it is scattered), facing the goal.
void World::issue_group(const Command& c, OrderType ot) {
    std::vector<size_t> sel;
    for (UnitId id : c.units) {
        int s = slot_of(id);
        if (s >= 0 && team_of[s] == c.team && def(type_of[s]).speed > 0.0f) sel.push_back(static_cast<size_t>(s));
    }
    if (sel.empty()) return;
    const size_t n = sel.size();

    Vec2 centroid{};
    float max_r = 0.0f;
    for (size_t s : sel) { centroid += pos(s); max_r = std::max(max_r, def(type_of[s]).radius); }
    centroid = centroid / static_cast<float>(n);
    Vec2 fwd = (c.point - centroid).normalized();
    if (fwd.length_sq() < 0.5f) fwd = {0.0f, -1.0f};
    Vec2 lat = fwd.perp();
    float spacing = std::max(3.0f, max_r * 2.0f + 2.5f);

    float spread = 0.0f;
    for (size_t s : sel) spread = std::max(spread, dist(pos(s), centroid));
    bool keep_shape = spread <= spacing * (1.5f + std::sqrt(static_cast<float>(n)));

    std::vector<Vec2> offset(n);
    if (n == 1) {
        offset[0] = {};
    } else if (keep_shape) {
        for (size_t i = 0; i < n; ++i) offset[i] = pos(sel[i]) - centroid;
    } else {
        // Grid: front units fill the front row; within a row, order by lateral position.
        int cols = static_cast<int>(std::ceil(std::sqrt(static_cast<float>(n) * 2.0f)));
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return (pos(sel[a]) - centroid).dot(fwd) > (pos(sel[b]) - centroid).dot(fwd);
        });
        for (size_t r0 = 0; r0 < n; r0 += static_cast<size_t>(cols)) {
            size_t r1 = std::min(n, r0 + static_cast<size_t>(cols));
            std::sort(order.begin() + static_cast<long>(r0), order.begin() + static_cast<long>(r1), [&](size_t a, size_t b) {
                return (pos(sel[a]) - centroid).dot(lat) < (pos(sel[b]) - centroid).dot(lat);
            });
            int in_row = static_cast<int>(r1 - r0);
            for (int k = 0; k < in_row; ++k) {
                float row = static_cast<float>(r0 / static_cast<size_t>(cols));
                offset[order[r0 + static_cast<size_t>(k)]] =
                    lat * ((static_cast<float>(k) - static_cast<float>(in_row - 1) * 0.5f) * spacing) - fwd * (row * spacing);
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        size_t s = sel[i];
        Vec2 goal = map_.nearest_passable(c.point + offset[i], def(type_of[s]).move_class, 16);
        Order o{ot, goal, pos(s), kNoUnit};
        push_order(s, o, c.queue);
    }
}

// ---------------------------------------------------------------- systems

void World::update_economy() {
    for (int t = 0; t < kTeams; ++t) {
        TeamState& ts = teams_[t];
        int hq = slot_of(ts.hq);
        if (hq < 0) { ts.income_manpower = ts.income_fuel = 0.0f; continue; }
        int owned = 0;
        for (auto& cp : captures_) owned += cp.owner == t ? 1 : 0;
        ts.income_manpower = 4.0f + 2.5f * static_cast<float>(owned);
        ts.income_fuel = 0.8f + 1.2f * static_cast<float>(owned);
        ts.manpower = std::min(2000.0f, ts.manpower + ts.income_manpower * kDt);
        ts.fuel = std::min(1000.0f, ts.fuel + ts.income_fuel * kDt);

        if (ts.queue.empty()) continue;
        ProductionItem& item = ts.queue.front();
        item.remaining -= kDt;
        if (item.remaining > 0.0f) continue;
        Vec2 hq_pos = pos(static_cast<size_t>(hq));
        Vec2 out_dir = (ts.rally - hq_pos).normalized();
        const UnitDef& d = unit_def(item.type);
        Vec2 p = spawn_point_near(hq_pos + out_dir * 9.0f, d.move_class, t);
        UnitId id = spawn(item.type, t, p, angle_of(out_dir));
        Vec2 rally = ts.rally + Vec2{rng_.range(-4.0f, 4.0f), rng_.range(-4.0f, 4.0f)};
        push_order(id_slot(id), Order{OrderType::Move, map_.nearest_passable(rally, d.move_class)}, false);
        ts.queue.erase(ts.queue.begin());
    }
}

void World::update_captures() {
    constexpr float kRate = 1.0f / 12.0f;  // neutral -> owned in ~12 s with one unit
    for (CapturePoint& cp : captures_) {
        int cnt[kTeams] = {0, 0};
        query_radius(cp.pos, cp.radius, [&](size_t s) {
            if (def(type_of[s]).category != Category::Structure) ++cnt[team_of[s]];
        });
        float delta = 0.0f;
        if (cnt[0] > 0 && cnt[1] == 0) delta = kRate * std::min(2.0f, 1.0f + 0.25f * static_cast<float>(cnt[0] - 1));
        else if (cnt[1] > 0 && cnt[0] == 0) delta = -kRate * std::min(2.0f, 1.0f + 0.25f * static_cast<float>(cnt[1] - 1));
        cp.progress = clamp(cp.progress + delta * kDt, -1.0f, 1.0f);
        if (cp.progress >= 1.0f) cp.owner = 0;
        else if (cp.progress <= -1.0f) cp.owner = 1;
        else if ((cp.owner == 0 && cp.progress <= 0.0f) || (cp.owner == 1 && cp.progress >= 0.0f)) cp.owner = -1;
    }
}

void World::rebuild_spatial() {
    std::fill(bucket_start_.begin(), bucket_start_.end(), 0);
    auto bucket_of = [&](size_t s) {
        int bx = clamp(static_cast<int>(x[s] / kBucket), 0, bw_ - 1);
        int by = clamp(static_cast<int>(y[s] / kBucket), 0, bh_ - 1);
        return static_cast<size_t>(by * bw_ + bx);
    };
    size_t count = 0;
    for (size_t s = 0; s < x.size(); ++s) {
        if (!alive[s]) continue;
        ++bucket_start_[bucket_of(s) + 1];
        ++count;
    }
    for (size_t b = 1; b < bucket_start_.size(); ++b) bucket_start_[b] += bucket_start_[b - 1];
    std::copy(bucket_start_.begin(), bucket_start_.end() - 1, bucket_cursor_.begin());
    bucket_items_.resize(count);
    for (size_t s = 0; s < x.size(); ++s) {
        if (!alive[s]) continue;
        bucket_items_[bucket_cursor_[bucket_of(s)]++] = static_cast<uint32_t>(s);
    }
}

// Ray-fan line of sight on the terrain grid. Buildings block hard; forest is "soft":
// rays penetrate two forest cells (you see into the treeline, not through the wood).
void World::update_visibility() {
    const float cs = map_.cell_size();
    for (auto& v : vis_)
        for (auto& c : v) c = c == 2 ? 1 : c;

    for (size_t s = 0; s < x.size(); ++s) {
        if (!alive[s]) continue;
        auto& v = vis_[team_of[s]];
        const StanceDef* sd = def(type_of[s]).stance_def(static_cast<Stance>(stance[s]));
        const float r = def(type_of[s]).sight * (sd ? sd->sight : 1.0f) / cs;
        const float fx = x[s] / cs, fy = y[s] / cs;
        const int cx0 = static_cast<int>(fx), cy0 = static_cast<int>(fy);
        if (map_.in_bounds(cx0, cy0)) v[map_.idx(cx0, cy0)] = 2;
        const int rays = std::max(16, static_cast<int>(kTwoPi * r * 1.1f));
        for (int k = 0; k < rays; ++k) {
            float a = static_cast<float>(k) * kTwoPi / static_cast<float>(rays);
            float dx = std::cos(a), dy = std::sin(a);
            int soft = 0, last = -1;
            for (float d = 0.5f; d <= r; d += 0.7f) {
                int cx = static_cast<int>(fx + dx * d), cy = static_cast<int>(fy + dy * d);
                if (!map_.in_bounds(cx, cy)) break;
                int i = map_.idx(cx, cy);
                if (i == last) continue;
                last = i;
                v[i] = 2;
                Terrain t = map_.terrain(cx, cy);
                if (t == Terrain::Building) break;
                if (t == Terrain::Forest && !(cx == cx0 && cy == cy0) && ++soft > 2) break;
            }
        }
    }
}

UnitId World::acquire_target(size_t s, float max_range) const {
    const UnitDef& d = def(type_of[s]);
    const WeaponDef& w = d.weapon;
    const int my_team = team_of[s];
    const bool anti_armour = w.penetration >= 50.0f;
    UnitId best = kNoUnit;
    float best_score = 1e30f;
    query_radius(pos(s), max_range, [&](size_t t) {
        if (team_of[t] == my_team || integrity[t] == 0) return;
        if (!unit_visible_to(t, my_team)) return;
        float dd = dist(pos(s), pos(t));
        if (dd < w.min_range) return;
        const UnitDef& td = def(type_of[t]);
        bool armoured = td.armor_front > 0.0f;
        float score = dd;
        if (anti_armour != armoured) score *= 2.5f;          // prefer targets the weapon is good against
        if (td.category == Category::Structure) score *= 1.5f;
        if (score < best_score) { best_score = score; best = id_of(t); }
    });
    return best;
}

bool World::follow_path(size_t s, Vec2 goal, float arrive_radius) {
    UnitAux& a = aux_[s];
    const UnitDef& d = def(type_of[s]);
    const Vec2 p = pos(s);
    if (arrive_radius <= 0.0f) arrive_radius = d.category == Category::Vehicle ? 1.6f : 0.7f;
    const float dg = dist(p, goal);
    if (dg <= arrive_radius) { a.has_path = false; return true; }

    if (a.repath_timer > 0) --a.repath_timer;
    const bool need_path = !a.has_path || (dist_sq(a.path_goal, goal) > 9.0f && a.repath_timer <= 0);
    if (need_path && path_budget_ <= 0) {
        if (!a.has_path) return false;  // wait for a path slot next tick
    } else if (need_path) {
        --path_budget_;
        a.has_path = true;
        a.path_goal = goal;
        a.path_idx = 0;
        a.repath_timer = kTickRate;
        a.stuck_ticks = 0;
        if (!pathfinder_.find_path(p, goal, d.move_class, a.path)) {
            a.has_path = false;
            return true;  // unreachable: give up on this order
        }
    }
    if (a.path_idx >= a.path.size()) { a.has_path = false; return true; }

    Vec2 wp = a.path[a.path_idx];
    bool last = a.path_idx + 1 == a.path.size();
    float wr = last ? arrive_radius : (d.category == Category::Vehicle ? 3.0f : 1.2f);
    if (dist(p, wp) <= wr) {
        if (++a.path_idx >= a.path.size()) { a.has_path = false; return true; }
        wp = a.path[a.path_idx];
    }
    a.desired_dir = (wp - p).normalized();
    a.desired_speed = d.speed;

    // Crowded destination: if we are close but not making progress, call it arrived.
    if (dg < 5.0f + d.radius * 2.0f) {
        a.stuck_ticks = moving[s] ? 0 : a.stuck_ticks + 1;
        if (a.stuck_ticks > 15) { a.stuck_ticks = 0; a.has_path = false; return true; }
    }
    return false;
}

void World::update_orders() {
    for (size_t s = 0; s < x.size(); ++s) {
        if (!alive[s]) continue;
        UnitAux& a = aux_[s];
        const UnitDef& d = def(type_of[s]);
        const int my_team = team_of[s];
        a.desired_dir = {};
        a.desired_speed = 0.0f;
        a.fire_target = kNoUnit;
        if (controlled[s]) continue;  // body-controlled (ADR 0010): no orders, no auto-targeting
        const bool armed = has_weapon(d);
        const float range = d.weapon.range;

        auto target_ok = [&](UnitId id, float max_r) {
            int t = slot_of(id);
            if (t < 0 || team_of[t] == my_team || !unit_visible_to(static_cast<size_t>(t), my_team)) return false;
            float dd = dist(pos(s), pos(static_cast<size_t>(t)));
            return dd <= max_r && dd >= d.weapon.min_range;
        };
        auto engage_in_range = [&]() {
            if (!armed) return;
            if (!target_ok(a.engage, range)) a.engage = acquire_target(s, range);
            a.fire_target = a.engage;
        };

        Order cur = a.orders.empty() ? Order{} : a.orders.front();
        switch (cur.type) {
            case OrderType::Idle:
            case OrderType::Hold:
                engage_in_range();
                break;
            case OrderType::Move:
                if (d.fire_on_move) engage_in_range();
                if (follow_path(s, cur.point, 0.0f)) pop_order(s);
                break;
            case OrderType::AttackMove:
            case OrderType::Patrol: {
                // Direct-fire units chase anything they can see; artillery only engages within range.
                float acquire_r = d.weapon.indirect ? range : std::max(range, d.sight);
                if (armed && !target_ok(a.engage, acquire_r)) a.engage = acquire_target(s, acquire_r);
                int t = slot_of(a.engage);
                if (t >= 0) {
                    float dd = dist(pos(s), pos(static_cast<size_t>(t)));
                    if (dd > range * 0.92f) follow_path(s, pos(static_cast<size_t>(t)), range * 0.85f);
                    else a.has_path = false;  // stop; re-path to the order goal after the fight
                    a.fire_target = a.engage;
                } else if (follow_path(s, cur.point, 0.0f)) {
                    if (cur.type == OrderType::Patrol) {
                        std::swap(a.orders.front().point, a.orders.front().point2);
                        a.has_path = false;
                    } else {
                        pop_order(s);
                    }
                }
            } break;
            case OrderType::AttackUnit: {
                int t = slot_of(cur.target);
                if (t < 0) { pop_order(s); break; }
                size_t ts = static_cast<size_t>(t);
                if (!unit_visible_to(ts, my_team)) {
                    // Lost contact: go to the last known position, then stop.
                    if (follow_path(s, cur.point, 3.0f)) pop_order(s);
                    break;
                }
                a.orders.front().point = pos(ts);  // remember last known position
                float dd = dist(pos(s), pos(ts));
                if (dd > range * 0.92f) follow_path(s, pos(ts), range * 0.85f);
                else if (dd < d.weapon.min_range) follow_path(s, pos(s) + (pos(s) - pos(ts)).normalized() * 10.0f, 1.0f);
                else a.has_path = false;
                a.fire_target = cur.target;
            } break;
        }
    }
}

float World::stance_mult_height(size_t s) const {
    const StanceDef* sd = def(type_of[s]).stance_def(static_cast<Stance>(stance[s]));
    return sd ? sd->height : 1.0f;
}
float World::stance_mult_dispersion(size_t s) const {
    const StanceDef* sd = def(type_of[s]).stance_def(static_cast<Stance>(stance[s]));
    return sd ? sd->dispersion : 1.0f;
}
float World::stance_mult_blast(size_t s) const {
    const StanceDef* sd = def(type_of[s]).stance_def(static_cast<Stance>(stance[s]));
    return sd ? sd->blast : 1.0f;
}

// Weapon readiness and body stance. Runs after orders (which decide whether the unit wants to
// move this tick) and before combat/movement (which respect transitions).
void World::update_stances() {
    for (size_t s = 0; s < x.size(); ++s) {
        if (!alive[s]) continue;
        const UnitDef& d = def(type_of[s]);
        UnitAux& a = aux_[s];
        const bool wants_move = a.desired_speed > 0.0f;
        const bool has_target = valid(a.fire_target);
        if (a.under_fire > 0.0f) a.under_fire -= kDt;
        a.calm = (has_target || a.under_fire > 0.0f) ? 0.0f : a.calm + kDt;
        if (controlled[s]) {
            update_controlled_body(s);
            continue;
        }

        // Infantry standing with a target keep their body turned towards it (not only at the
        // moment of firing), so readying / stance changes / aiming all point the right way.
        if (has_target && !wants_move && d.category == Category::Infantry) {
            const Vec2 to = pos(static_cast<size_t>(slot_of(a.fire_target))) - pos(s);
            const float diff = wrap_angle(angle_of(to) - heading[s]);
            const float max_turn = d.turn_rate * kDt;
            heading[s] = wrap_angle(heading[s] + clamp(diff, -max_turn, max_turn));
        }

        // Slung weapon: moving stows it; it takes ready_time to bring it up on a target.
        if (d.ready_time > 0.0f) {
            if (wants_move || moving[s]) {
                a.weapon_ready = false;
                a.ready_timer = 0.0f;
            } else if (!a.weapon_ready && has_target && a.stance_timer <= 0.0f) {
                a.ready_timer += kDt;
                if (a.ready_timer >= d.ready_time) a.weapon_ready = true;
            }
        }

        if (!d.has_stances()) continue;
        if (a.stance_timer > 0.0f) {  // finishing a transition
            a.stance_timer -= kDt;
            if (a.stance_timer <= 0.0f) {
                a.stance_timer = 0.0f;
                stance[s] = static_cast<uint8_t>(a.stance_to);
            }
            continue;
        }
        const auto cur = static_cast<Stance>(stance[s]);
        Stance want = Stance::Stand;
        if (!wants_move) {
            switch (a.stance_mode) {
                case StanceMode::Stand: want = Stance::Stand; break;
                case StanceMode::Crouch: want = Stance::Crouch; break;
                case StanceMode::Prone: want = Stance::Prone; break;
                case StanceMode::Auto:
                    // Under fire -> prone; engaging -> crouch; stand up only after 3 s of calm.
                    if (a.under_fire > 0.0f) want = Stance::Prone;
                    else if (has_target) want = Stance::Crouch;
                    else want = a.calm > 3.0f ? Stance::Stand : cur;
                    break;
            }
        }
        if (want == Stance::Prone && !d.prone.available) want = d.crouch.available ? Stance::Crouch : Stance::Stand;
        if (want == Stance::Crouch && !d.crouch.available) want = Stance::Stand;
        if (want == cur) continue;
        // Going down uses the target stance's enter time; getting up uses the current one's exit time.
        const bool down = static_cast<int>(want) > static_cast<int>(cur);
        const StanceDef* sd = down ? d.stance_def(want) : d.stance_def(cur);
        a.stance_from = cur;
        a.stance_to = want;
        a.stance_total = std::max(kDt, down ? sd->enter_time : sd->exit_time);
        a.stance_timer = a.stance_total;
    }
}

void World::update_combat() {
    for (size_t s = 0; s < x.size(); ++s) {
        if (!alive[s]) continue;
        const UnitDef& d = def(type_of[s]);
        if (!has_weapon(d)) continue;
        if (cooldown[s] > 0.0f) cooldown[s] -= kDt;
        if (cooldown[s] > 0.0f) continue;
        if (controlled[s]) {
            const UnitAux& ca = aux_[s];
            if (ca.control.trigger && ca.stance_timer <= 0.0f && ca.weapon_ready) fire_aimed(s);
            continue;
        }
        int t = slot_of(aux_[s].fire_target);
        if (t < 0) continue;
        size_t ts = static_cast<size_t>(t);
        if (!unit_visible_to(ts, team_of[s])) continue;
        float dd = dist(pos(s), pos(ts));
        if (dd > d.weapon.range || dd < d.weapon.min_range) continue;
        if (moving[s] && !d.fire_on_move) continue;
        const UnitAux& a = aux_[s];
        if (a.stance_timer > 0.0f || !a.weapon_ready) continue;  // changing stance / weapon not up yet
        fire(s, ts);
    }
}

// ---- Projectile combat -------------------------------------------------------------
// Every shot samples an aim error from the weapon's dispersion, traces the projectile
// through terrain and units, and resolves whatever it physically hits first.

void World::fire(size_t s, size_t t) {
    const UnitDef& d = def(type_of[s]);
    const WeaponDef& w = d.weapon;
    const Vec2 from = pos(s), tp = pos(t);
    const float dd = dist(from, tp);
    cooldown[s] = w.reload * rng_.range(0.9f, 1.1f);
    if (d.category == Category::Infantry && !moving[s]) heading[s] = angle_of(tp - from);

    if (w.indirect) {
        // Ballistic scatter: an ellipse, longer along the line of fire than across it.
        Vec2 axis = (tp - from).normalized();
        float sigma = 1.5f + dd * w.dispersion;
        Vec2 impact = tp + axis * (rng_.gaussian() * sigma * 1.6f) + axis.perp() * (rng_.gaussian() * sigma);
        shots_.push_back({from, impact, w.cls, detonate(s, impact, SIZE_MAX)});
        return;
    }

    // Direct fire: horizontal (yaw) and vertical angular errors.
    float sigma = w.dispersion * (moving[s] ? 2.5f : 1.0f) * stance_mult_dispersion(s) + (moving[t] ? 0.008f : 0.0f);
    aux_[t].under_fire = 4.0f;  // being shot at: auto-stance units get down
    float yaw = angle_of(tp - from) + rng_.gaussian() * sigma;
    float vert = rng_.gaussian() * sigma;
    Vec2 dir = dir_from_angle(yaw);
    const float max_len = w.range * 1.25f;
    const float t_block = trace_terrain(from, dir, max_len);

    // First unit whose silhouette the round passes through: horizontal circle (radius),
    // plus vertical check (the error at that distance must stay within half the height).
    // Rounds pass over/around friendlies, so there is no small-arms friendly fire.
    size_t hit = SIZE_MAX;
    float t_hit = t_block;
    const Vec2 mid = from + dir * (max_len * 0.5f);
    query_radius(mid, max_len * 0.5f + 4.0f, [&](size_t u) {
        if (u == s || team_of[u] == team_of[s] || integrity[u] == 0) return;
        const UnitDef& ud = def(type_of[u]);
        Vec2 f = pos(u) - from;
        float tc = f.dot(dir);
        if (tc <= 0.0f) return;
        float d2 = f.length_sq() - tc * tc;
        float r2 = ud.radius * ud.radius;
        if (d2 > r2) return;
        float t_enter = tc - std::sqrt(r2 - d2);
        if (t_enter >= t_hit) return;
        if (std::fabs(vert * tc) > ud.height * stance_mult_height(u) * 0.5f) return;
        t_hit = t_enter;
        hit = u;
    });

    ShotOutcome outcome;
    Vec2 end;
    if (hit != SIZE_MAX) {
        end = from + dir * t_hit;
        outcome = resolve_hit(s, hit, from);
    } else if (t_block < max_len) {
        end = from + dir * t_block;
        outcome = ShotOutcome::Blocked;
    } else {
        end = from + dir * std::min(max_len, dd + rng_.range(2.0f, 12.0f));
        outcome = ShotOutcome::Miss;
    }
    if (w.blast_radius > 0.0f) {
        ShotOutcome splash = detonate(s, end, hit);
        if (splash == ShotOutcome::Kill) outcome = ShotOutcome::Kill;
    }
    shots_.push_back({from, end, w.cls, outcome});
}

// Distance along the ray at which terrain stops the round: buildings always stop it,
// and each forest cell crossed has an 18% chance to stop it. Cover therefore comes out
// of the trace itself rather than a modifier.
float World::trace_terrain(Vec2 from, Vec2 dir, float max_len) {
    const float step = map_.cell_size() * 0.5f;
    const int own = map_.idx(clamp(map_.cell_x(from.x), 0, map_.width() - 1), clamp(map_.cell_y(from.y), 0, map_.height() - 1));
    int last = own;
    for (float t = 1.0f; t < max_len; t += step) {
        Vec2 p = from + dir * t;
        int cx = map_.cell_x(p.x), cy = map_.cell_y(p.y);
        if (!map_.in_bounds(cx, cy)) return t;
        int i = map_.idx(cx, cy);
        if (i == last) continue;
        last = i;
        Terrain tt = map_.terrain(cx, cy);
        if (tt == Terrain::Building) return t;
        if (tt == Terrain::Forest && rng_.next_float() < 0.18f) return t;
    }
    return max_len;
}

ShotOutcome World::resolve_hit(size_t shooter, size_t t, Vec2 from) {
    const WeaponDef& w = def(type_of[shooter]).weapon;
    const UnitDef& td = def(type_of[t]);
    if (!is_soft(td)) {
        float c = dir_from_angle(heading[t]).dot((from - pos(t)).normalized());
        float armour = c > 0.35f ? td.armor_front : (c < -0.35f ? td.armor_rear : 0.5f * (td.armor_front + td.armor_rear));
        if (w.penetration * rng_.range(0.85f, 1.15f) < armour) return ShotOutcome::Deflected;
    }
    if (integrity[t] > 0) {
        --integrity[t];
        aux_[t].last_hit_by = id_of(shooter);
    }
    return integrity[t] == 0 ? ShotOutcome::Kill : ShotOutcome::Hit;
}

// High-explosive burst. Soft targets: kill probability (1 - d/R)^1.5. Friendlies are unharmed (no friendly fire).
// Armoured targets need a near-direct hit, against thin top armour (60% of rear armour).
ShotOutcome World::detonate(size_t shooter, Vec2 p, size_t exclude) {
    const WeaponDef& w = def(type_of[shooter]).weapon;
    ShotOutcome result = ShotOutcome::Miss;
    query_radius(p, w.blast_radius + 5.0f, [&](size_t u) {
        aux_[u].under_fire = 4.0f;  // shelled nearby
        if (u == exclude || integrity[u] == 0 || team_of[u] == team_of[shooter]) return;
        const UnitDef& ud = def(type_of[u]);
        float d = dist(p, pos(u));
        if (is_soft(ud)) {
            if (d >= w.blast_radius) return;
            float pk = std::pow(1.0f - d / w.blast_radius, 1.5f) * stance_mult_blast(u);
            if (rng_.next_float() < pk) {
                --integrity[u];
                aux_[u].last_hit_by = id_of(shooter);
                result = ShotOutcome::Kill;
            }
        } else if (d < ud.radius + 0.5f) {
            if (w.penetration * rng_.range(0.85f, 1.15f) >= ud.armor_rear * 0.6f) {
                --integrity[u];
                aux_[u].last_hit_by = id_of(shooter);
                if (integrity[u] == 0) result = ShotOutcome::Kill;
                else if (result == ShotOutcome::Miss) result = ShotOutcome::Hit;
            }
        }
    });
    return result;
}

void World::update_movement() {
    const float max_x = map_.world_w() - 0.1f, max_y = map_.world_h() - 0.1f;
    for (size_t s = 0; s < x.size(); ++s) {
        if (!alive[s]) continue;
        next_x_[s] = x[s];
        next_y_[s] = y[s];
        bump[s] = 0;
        const UnitDef& d = def(type_of[s]);
        if (d.speed <= 0.0f) { moving[s] = 0; continue; }
        const UnitAux& a = aux_[s];
        const Vec2 p = pos(s);
        const MoveClass mc = d.move_class;

        Vec2 vel{};
        const bool down = stance[s] != static_cast<uint8_t>(Stance::Stand) || a.stance_timer > 0.0f;
        if (controlled[s]) {
            // Body control: turn by the commanded rate; move along the commanded body-frame vector.
            heading[s] = wrap_angle(heading[s] + clamp(a.control.turn, -1.0f, 1.0f) * d.turn_rate * kDt);
            const Vec2 fwd = dir_from_angle(heading[s]);
            float tm = map_.speed_mult(map_.cell_x(p.x), map_.cell_y(p.y), mc);
            if (tm <= 0.0f) tm = 0.5f;
            const float spd = d.speed * speed_factor(s) * tm;
            if (d.category == Category::Vehicle) vel = fwd * (clamp(a.control.move.x, -0.5f, 1.0f) * spd);
            else vel = (fwd * a.control.move.x + fwd.perp() * a.control.move.y) * spd;
        } else if (a.desired_speed > 0.0f && !down) {
            float want = angle_of(a.desired_dir);
            float diff = wrap_angle(want - heading[s]);
            float max_turn = d.turn_rate * kDt;
            heading[s] = wrap_angle(heading[s] + clamp(diff, -max_turn, max_turn));
            float tm = map_.speed_mult(map_.cell_x(p.x), map_.cell_y(p.y), mc);
            if (tm <= 0.0f) tm = 0.5f;  // pushed into a blocked cell: let it walk out
            float spd = a.desired_speed * tm;
            if (d.category == Category::Vehicle) {
                // Tracks: drive forward along the hull, slow while still turning.
                float rem = std::fabs(wrap_angle(want - heading[s]));
                float f = rem < 0.35f ? 1.0f : (rem < 1.2f ? 0.35f : 0.0f);
                vel = dir_from_angle(heading[s]) * (spd * f);
            } else {
                vel = a.desired_dir * spd;
            }
        }

        // Separation: resolve overlaps, heavier units push lighter ones.
        Vec2 push{};
        query_radius(p, d.radius + 3.5f, [&](size_t o) {
            if (o == s) return;
            const UnitDef& od = def(type_of[o]);
            float min_d = d.radius + od.radius + 0.2f;
            Vec2 diff = p - pos(o);
            float l2 = diff.length_sq();
            if (l2 >= min_d * min_d) return;
            float l = std::sqrt(l2);
            Vec2 nrm = l > 1e-4f ? diff / l : dir_from_angle(static_cast<float>(s) * 1.7f);
            push += nrm * ((min_d - l) * (od.mass / (d.mass + od.mass)));
        });
        float pl = push.length();
        if (pl > 0.3f) push *= 0.3f / pl;

        Vec2 np = p + vel * kDt + push * 0.6f;
        // Controlled infantry can't walk through walls and hedges (a unit already overlapping one may walk out).
        const bool body = controlled[s] && d.category == Category::Infantry;
        const bool walls = body && !cover_blocks(p, d.radius);
        auto terrain_free = [&](Vec2 q) { return map_.passable_at(q, mc) && !(walls && cover_blocks(q, d.radius)); };
        // Another live unit closer to q than the bodies' spacing, and closer than from p (moving away is allowed).
        auto unit_near = [&](Vec2 q) {
            bool hit = false;
            query_radius(q, d.radius + 3.5f, [&](size_t o) {
                if (hit || o == s || !alive[o]) return;
                const float min_d = d.radius + def(type_of[o]).radius + 0.2f;
                const float dq = dist_sq(q, pos(o));
                if (dq < min_d * min_d && dq < dist_sq(p, pos(o)) - 1e-6f) hit = true;
            });
            return hit;
        };
        const bool solid = body && solid_bodies_;
        auto free_at = [&](Vec2 q) { return terrain_free(q) && !(solid && unit_near(q)); };
        if (body) {                                       // contact readout (both modes)
            const Vec2 want = p + vel * kDt;
            if (vel.length_sq() > 1e-4f && !terrain_free(want)) bump[s] |= kBumpTerrain;
            if (vel.length_sq() > 1e-4f && unit_near(want)) bump[s] |= kBumpUnit;
        }
        if (!free_at(np)) {
            Vec2 nx{np.x, p.y}, ny{p.x, np.y};
            if (free_at(nx)) np = nx;
            else if (free_at(ny)) np = ny;
            else if (map_.passable_at(p, mc)) np = p;
        }
        if (body && vel.length_sq() > 1e-4f && dist_sq(np, p) < 0.25f * (vel * kDt).length_sq())
            bump[s] |= kBumpBlocked;
        np.x = clamp(np.x, 0.1f, max_x);
        np.y = clamp(np.y, 0.1f, max_y);
        next_x_[s] = np.x;
        next_y_[s] = np.y;
        moving[s] = dist_sq(np, p) > 1e-4f ? 1 : 0;
    }
    x.swap(next_x_);
    y.swap(next_y_);
}

void World::kill(size_t s) {
    alive[s] = 0;
    moving[s] = 0;
    deaths_.push_back({pos(s), heading[s], static_cast<UnitType>(type_of[s]), team_of[s], aux_[s].last_hit_by, id_of(s)});
    const UnitDef& d = def(type_of[s]);
    if (d.category == Category::Vehicle)  // the hull stays, a little lower (turret and fittings gone)
        wrecks_.push_back({x[s], y[s], heading[s], d.radius, d.radius * 0.6f, 0.4f * d.height});
    aux_[s] = UnitAux{};
    free_slots_.push_back(static_cast<uint32_t>(s));
    --alive_count_;
}

void World::cleanup_and_victory() {
    for (size_t s = 0; s < x.size(); ++s)
        if (alive[s] && integrity[s] == 0) kill(s);
    for (auto& t : teams_)
        if (!t.defeated && !valid(t.hq)) t.defeated = true;
    if (winner_ < 0) {
        if (teams_[0].defeated && !teams_[1].defeated) winner_ = 1;
        else if (teams_[1].defeated && !teams_[0].defeated) winner_ = 0;
        else if (teams_[0].defeated && teams_[1].defeated) winner_ = 2;  // draw
    }
}

// ---------------------------------------------------------------- body control (ADR 0010)

void World::set_controlled(UnitId id, bool on) {
    const int s = slot_of(id);
    if (s < 0) return;
    UnitAux& a = aux_[static_cast<size_t>(s)];
    controlled[static_cast<size_t>(s)] = on ? 1 : 0;
    a.orders.clear();
    a.has_path = false;
    a.engage = kNoUnit;
    a.fire_target = kNoUnit;
    a.control = UnitControl{};
    a.control.stance = static_cast<Stance>(stance[static_cast<size_t>(s)]);
    a.aim_yaw = a.aim_pitch = a.aim_still = 0.0f;
}

void World::set_control(UnitId id, const UnitControl& c) {
    const int s = slot_of(id);
    if (s < 0 || !controlled[static_cast<size_t>(s)]) return;
    UnitControl& o = aux_[static_cast<size_t>(s)].control;
    o = c;
    const float l = o.move.length();
    if (l > 1.0f) o.move = o.move / l;
    o.turn = clamp(o.turn, -1.0f, 1.0f);
    o.aim_yaw = clamp(o.aim_yaw, -kMaxAimYaw, kMaxAimYaw);
    o.aim_pitch = clamp(o.aim_pitch, -kMaxAimPitch, kMaxAimPitch);
}

float World::muzzle_height(size_t s) const {
    const UnitDef& d = def(type_of[s]);
    if (d.category != Category::Infantry) return d.height * 0.8f;
    const float k = d.height / 1.7f;
    switch (static_cast<Stance>(stance[s])) {
        case Stance::Crouch: return 0.95f * k;
        case Stance::Prone: return 0.25f * k;
        default: return 1.45f * k;
    }
}

float World::speed_factor(size_t s) const {
    const UnitDef& d = def(type_of[s]);
    const UnitAux& a = aux_[s];
    if (a.stance_timer > 0.0f) return 0.0f;  // getting up / down
    if (d.category == Category::Vehicle) return a.control.speed == SpeedMode::Run ? 1.0f : 0.5f;
    switch (static_cast<Stance>(stance[s])) {
        case Stance::Crouch: return 0.35f;
        case Stance::Prone: return 0.15f;  // crawling
        default: return a.control.speed == SpeedMode::Run ? 1.0f : 0.45f;
    }
}

float World::move_dispersion(size_t s) const {
    if (!moving[s]) return 1.0f;
    switch (static_cast<Stance>(stance[s])) {
        case Stance::Crouch: return 1.6f;
        case Stance::Prone: return 2.5f;
        default: return aux_[s].control.speed == SpeedMode::Run ? 3.5f : 1.8f;
    }
}

void World::update_controlled_body(size_t s) {
    const UnitDef& d = def(type_of[s]);
    UnitAux& a = aux_[s];
    // Weapon swings towards the commanded direction at kAimRate; it settles while held steady and the body is still.
    const float step = kAimRate * kDt;
    const float dy = clamp(a.control.aim_yaw - a.aim_yaw, -step, step);
    const float dp = clamp(a.control.aim_pitch - a.aim_pitch, -step, step);
    a.aim_yaw += dy;
    a.aim_pitch += dp;
    const bool disturbed = std::fabs(dy) > 1e-3f || std::fabs(dp) > 1e-3f || std::fabs(a.control.turn) > 0.05f ||
                           (a.control.aim_gated && !a.control.aimed);
    a.aim_still = disturbed ? 0.0f : a.aim_still + kDt;
    // Running stows a slung weapon; it takes ready_time to bring it up again.
    if (d.ready_time > 0.0f) {
        const bool running = moving[s] && a.control.speed == SpeedMode::Run && stance[s] == static_cast<uint8_t>(Stance::Stand);
        if (running) {
            a.weapon_ready = false;
            a.ready_timer = 0.0f;
        } else if (!a.weapon_ready && a.stance_timer <= 0.0f) {
            a.ready_timer += kDt;
            if (a.ready_timer >= d.ready_time) a.weapon_ready = true;
        }
    }
    if (!d.has_stances()) return;
    if (a.stance_timer > 0.0f) {
        a.stance_timer -= kDt;
        if (a.stance_timer <= 0.0f) {
            a.stance_timer = 0.0f;
            stance[s] = static_cast<uint8_t>(a.stance_to);
        }
        return;
    }
    Stance want = a.control.stance;
    if (want == Stance::Prone && !d.prone.available) want = d.crouch.available ? Stance::Crouch : Stance::Stand;
    if (want == Stance::Crouch && !d.crouch.available) want = Stance::Stand;
    const auto cur = static_cast<Stance>(stance[s]);
    if (want == cur) return;
    const bool down = static_cast<int>(want) > static_cast<int>(cur);
    const StanceDef* sd = down ? d.stance_def(want) : d.stance_def(cur);
    a.stance_from = cur;
    a.stance_to = want;
    a.stance_total = std::max(kDt, down ? sd->enter_time : sd->exit_time);
    a.stance_timer = a.stance_total;
}

// ---------------------------------------------------------------- aimed 3D ballistics (ADR 0011)

void World::build_prop_index() {
    pw_ = std::max(1, static_cast<int>(std::ceil(map_.world_w() / kPropBucket)));
    ph_ = std::max(1, static_cast<int>(std::ceil(map_.world_h() / kPropBucket)));
    const auto& props = map_.props();
    std::vector<std::vector<uint32_t>> cells(static_cast<size_t>(pw_) * ph_);
    prop_z0_.assign(props.size(), 0.0f);
    for (size_t i = 0; i < props.size(); ++i) {
        const Prop& pr = props[i];
        if (pr.kind == Prop::BridgeDeck) continue;
        prop_z0_[i] = map_.ground_height({pr.x, pr.y});
        if (pr.kind == Prop::Wall || pr.kind == Prop::Hedge) {
            // A long wall on a slope: start from its lowest end, slightly sunk.
            const Vec2 a{std::cos(pr.rot) * 0.5f * pr.sx, std::sin(pr.rot) * 0.5f * pr.sx};
            prop_z0_[i] = std::min({prop_z0_[i], map_.ground_height(Vec2{pr.x, pr.y} + a), map_.ground_height(Vec2{pr.x, pr.y} - a)}) - 0.3f;
        }
        const float r = 0.5f * std::sqrt(pr.sx * pr.sx + pr.sy * pr.sy);
        const int x0 = clamp(static_cast<int>((pr.x - r) / kPropBucket), 0, pw_ - 1);
        const int x1 = clamp(static_cast<int>((pr.x + r) / kPropBucket), 0, pw_ - 1);
        const int y0 = clamp(static_cast<int>((pr.y - r) / kPropBucket), 0, ph_ - 1);
        const int y1 = clamp(static_cast<int>((pr.y + r) / kPropBucket), 0, ph_ - 1);
        for (int by = y0; by <= y1; ++by)
            for (int bx = x0; bx <= x1; ++bx) cells[static_cast<size_t>(by) * pw_ + bx].push_back(static_cast<uint32_t>(i));
    }
    prop_start_.assign(cells.size() + 1, 0);
    prop_items_.clear();
    for (size_t c = 0; c < cells.size(); ++c) {
        prop_start_[c] = static_cast<uint32_t>(prop_items_.size());
        prop_items_.insert(prop_items_.end(), cells[c].begin(), cells[c].end());
    }
    prop_start_[cells.size()] = static_cast<uint32_t>(prop_items_.size());
    prop_stamp_.assign(props.size(), 0);
    stamp_ = 0;
}

namespace {

// Ray vs box given in a local frame (centre c, yaw `rot`, half extents h). Returns [t_in (>= 0), t_out], or t_in < 0
// if missed.
std::pair<float, float> ray_box_span(const float o[3], const float d[3], float cx, float cy, float cz, float rot, float hx,
                                     float hy, float hz) {
    const float c = std::cos(rot), s = std::sin(rot);
    const float ox = o[0] - cx, oy = o[1] - cy;
    const float lo[3] = {ox * c + oy * s, -ox * s + oy * c, o[2] - cz};
    const float ld[3] = {d[0] * c + d[1] * s, -d[0] * s + d[1] * c, d[2]};
    const float he[3] = {hx, hy, hz};
    float t0 = 0.0f, t1 = 1e30f;
    for (int k = 0; k < 3; ++k) {
        if (std::fabs(ld[k]) < 1e-8f) {
            if (lo[k] < -he[k] || lo[k] > he[k]) return {-1.0f, -1.0f};
            continue;
        }
        float a = (-he[k] - lo[k]) / ld[k], b = (he[k] - lo[k]) / ld[k];
        if (a > b) std::swap(a, b);
        t0 = std::max(t0, a);
        t1 = std::min(t1, b);
        if (t0 > t1) return {-1.0f, -1.0f};
    }
    return {t0, t1};
}

float ray_box(const float o[3], const float d[3], float cx, float cy, float cz, float rot, float hx, float hy, float hz) {
    return ray_box_span(o, d, cx, cy, cz, rot, hx, hy, hz).first;
}

constexpr float kHedgeDensity = 1.2f;  // per metre of hedge a round passes through: P(stop) = 1 - exp(-1.2 len)

// Ray vs vertical cylinder (axis at cx, cy; radius r; z in [z0, z1]). Returns [t_in, t_out] or t_in < 0 if missed.
std::pair<float, float> ray_cylinder(const float o[3], const float d[3], float cx, float cy, float r, float z0, float z1) {
    const float ox = o[0] - cx, oy = o[1] - cy;
    const float A = d[0] * d[0] + d[1] * d[1], B = 2.0f * (ox * d[0] + oy * d[1]), C = ox * ox + oy * oy - r * r;
    float tin = 0.0f, tout = 1e30f;
    if (A < 1e-10f) {
        if (C > 0.0f) return {-1.0f, -1.0f};
    } else {
        const float disc = B * B - 4.0f * A * C;
        if (disc < 0.0f) return {-1.0f, -1.0f};
        const float sq = std::sqrt(disc);
        tin = (-B - sq) / (2.0f * A);
        tout = (-B + sq) / (2.0f * A);
    }
    if (std::fabs(d[2]) > 1e-8f) {
        float a = (z0 - o[2]) / d[2], b = (z1 - o[2]) / d[2];
        if (a > b) std::swap(a, b);
        tin = std::max(tin, a);
        tout = std::min(tout, b);
    } else if (o[2] < z0 || o[2] > z1) {
        return {-1.0f, -1.0f};
    }
    tin = std::max(tin, 0.0f);
    if (tin > tout) return {-1.0f, -1.0f};
    return {tin, tout};
}

}  // namespace

World::RayHit World::trace_ray(const float o[3], const float d[3], float max_len, size_t exclude, bool soft_canopy) {
    RayHit best;
    best.t = max_len;
    // 1. Ground: march at 0.5 m and refine the crossing by bisection.
    {
        float prev = 0.0f;
        for (float t = 0.5f; t <= max_len; t += 0.5f) {
            const Vec2 p{o[0] + d[0] * t, o[1] + d[1] * t};
            if (p.x < 0.0f || p.y < 0.0f || p.x >= map_.world_w() || p.y >= map_.world_h()) {
                best.t = t;
                best.kind = HitKind::None;  // left the map
                break;
            }
            if (o[2] + d[2] * t < map_.surface_height(p)) {
                float lo = prev, hi = t;
                for (int k = 0; k < 6; ++k) {
                    const float mid = 0.5f * (lo + hi);
                    const Vec2 q{o[0] + d[0] * mid, o[1] + d[1] * mid};
                    (o[2] + d[2] * mid < map_.surface_height(q) ? hi : lo) = mid;
                }
                best.t = hi;
                best.kind = HitKind::Ground;
                break;
            }
            prev = t;
        }
    }
    // 2. Static props (buildings: boxes that always stop; trees: trunk stops, canopy may stop).
    {
        const auto& props = map_.props();
        ++stamp_;
        if (stamp_ == 0) { std::fill(prop_stamp_.begin(), prop_stamp_.end(), 0u); stamp_ = 1; }
        int last = -1;
        for (float t = 0.0f; t <= best.t + kPropBucket; t += 2.0f) {
            const float tt = std::min(t, best.t);
            const int bx = clamp(static_cast<int>((o[0] + d[0] * tt) / kPropBucket), 0, pw_ - 1);
            const int by = clamp(static_cast<int>((o[1] + d[1] * tt) / kPropBucket), 0, ph_ - 1);
            const int b = by * pw_ + bx;
            if (b == last) continue;
            last = b;
            for (uint32_t k = prop_start_[static_cast<size_t>(b)]; k < prop_start_[static_cast<size_t>(b) + 1]; ++k) {
                const uint32_t pi = prop_items_[k];
                if (prop_stamp_[pi] == stamp_) continue;
                prop_stamp_[pi] = stamp_;
                const Prop& pr = props[pi];
                const float base = prop_z0_[pi];
                if (pr.kind == Prop::Wall || pr.kind == Prop::Hedge) {
                    const float top = map_.ground_height({pr.x, pr.y}) + pr.sz;
                    const float hz = 0.5f * (top - base);
                    const auto span = ray_box_span(o, d, pr.x, pr.y, base + hz, pr.rot, 0.5f * pr.sx, 0.5f * pr.sy, hz);
                    if (span.first < 0.0f || span.first >= best.t) continue;
                    if (pr.kind == Prop::Wall) {
                        best.t = span.first; best.kind = HitKind::Cover; best.unit = -1;
                    } else if (soft_canopy) {
                        const float len = std::min(span.second, best.t) - span.first;
                        if (rng_.next_float() < 1.0f - std::exp(-kHedgeDensity * len)) {
                            best.t = span.first + rng_.next_float() * len;
                            best.kind = HitKind::Cover;
                            best.unit = -1;
                        }
                    }
                } else if (pr.kind == Prop::Building) {
                    const float te = ray_box(o, d, pr.x, pr.y, base - 0.5f + 0.5f * (pr.sz + 0.5f), pr.rot, 0.5f * pr.sx,
                                             0.5f * pr.sy, 0.5f * (pr.sz + 0.5f));
                    if (te >= 0.0f && te < best.t) { best.t = te; best.kind = HitKind::Building; best.unit = -1; }
                } else {
                    const auto trunk = ray_cylinder(o, d, pr.x, pr.y, 0.22f, base, base + 0.45f * pr.sz);
                    if (trunk.first >= 0.0f && trunk.first < best.t) { best.t = trunk.first; best.kind = HitKind::Tree; best.unit = -1; }
                    if (soft_canopy) {
                        const auto can = ray_cylinder(o, d, pr.x, pr.y, 0.5f * pr.sx, base + 0.35f * pr.sz, base + pr.sz);
                        if (can.first >= 0.0f && can.first < best.t) {
                            const float len = std::min(can.second, best.t) - can.first;
                            if (rng_.next_float() < 1.0f - std::exp(-0.35f * len)) {
                                best.t = can.first + rng_.next_float() * len;
                                best.kind = HitKind::Tree;
                                best.unit = -1;
                            }
                        }
                    }
                }
            }
            if (t >= best.t) break;
        }
    }
    // 3. Wrecks: hard boxes left by destroyed vehicles (few, so a plain scan).
    for (const Wreck& wk : wrecks_) {
        const float te = ray_box(o, d, wk.x, wk.y, map_.ground_height({wk.x, wk.y}) + wk.hz - 0.1f, wk.rot, wk.hx, wk.hy, wk.hz);
        if (te >= 0.0f && te < best.t) { best.t = te; best.kind = HitKind::Cover; best.unit = -1; }
    }
    // 4. Units: posed hitboxes, friend or foe (ADR 0011 §3.3).
    {
        const Vec2 mid{o[0] + d[0] * best.t * 0.5f, o[1] + d[1] * best.t * 0.5f};
        query_radius(mid, best.t * 0.5f + 2.5f, [&](size_t u) {
            if (u == exclude || integrity[u] == 0) return;
            const UnitDef& ud = def(type_of[u]);
            const float bz = map_.surface_height(pos(u));
            const float h = heading[u];
            const float c = std::cos(h), sn = std::sin(h);
            auto test = [&](float fx, float lz, float hx, float hy, float hz, BodyPart part) {
                const float cx = x[u] + c * fx, cy = y[u] + sn * fx;
                const float te = ray_box(o, d, cx, cy, bz + lz, h, hx, hy, hz);
                if (te >= 0.0f && te < best.t) { best.t = te; best.kind = HitKind::Unit; best.unit = static_cast<int>(u); best.part = part; }
            };
            if (ud.category != Category::Infantry) {
                test(0.0f, 0.5f * ud.height, ud.radius, ud.radius * (ud.category == Category::Vehicle ? 0.6f : 1.0f), 0.5f * ud.height, BodyPart::Hull);
                return;
            }
            const float k = ud.height / 1.7f;
            switch (static_cast<Stance>(stance[u])) {
                case Stance::Crouch:
                    test(0.05f, 0.25f * k, 0.25f, 0.18f, 0.25f * k, BodyPart::Legs);
                    test(0.0f, 0.72f * k, 0.14f, 0.22f, 0.22f * k, BodyPart::Torso);
                    test(0.05f, 1.06f * k, 0.11f, 0.10f, 0.12f * k, BodyPart::Head);
                    break;
                case Stance::Prone:
                    test(-0.60f, 0.10f * k, 0.45f, 0.18f, 0.10f * k, BodyPart::Legs);
                    test(0.20f, 0.14f * k, 0.35f, 0.22f, 0.14f * k, BodyPart::Torso);
                    test(0.75f, 0.15f * k, 0.12f, 0.11f, 0.13f * k, BodyPart::Head);
                    break;
                default:
                    test(0.0f, 0.45f * k, 0.12f, 0.18f, 0.45f * k, BodyPart::Legs);
                    test(0.0f, 1.18f * k, 0.13f, 0.22f, 0.27f * k, BodyPart::Torso);
                    test(0.0f, 1.60f * k, 0.11f, 0.10f, 0.15f * k, BodyPart::Head);
                    break;
            }
        });
    }
    return best;
}

// ---------------------------------------------------------------- unit-level sight from eye height

float World::sight_range(size_t s) const {
    const UnitDef& d = def(type_of[s]);
    const StanceDef* sd = d.stance_def(static_cast<Stance>(stance[s]));
    return d.sight * (sd ? sd->sight : 1.0f);
}

void World::sight_points(size_t t, float out[2][3]) const {
    const UnitDef& d = def(type_of[t]);
    const float bz = map_.surface_height(pos(t));
    const float c = std::cos(heading[t]), sn = std::sin(heading[t]);
    auto put = [&](int i, float fwd, float z) { out[i][0] = x[t] + c * fwd; out[i][1] = y[t] + sn * fwd; out[i][2] = bz + z; };
    if (d.category != Category::Infantry) {
        put(0, 0.0f, 0.9f * d.height);
        put(1, 0.0f, 0.5f * d.height);
        return;
    }
    const float k = d.height / 1.7f;  // the hitbox centres of trace_ray
    switch (static_cast<Stance>(stance[t])) {
        case Stance::Crouch: put(0, 0.05f, 1.06f * k); put(1, 0.0f, 0.72f * k); break;
        case Stance::Prone: put(0, 0.75f, 0.15f * k); put(1, 0.20f, 0.14f * k); break;
        default: put(0, 0.0f, 1.60f * k); put(1, 0.0f, 1.18f * k); break;
    }
}

bool World::sight_clear(const float o[3], const float p[3]) {
    float d[3] = {p[0] - o[0], p[1] - o[1], p[2] - o[2]};
    const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (len < 1e-3f) return true;
    for (float& v : d) v /= len;
    // Ground: 1 m steps, stopping 1 m short of the target (a prone soldier's own patch of ground).
    for (float t = 1.0f; t < len - 1.0f; t += 1.0f) {
        const Vec2 q{o[0] + d[0] * t, o[1] + d[1] * t};
        if (o[2] + d[2] * t < map_.surface_height(q) - 0.05f) return false;
    }
    // Props in the buckets the line crosses.
    const auto& props = map_.props();
    ++stamp_;
    if (stamp_ == 0) { std::fill(prop_stamp_.begin(), prop_stamp_.end(), 0u); stamp_ = 1; }
    float canopy = 0.0f;
    int last = -1;
    for (float t = 0.0f; t <= len + 2.0f; t += 2.0f) {
        const float tt = std::min(t, len);
        const int bx = clamp(static_cast<int>((o[0] + d[0] * tt) / kPropBucket), 0, pw_ - 1);
        const int by = clamp(static_cast<int>((o[1] + d[1] * tt) / kPropBucket), 0, ph_ - 1);
        const int b = by * pw_ + bx;
        if (b == last) continue;
        last = b;
        for (uint32_t k = prop_start_[static_cast<size_t>(b)]; k < prop_start_[static_cast<size_t>(b) + 1]; ++k) {
            const uint32_t pi = prop_items_[k];
            if (prop_stamp_[pi] == stamp_) continue;
            prop_stamp_[pi] = stamp_;
            const Prop& pr = props[pi];
            const float base = prop_z0_[pi];
            if (pr.kind == Prop::Wall || pr.kind == Prop::Hedge) {
                const float hz = 0.5f * (map_.ground_height({pr.x, pr.y}) + pr.sz - base);
                const float te = ray_box(o, d, pr.x, pr.y, base + hz, pr.rot, 0.5f * pr.sx, 0.5f * pr.sy, hz);
                if (te >= 0.0f && te < len) return false;
            } else if (pr.kind == Prop::Building) {
                const float te = ray_box(o, d, pr.x, pr.y, base - 0.5f + 0.5f * (pr.sz + 0.5f), pr.rot, 0.5f * pr.sx,
                                         0.5f * pr.sy, 0.5f * (pr.sz + 0.5f));
                if (te >= 0.0f && te < len) return false;
            } else if (pr.kind == Prop::Tree) {
                const auto trunk = ray_cylinder(o, d, pr.x, pr.y, 0.22f, base, base + 0.45f * pr.sz);
                if (trunk.first >= 0.0f && trunk.first < len) return false;
                const auto can = ray_cylinder(o, d, pr.x, pr.y, 0.5f * pr.sx, base + 0.35f * pr.sz, base + pr.sz);
                if (can.first >= 0.0f && can.first < len) {
                    canopy += std::min(can.second, len) - can.first;
                    if (canopy >= kSightCanopy) return false;
                }
            }
        }
        if (t >= len) break;
    }
    for (const Wreck& wk : wrecks_) {
        const float te = ray_box(o, d, wk.x, wk.y, map_.ground_height({wk.x, wk.y}) + wk.hz - 0.1f, wk.rot, wk.hx, wk.hy, wk.hz);
        if (te >= 0.0f && te < len) return false;
    }
    return true;
}

bool World::unit_sees(size_t s, size_t t) {
    if (s == t || !alive[s] || !alive[t]) return false;
    const Vec2 dv = pos(t) - pos(s);
    const float dd = dv.length();
    if (dd > sight_range(s)) return false;
    if (dd > kSightNear && std::fabs(wrap_angle(angle_of(dv) - heading[s])) > kSightHalfFov) return false;
    const float eye[3] = {x[s], y[s], map_.surface_height(pos(s)) + eye_height(s)};
    float pts[2][3];
    sight_points(t, pts);
    return sight_clear(eye, pts[0]) || sight_clear(eye, pts[1]);
}

void World::units_seen_by(size_t s, std::vector<uint32_t>& out) {
    if (!alive[s]) return;
    std::vector<std::pair<float, uint32_t>> cand;
    query_radius(pos(s), sight_range(s), [&](size_t t) {
        if (t != s) cand.push_back({dist_sq(pos(s), pos(t)), static_cast<uint32_t>(t)});
    });
    std::sort(cand.begin(), cand.end());
    for (const auto& c : cand)
        if (unit_sees(s, c.second)) out.push_back(c.second);
}

void World::add_cover(const Prop& p) {
    map_.add_prop(p);
    build_prop_index();
}

bool World::cover_blocks(Vec2 p, float r) const {
    if (prop_start_.empty()) return false;
    const auto& props = map_.props();
    const int x0 = clamp(static_cast<int>((p.x - r) / kPropBucket), 0, pw_ - 1);
    const int x1 = clamp(static_cast<int>((p.x + r) / kPropBucket), 0, pw_ - 1);
    const int y0 = clamp(static_cast<int>((p.y - r) / kPropBucket), 0, ph_ - 1);
    const int y1 = clamp(static_cast<int>((p.y + r) / kPropBucket), 0, ph_ - 1);
    for (int by = y0; by <= y1; ++by)
        for (int bx = x0; bx <= x1; ++bx) {
            const size_t b = static_cast<size_t>(by) * static_cast<size_t>(pw_) + static_cast<size_t>(bx);
            for (uint32_t k = prop_start_[b]; k < prop_start_[b + 1]; ++k) {
                const Prop& pr = props[prop_items_[k]];
                if (pr.kind != Prop::Wall && pr.kind != Prop::Hedge) continue;
                // disc vs oriented box: distance from p to the box in the box frame
                const float c = std::cos(pr.rot), sn = std::sin(pr.rot);
                const float dx = p.x - pr.x, dy = p.y - pr.y;
                const float lx = std::fabs(dx * c + dy * sn) - 0.5f * pr.sx;
                const float ly = std::fabs(-dx * sn + dy * c) - 0.5f * pr.sy;
                const float ox = std::max(lx, 0.0f), oy = std::max(ly, 0.0f);
                if (ox * ox + oy * oy < r * r) return true;
            }
        }
    return false;
}

ShotOutcome World::resolve_part_hit(size_t shooter, size_t t, BodyPart part, Vec2 from) {
    const UnitDef& td = def(type_of[t]);
    if (!is_soft(td) || part == BodyPart::Hull) return resolve_hit(shooter, t, from);  // armour plates by facing
    const float p_kill = part == BodyPart::Head ? 1.0f : (part == BodyPart::Torso ? 0.8f : 0.2f);
    if (rng_.next_float() >= p_kill) return ShotOutcome::Hit;  // no wound states yet
    if (integrity[t] > 0) {
        --integrity[t];
        aux_[t].last_hit_by = id_of(shooter);
    }
    return integrity[t] == 0 ? ShotOutcome::Kill : ShotOutcome::Hit;
}

void World::fire_aimed(size_t s) {
    const UnitDef& d = def(type_of[s]);
    const WeaponDef& w = d.weapon;
    if (w.indirect) return;  // artillery is not body-controlled yet
    UnitAux& a = aux_[s];
    cooldown[s] = w.reload * rng_.range(0.9f, 1.1f);
    const float settle = a.control.settle ? 1.0f + 1.5f * std::exp(-a.aim_still / 0.4f)
                                          : (a.control.aim_gated && !a.control.aimed ? 2.5f : 1.0f);
    const float ads = a.control.aim_gated && a.control.aimed ? a.control.aimed_spread : 1.0f;
    const float sigma = w.dispersion * move_dispersion(s) * stance_mult_dispersion(s) * settle * ads;
    const float yaw = heading[s] + a.aim_yaw + rng_.gaussian() * sigma;
    const float pitch = a.aim_pitch + rng_.gaussian() * sigma;
    const float o[3] = {x[s], y[s], map_.surface_height(pos(s)) + muzzle_height(s)};
    const float dir[3] = {std::cos(pitch) * std::cos(yaw), std::cos(pitch) * std::sin(yaw), std::sin(pitch)};
    const float max_len = w.range * 1.25f;
    const RayHit hit = trace_ray(o, dir, max_len, s, true);
    const Vec2 end{o[0] + dir[0] * hit.t, o[1] + dir[1] * hit.t};
    ShotOutcome outcome = ShotOutcome::Miss;
    // No friendly fire (user decision 2026-11-27, E5 P1a): a teammate in the line of fire stops the round like cover,
    // without harm. Early in training an agent can't yet tell who is who; a hit on its own side was mostly noise.
    const bool friend_hit = hit.kind == HitKind::Unit && team_of[static_cast<size_t>(hit.unit)] == team_of[s];
    if (friend_hit) outcome = ShotOutcome::Blocked;
    else if (hit.kind == HitKind::Unit) outcome = resolve_part_hit(s, static_cast<size_t>(hit.unit), hit.part, pos(s));
    else if (hit.kind == HitKind::Building || hit.kind == HitKind::Tree || hit.kind == HitKind::Cover) outcome = ShotOutcome::Blocked;
    // Near misses suppress: units within 2 m of the round's path end are "under fire".
    query_radius(end, 2.0f, [&](size_t u) { if (u != s) aux_[u].under_fire = 4.0f; });
    if (hit.unit >= 0) aux_[static_cast<size_t>(hit.unit)].under_fire = 4.0f;
    if (w.blast_radius > 0.0f) {
        const ShotOutcome splash = detonate(s, end, hit.unit >= 0 ? static_cast<size_t>(hit.unit) : SIZE_MAX);
        if (splash == ShotOutcome::Kill) outcome = ShotOutcome::Kill;
    }
    ShotEvent ev{pos(s), end, w.cls, outcome};
    ev.hit = hit.kind;
    ev.part = hit.part;
    ev.z_from = o[2];
    ev.z_to = o[2] + dir[2] * hit.t;
    ev.shooter = static_cast<int32_t>(s);
    ev.target = hit.kind == HitKind::Unit && !friend_hit ? hit.unit : -1;
    shots_.push_back(ev);
}

}  // namespace sf
