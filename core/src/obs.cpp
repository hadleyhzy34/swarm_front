#include "sf/obs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace sf {
namespace {


const UnitDef& def_of(const World& w, size_t s) { return unit_def(static_cast<UnitType>(w.type_of[s])); }

bool is_agent(const World& w, size_t s, int team) {
    return w.alive[s] && w.team_of[s] == team && def_of(w, s).category != Category::Structure;
}

// (forward, left) offset of `p` from an agent at `pos` facing `heading`, in units of 100 m.
std::pair<float, float> agent_frame(Vec2 pos, float heading, Vec2 p) {
    const float c = std::cos(heading), s = std::sin(heading);
    const Vec2 d = p - pos;
    return {(d.x * c + d.y * s) * 0.01f, (-d.x * s + d.y * c) * 0.01f};
}

int category_index(Category c) { return static_cast<int>(c); }

}  // namespace

ObservationBuilder::ObservationBuilder(const ObsConfig& cfg) : cfg_(cfg) { reset(); }

void ObservationBuilder::reset() {
    slots_.assign(static_cast<size_t>(cfg_.max_slots), SlotState{});
    belief_.clear();
    unobserved_ = 0;
}

ObsLayout ObservationBuilder::layout(const World& w) const {
    const GameMap& m = w.map();
    const int ds = std::max(1, cfg_.dyn_downsample);
    // Before the first new_game() the map is empty: size it from the spec that will be built.
    const int mw = m.width() > 0 ? m.width() : w.map_spec().cells_w;
    const int mh = m.height() > 0 ? m.height() : w.map_spec().cells_h;
    ObsLayout l;
    l.slots = cfg_.max_slots;
    l.k_enemy = cfg_.k_enemy;
    l.k_ally = cfg_.k_ally;
    l.static_c = kStaticChannels;
    l.static_h = mh;
    l.static_w = mw;
    l.dyn_c = kDynamicChannels;
    l.dyn_h = (mh + ds - 1) / ds;
    l.dyn_w = (mw + ds - 1) / ds;
    l.self_f = kSelfFeatures;
    l.ent_f = kEntityFeatures;
    l.move_cells = 2 * cfg_.crop_cells * cfg_.crop_cells;
    return l;
}

ObsStorage::ObsStorage(const ObsLayout& l)
    : dynamic(static_cast<size_t>(l.dyn_c) * l.dyn_h * l.dyn_w),
      self(static_cast<size_t>(l.slots) * l.self_f),
      entities(static_cast<size_t>(l.slots) * l.ent_f),
      pose(static_cast<size_t>(l.slots) * 3),
      self_type(static_cast<size_t>(l.slots)),
      ent_type(static_cast<size_t>(l.slots)),
      enemy_idx(static_cast<size_t>(l.slots) * l.k_enemy),
      ally_idx(static_cast<size_t>(l.slots) * l.k_ally),
      agent(static_cast<size_t>(l.slots)),
      needs_decision(static_cast<size_t>(l.slots)),
      agent_reset(static_cast<size_t>(l.slots)),
      action_mask(static_cast<size_t>(l.slots) * l.action_types) {}

ObsBuffers ObsStorage::buffers() {
    ObsBuffers b;
    b.dynamic = dynamic.data();
    b.self = self.data();
    b.entities = entities.data();
    b.self_type = self_type.data();
    b.ent_type = ent_type.data();
    b.pose = pose.data();
    b.enemy_idx = enemy_idx.data();
    b.ally_idx = ally_idx.data();
    b.agent = agent.data();
    b.needs_decision = needs_decision.data();
    b.agent_reset = agent_reset.data();
    b.action_mask = action_mask.data();
    return b;
}

void ObservationBuilder::set_task(int slot, TaskType type, Vec2 point) {
    if (slot < 0 || slot >= cfg_.max_slots) return;
    SlotState& st = slots_[static_cast<size_t>(slot)];
    st.task = type;
    st.task_point = point;
    st.task_gen = 0;  // bound to the unit on the next build()
}

void ObservationBuilder::set_task_all(const World& w, int team, TaskType type, Vec2 point) {
    const size_t n = std::min(w.slot_count(), static_cast<size_t>(cfg_.max_slots));
    for (size_t s = 0; s < n; ++s)
        if (is_agent(w, s, team)) set_task(static_cast<int>(s), type, point);
}

void ObservationBuilder::mark_decided(int slot, uint64_t tick) {
    if (slot < 0 || slot >= cfg_.max_slots) return;
    SlotState& st = slots_[static_cast<size_t>(slot)];
    st.last_decision = tick;
    st.decided_once = true;
}

Vec2 ObservationBuilder::move_cell_to_world(const ObsConfig& cfg, Vec2 pos, float heading, int cell) {
    const int L = cfg.crop_cells;
    const bool local = cell < L * L;
    const int c = local ? cell : cell - L * L;
    const int row = c / L, col = c % L;
    const float cs = local ? cfg.local_cell_m : cfg.context_cell_m;
    const float half = static_cast<float>(L) * 0.5f;
    const float u = (static_cast<float>(row) + 0.5f - half) * cs + (local ? cfg.local_forward_m : 0.0f);
    const float v = (static_cast<float>(col) + 0.5f - half) * cs;
    const Vec2 fwd{std::cos(heading), std::sin(heading)};
    return pos + fwd * u + fwd.perp() * v;
}

void ObservationBuilder::build_static(const World& w, float* out) const {
    const GameMap& m = w.map();
    const int W = m.width(), H = m.height();
    const size_t plane = static_cast<size_t>(W) * H;
    std::memset(out, 0, sizeof(float) * plane * kStaticChannels);
    for (int cy = 0; cy < H; ++cy) {
        for (int cx = 0; cx < W; ++cx) {
            const size_t i = static_cast<size_t>(cy) * W + cx;
            out[static_cast<size_t>(kStTerrain0 + static_cast<int>(m.terrain(cx, cy))) * plane + i] = 1.0f;
            const Vec2 c{(static_cast<float>(cx) + 0.5f) * m.cell_size(), (static_cast<float>(cy) + 0.5f) * m.cell_size()};
            out[kStHeight * plane + i] = m.ground_height(c) * 0.1f;
            out[kStPassFoot * plane + i] = m.passable(cx, cy, MoveClass::Foot) ? 1.0f : 0.0f;
            out[kStPassVehicle * plane + i] = m.passable(cx, cy, MoveClass::Vehicle) ? 1.0f : 0.0f;
        }
    }
}

void ObservationBuilder::build(const World& w, int team, const ObsBuffers& out) {
    const ObsLayout L = layout(w);
    const GameMap& m = w.map();
    const size_t S = static_cast<size_t>(cfg_.max_slots);
    const size_t n = std::min(w.slot_count(), S);
    const float inv_w = 1.0f / m.world_w(), inv_h = 1.0f / m.world_h();
    const uint64_t tick = w.tick_count();

    unobserved_ = 0;
    for (size_t s = S; s < w.slot_count(); ++s)
        if (w.alive[s]) ++unobserved_;

    // ---- clear ----
    const size_t dyn_plane = static_cast<size_t>(L.dyn_w) * L.dyn_h;
    std::memset(out.dynamic, 0, sizeof(float) * dyn_plane * kDynamicChannels);
    std::memset(out.self, 0, sizeof(float) * S * kSelfFeatures);
    std::memset(out.entities, 0, sizeof(float) * S * kEntityFeatures);
    std::memset(out.pose, 0, sizeof(float) * S * 3);
    std::memset(out.agent, 0, S);
    std::memset(out.needs_decision, 0, S);
    std::memset(out.agent_reset, 0, S);
    std::memset(out.action_mask, 0, S * kActionTypes);
    std::fill(out.self_type, out.self_type + S, -1);
    std::fill(out.ent_type, out.ent_type + S, -1);
    std::fill(out.enemy_idx, out.enemy_idx + S * cfg_.k_enemy, -1);
    std::fill(out.ally_idx, out.ally_idx + S * cfg_.k_ally, -1);

    // ---- dynamic rasters ----
    const int ds = std::max(1, cfg_.dyn_downsample);
    const float frac = 1.0f / static_cast<float>(ds * ds);
    const std::vector<uint8_t>& vis = w.visibility(team);
    for (int cy = 0; cy < m.height(); ++cy)
        for (int cx = 0; cx < m.width(); ++cx) {
            const int state = vis[static_cast<size_t>(m.idx(cx, cy))];  // 0 unexplored, 1 explored, 2 visible
            const size_t d = static_cast<size_t>(cy / ds) * L.dyn_w + static_cast<size_t>(cx / ds);
            out.dynamic[static_cast<size_t>(kDyUnexplored + state) * dyn_plane + d] += frac;
        }
    auto dyn_cell = [&](Vec2 p) -> long {
        const int cx = m.cell_x(p.x) / ds, cy = m.cell_y(p.y) / ds;
        if (cx < 0 || cy < 0 || cx >= L.dyn_w || cy >= L.dyn_h) return -1;
        return static_cast<long>(cy) * L.dyn_w + cx;
    };
    std::vector<float> enemy_now(dyn_plane, 0.0f);
    for (size_t s = 0; s < w.slot_count(); ++s) {
        if (!w.alive[s]) continue;
        const long d = dyn_cell(w.pos(s));
        if (d < 0) continue;
        const int cat = category_index(def_of(w, s).category);
        if (w.team_of[s] == team) {
            out.dynamic[static_cast<size_t>(kDyAllyInf + cat) * dyn_plane + d] += 0.25f;
        } else if (w.unit_visible_to(s, team)) {
            out.dynamic[static_cast<size_t>(kDyEnemyInf + cat) * dyn_plane + d] += 0.25f;
            enemy_now[static_cast<size_t>(d)] += 0.25f;
        }
    }
    const float side = team == 0 ? 1.0f : -1.0f;
    const float dcs = m.cell_size() * static_cast<float>(ds);
    for (const CapturePoint& cp : w.capture_points()) {
        const int r = static_cast<int>(std::ceil(cp.radius / dcs));
        const long c0 = dyn_cell(cp.pos);
        if (c0 < 0) continue;
        const int ccx = static_cast<int>(c0 % L.dyn_w), ccy = static_cast<int>(c0 / L.dyn_w);
        for (int yy = std::max(0, ccy - r); yy <= std::min(L.dyn_h - 1, ccy + r); ++yy)
            for (int xx = std::max(0, ccx - r); xx <= std::min(L.dyn_w - 1, ccx + r); ++xx) {
                const Vec2 c{(static_cast<float>(xx) + 0.5f) * dcs, (static_cast<float>(yy) + 0.5f) * dcs};
                if ((c - cp.pos).length_sq() > cp.radius * cp.radius) continue;
                const size_t d = static_cast<size_t>(yy) * L.dyn_w + xx;
                out.dynamic[kDyCaptureArea * dyn_plane + d] = 1.0f;
                out.dynamic[kDyCaptureProgress * dyn_plane + d] = cp.progress * side;
            }
    }
    if (belief_.size() != dyn_plane) belief_.assign(dyn_plane, 0.0f);
    for (size_t d = 0; d < dyn_plane; ++d) {
        const bool seen = out.dynamic[kDyVisible * dyn_plane + d] >= 0.5f;
        float b = belief_[d] * cfg_.belief_decay;
        if (seen) b = 0.0f;  // looking at it now: belief = what is there
        b = std::max(b, enemy_now[d]);
        belief_[d] = b;
        out.dynamic[kDyEnemyBelief * dyn_plane + d] = b;
    }

    // ---- entity rows ----
    for (size_t s = 0; s < n; ++s) {
        if (!w.alive[s]) continue;
        const bool ally = w.team_of[s] == team;
        if (!ally && !w.unit_visible_to(s, team)) continue;  // leak rule
        const UnitDef& d = def_of(w, s);
        float* e = out.entities + s * kEntityFeatures;
        e[kEfPresent] = 1.0f;
        e[ally ? kEfAlly : kEfEnemy] = 1.0f;
        e[kEfCategory0 + category_index(d.category)] = 1.0f;
        e[kEfPos] = w.x[s] * inv_w;
        e[kEfPos + 1] = w.y[s] * inv_h;
        e[kEfHeading] = std::cos(w.heading[s]);
        e[kEfHeading + 1] = std::sin(w.heading[s]);
        e[kEfStance0 + std::min<int>(w.stance[s], 2)] = 1.0f;
        e[kEfMoving] = w.moving[s] ? 1.0f : 0.0f;
        if (has_weapon(d)) e[kEfFiredRecently] = w.cooldown[s] > d.weapon.reload * 0.9f - 1.0f ? 1.0f : 0.0f;
        e[kEfIntegrity] = static_cast<float>(w.integrity[s]) / static_cast<float>(std::max(1, d.hits_to_destroy));
        if (ally) {
            const UnitAux& a = w.aux_of(s);
            const Order o = a.orders.empty() ? Order{} : a.orders.front();
            e[kEfOrder0 + static_cast<int>(o.type)] = 1.0f;
            if (o.type != OrderType::Idle) {
                e[kEfOrderPoint] = o.point.x * inv_w;
                e[kEfOrderPoint + 1] = o.point.y * inv_h;
            }
            e[kEfEngaging] = a.engage != kNoUnit ? 1.0f : 0.0f;
        }
        out.ent_type[s] = w.type_of[s];
    }

    // ---- agents ----
    std::vector<std::pair<float, int32_t>> cand;
    for (size_t s = 0; s < n; ++s) {
        SlotState& st = slots_[s];
        if (!is_agent(w, s, team)) {
            out.action_mask[s * kActionTypes + static_cast<int>(ActionType::Keep)] = 1;  // keeps softmax valid
            if (!w.alive[s] || w.team_of[s] != team) st.gen = 0;
            continue;
        }
        const UnitDef& d = def_of(w, s);
        const UnitAux& a = w.aux_of(s);
        const Vec2 p = w.pos(s);
        const float h = w.heading[s];
        out.agent[s] = 1;
        out.self_type[s] = w.type_of[s];
        out.pose[s * 3 + 0] = p.x;
        out.pose[s * 3 + 1] = p.y;
        out.pose[s * 3 + 2] = h;

        const bool fresh = st.gen != w.gen[s];
        if (fresh) {
            const bool keep_task = st.task_gen == 0 && st.task != TaskType::None;
            const TaskType task = keep_task ? st.task : TaskType::None;
            const Vec2 tp = keep_task ? st.task_point : Vec2{};
            st = SlotState{};
            st.gen = w.gen[s];
            st.task = task;
            st.task_point = tp;
            out.agent_reset[s] = 1;
        }
        if (st.task != TaskType::None) st.task_gen = w.gen[s];

        // nearest visible enemies and nearest allies
        cand.clear();
        w.query_radius(p, cfg_.enemy_radius, [&](size_t t) {
            if (t >= n || w.team_of[t] == team || !w.unit_visible_to(t, team)) return;
            cand.push_back({(w.pos(t) - p).length_sq(), static_cast<int32_t>(t)});
        });
        const int ne = std::min<int>(cfg_.k_enemy, static_cast<int>(cand.size()));
        std::partial_sort(cand.begin(), cand.begin() + ne, cand.end());
        for (int k = 0; k < ne; ++k) out.enemy_idx[s * cfg_.k_enemy + k] = cand[static_cast<size_t>(k)].second;
        const int enemies_in_range = static_cast<int>(cand.size());

        cand.clear();
        w.query_radius(p, cfg_.ally_radius, [&](size_t t) {
            if (t >= n || t == s || w.team_of[t] != team) return;
            cand.push_back({(w.pos(t) - p).length_sq(), static_cast<int32_t>(t)});
        });
        const int na = std::min<int>(cfg_.k_ally, static_cast<int>(cand.size()));
        std::partial_sort(cand.begin(), cand.begin() + na, cand.end());
        for (int k = 0; k < na; ++k) out.ally_idx[s * cfg_.k_ally + k] = cand[static_cast<size_t>(k)].second;

        // self features
        float* f = out.self + s * kSelfFeatures;
        f[kSfStance0 + std::min<int>(w.stance[s], 2)] = 1.0f;
        f[kSfStanceMode0 + std::min<int>(static_cast<int>(a.stance_mode), 3)] = 1.0f;
        f[kSfMoving] = w.moving[s] ? 1.0f : 0.0f;
        if (has_weapon(d)) f[kSfCooldown] = clamp(w.cooldown[s] / std::max(0.01f, d.weapon.reload), 0.0f, 1.0f);
        f[kSfWeaponReady] = a.weapon_ready ? 1.0f : 0.0f;
        f[kSfUnderFire] = a.under_fire > 0.0f ? 1.0f : 0.0f;
        f[kSfCalm] = std::min(a.calm, 10.0f) * 0.1f;
        f[kSfChangingStance] = a.stance_timer > 0.0f ? 1.0f : 0.0f;
        const Order o = a.orders.empty() ? Order{} : a.orders.front();
        f[kSfOrder0 + static_cast<int>(o.type)] = 1.0f;
        if (o.type != OrderType::Idle) {
            auto [ou, ov] = agent_frame(p, h, o.point);
            f[kSfOrderPoint] = ou;
            f[kSfOrderPoint + 1] = ov;
        }
        f[kSfQueueLen] = static_cast<float>(std::min<size_t>(a.orders.size(), 4)) * 0.25f;
        f[kSfHasPath] = a.has_path ? 1.0f : 0.0f;
        f[kSfTask0 + static_cast<int>(st.task)] = 1.0f;
        if (st.task != TaskType::None) {
            auto [tu, tv] = agent_frame(p, h, st.task_point);
            f[kSfTaskPoint] = tu;
            f[kSfTaskPoint + 1] = tv;
        }
        f[kSfPos] = p.x * inv_w;
        f[kSfPos + 1] = p.y * inv_h;
        f[kSfHeading] = std::cos(h);
        f[kSfHeading + 1] = std::sin(h);
        const float since = st.decided_once ? static_cast<float>(tick - st.last_decision) : 2.0f * cfg_.decision_interval;
        f[kSfSinceDecision] = std::min(1.0f, since / (2.0f * static_cast<float>(std::max(1, cfg_.decision_interval))));
        f[kSfHasWeapon] = has_weapon(d) ? 1.0f : 0.0f;
        f[kSfEngaging] = a.engage != kNoUnit ? 1.0f : 0.0f;

        // action mask
        uint8_t* am = out.action_mask + s * kActionTypes;
        am[static_cast<int>(ActionType::Keep)] = 1;
        am[static_cast<int>(ActionType::Hold)] = 1;
        am[static_cast<int>(ActionType::Stop)] = 1;
        if (d.speed > 0.0f) {
            am[static_cast<int>(ActionType::Move)] = 1;
            am[static_cast<int>(ActionType::AttackMove)] = 1;
        }
        if (has_weapon(d) && ne > 0) am[static_cast<int>(ActionType::AttackUnit)] = 1;
        if (d.has_stances()) am[static_cast<int>(ActionType::SetStance)] = 1;

        // decision scheduling (docs/01_milestones/02_AI_AGENTS.md §3.4)
        const bool under_fire = a.under_fire > 0.0f;
        const bool orders_empty = a.orders.empty();
        bool need = !st.decided_once || fresh;
        need = need || tick - st.last_decision >= static_cast<uint64_t>(std::max(1, cfg_.decision_interval));
        need = need || (orders_empty && !st.prev_orders_empty);
        need = need || (under_fire && !st.prev_under_fire);
        need = need || enemies_in_range > st.prev_enemies;
        out.needs_decision[s] = need ? 1 : 0;
        st.prev_under_fire = under_fire;
        st.prev_orders_empty = orders_empty;
        st.prev_enemies = enemies_in_range;
    }
}

ApplyStats ActionDecoder::decode(const World& w, int team, const ObsBuffers& obs, const ActionArrays& act,
                                 ObservationBuilder& builder, std::vector<Command>& out) {
    const ObsConfig& cfg = builder.config();
    const int S = cfg.max_slots;
    const int move_cells = 2 * cfg.crop_cells * cfg.crop_cells;
    const GameMap& m = w.map();
    ApplyStats st;
    for (int s = 0; s < S; ++s) {
        if (!obs.agent[s] || !obs.needs_decision[s]) continue;
        if (static_cast<size_t>(s) >= w.slot_count() || !w.alive[static_cast<size_t>(s)] ||
            w.team_of[static_cast<size_t>(s)] != team)
            continue;  // died between build() and apply()
        builder.mark_decided(s, w.tick_count());
        ++st.decided;

        const int type = act.type[s];
        if (type < 0 || type >= kActionTypes || !obs.action_mask[s * kActionTypes + type]) {
            ++st.invalid;
            continue;
        }
        const auto at = static_cast<ActionType>(type);
        if (at == ActionType::Keep) continue;

        const UnitId id = w.id_of(static_cast<size_t>(s));
        Command c;
        c.team = static_cast<uint8_t>(team);
        c.units = {id};
        switch (at) {
            case ActionType::Move:
            case ActionType::AttackMove: {
                const int cell = act.move_cell[s];
                if (cell < 0 || cell >= move_cells) { ++st.invalid; continue; }
                const float* p = obs.pose + s * 3;
                Vec2 target = ObservationBuilder::move_cell_to_world(cfg, {p[0], p[1]}, p[2], cell);
                target.x = clamp(target.x, 1.0f, m.world_w() - 1.0f);
                target.y = clamp(target.y, 1.0f, m.world_h() - 1.0f);
                c.type = at == ActionType::Move ? CommandType::Move : CommandType::AttackMove;
                c.point = m.nearest_passable(target, unit_def(static_cast<UnitType>(w.type_of[static_cast<size_t>(s)])).move_class);
            } break;
            case ActionType::AttackUnit: {
                const int k = act.target[s];
                const int t = (k >= 0 && k < cfg.k_enemy) ? obs.enemy_idx[s * cfg.k_enemy + k] : -1;
                if (t < 0 || !w.alive[static_cast<size_t>(t)] || w.team_of[static_cast<size_t>(t)] == team) {
                    ++st.invalid;
                    continue;
                }
                c.type = CommandType::AttackUnit;
                c.target = w.id_of(static_cast<size_t>(t));
            } break;
            case ActionType::Hold: c.type = CommandType::Hold; break;
            case ActionType::Stop: c.type = CommandType::Stop; break;
            case ActionType::SetStance: {
                const int sm = act.stance[s];
                if (sm < 0 || sm >= kStanceChoices) { ++st.invalid; continue; }
                c.type = CommandType::SetStance;
                c.stance = static_cast<StanceMode>(sm);
            } break;
            default: continue;
        }
        out.push_back(std::move(c));
        ++st.commands;
    }
    return st;
}

std::vector<std::string> ObservationBuilder::self_feature_names() {
    std::vector<std::string> v = {"stance_stand", "stance_crouch", "stance_prone", "mode_auto", "mode_stand",
                                  "mode_crouch", "mode_prone", "moving", "cooldown", "weapon_ready", "under_fire",
                                  "calm", "changing_stance"};
    for (const char* o : {"idle", "move", "attack_move", "attack_unit", "patrol", "hold"}) v.push_back(std::string("order_") + o);
    for (const char* x : {"order_u", "order_v", "queue_len", "has_path", "task_none", "task_take_point", "task_u",
                          "task_v", "pos_x", "pos_y", "heading_cos", "heading_sin", "since_decision", "has_weapon",
                          "engaging"})
        v.push_back(x);
    return v;
}

std::vector<std::string> ObservationBuilder::entity_feature_names() {
    std::vector<std::string> v = {"present", "ally", "enemy", "cat_infantry", "cat_vehicle", "cat_structure",
                                  "pos_x", "pos_y", "heading_cos", "heading_sin", "stance_stand", "stance_crouch",
                                  "stance_prone", "moving", "fired_recently", "integrity"};
    for (const char* o : {"idle", "move", "attack_move", "attack_unit", "patrol", "hold"}) v.push_back(std::string("order_") + o);
    for (const char* x : {"order_x", "order_y", "engaging"}) v.push_back(x);
    return v;
}

std::vector<std::string> ObservationBuilder::static_channel_names() {
    return {"grass", "field", "road", "forest", "water", "building", "bridge", "height", "pass_foot", "pass_vehicle"};
}

std::vector<std::string> ObservationBuilder::dynamic_channel_names() {
    return {"unexplored", "explored", "visible", "ally_inf", "ally_veh", "ally_struct", "enemy_inf", "enemy_veh",
            "enemy_struct", "capture_area", "capture_progress", "enemy_belief"};
}

}  // namespace sf
