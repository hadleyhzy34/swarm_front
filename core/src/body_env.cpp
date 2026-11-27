#include "sf/body_env.h"

#include <algorithm>
#include <cmath>

namespace sf {
namespace {

bool mobile(const World& w, size_t s) {
    return w.alive[s] && unit_def(static_cast<UnitType>(w.type_of[s])).category != Category::Structure;
}

float clean(float v) { return std::isfinite(v) ? clamp(v, -1.0f, 1.0f) : 0.0f; }

// |v| < dz -> 0, the rest rescaled to (0, 1]
float dead(float v, float dz) {
    if (dz <= 0.0f) return v;
    const float a = std::fabs(v);
    return a <= dz ? 0.0f : std::copysign((a - dz) / (1.0f - dz), v);
}

}  // namespace

BodyEnv::BodyEnv(BodyEnvConfig cfg) : cfg_(std::move(cfg)) {
    S_ = slots_needed(cfg_);
    const size_t S = static_cast<size_t>(S_), T = kTeams, K = static_cast<size_t>(std::max(1, cfg_.sight_k));
    cfg_.sight_k = static_cast<int>(K);
    agent_.assign(T * S, 0);
    known_.assign(T * S, 0);
    done_.assign(T * S, 0);
    died_.assign(T * S, 0);
    was_agent_.assign(T * S, 0);
    proprio_.assign(T * S * kProprioCount, 0.0f);
    entities_.assign(S * kEntityCount, 0.0f);
    entity_type_.assign(S, -1);
    sight_.assign(T * S * K, -1);
    sight_n_.assign(T * S, 0);
    reward_.assign(T * S, 0.0f);
    for (auto* v : {&kills_, &fkills_, &shots_, &hits_, &steps_alive_}) v->assign(T * S, 0);
    reset(0);
}

bool BodyEnv::is_agent(size_t s, int team) const {
    return s < world_.slot_count() && world_.team_of[s] == team && mobile(world_, s);
}

void BodyEnv::reset(uint32_t seed) {
    if (cfg_.random_map) {
        MapSpec spec;
        spec.name = "random";
        spec.random = true;
        world_.set_map_spec(spec);
    }
    world_.new_game(seed, /*default_roster=*/false);
    for (int t = 0; t < kTeams; ++t) world_.set_resources(t, 0.0f, 0.0f);
    spawn_spacing_ = spawn_units(world_, cfg_, seed, nullptr);
    // Every unit is controlled, the HQs included (they stay inert: a structure with no trigger pulled never fires).
    for (size_t s = 0; s < world_.slot_count(); ++s)
        if (world_.alive[s]) world_.set_controlled(world_.id_of(s), true);
    world_.refresh_visibility();
    over_ = false;
    std::fill(reward_.begin(), reward_.end(), 0.0f);
    std::fill(done_.begin(), done_.end(), uint8_t{0});
    std::fill(died_.begin(), died_.end(), uint8_t{0});
    for (auto* v : {&kills_, &fkills_, &shots_, &hits_, &steps_alive_}) std::fill(v->begin(), v->end(), 0);
    build_static();
    write_outputs();
}

bool BodyEnv::check_end() const {
    bool any[kTeams] = {false, false};
    for (size_t s = 0; s < world_.slot_count(); ++s)
        if (mobile(world_, s)) any[world_.team_of[s]] = true;
    return !any[0] || !any[1] || world_.tick_count() >= static_cast<uint64_t>(cfg_.max_ticks);
}

BodyStepInfo BodyEnv::step(const float* cont, const int32_t* disc) {
    const size_t S = static_cast<size_t>(S_);
    BodyStepInfo info;
    std::fill(reward_.begin(), reward_.end(), 0.0f);
    std::fill(done_.begin(), done_.end(), uint8_t{0});
    if (over_) {
        info.episode_over = true;
        info.tick = world_.tick_count();
        return info;
    }

    // 1. Actions -> UnitControl for every agent of the previous observation.
    for (int t = 0; t < kTeams; ++t) {
        for (size_t s = 0; s < S; ++s) {
            const size_t i = static_cast<size_t>(t) * S + s;
            if (!was_agent_[i] || !is_agent(s, t)) continue;
            const float* c = cont + i * kContCount;
            const int32_t* d = disc + i * kDiscCount;
            UnitControl uc;
            const float dz = clamp(cfg_.deadzone, 0.0f, 0.9f);
            uc.move = Vec2{clean(c[kContMoveFwd]), clean(c[kContMoveLeft])};
            const float ml = uc.move.length();
            if (ml > 1.0f) uc.move = uc.move * (1.0f / ml);
            if (dz > 0.0f) {
                const float l = uc.move.length();
                uc.move = l <= dz ? Vec2{0.0f, 0.0f} : uc.move * (dead(std::min(l, 1.0f), dz) / l);
            }
            uc.turn = dead(clean(c[kContTurn]), dz);
            if (cfg_.aim_rate) {
                const UnitAux& a = world_.aux_of(s);
                const float swing = kAimRate * kDt * static_cast<float>(std::max(1, cfg_.control_ticks));
                uc.aim_yaw = a.aim_yaw + dead(clean(c[kContAimYaw]), dz) * swing;
                uc.aim_pitch = a.aim_pitch + dead(clean(c[kContAimPitch]), dz) * swing;
            } else {
                uc.aim_yaw = clean(c[kContAimYaw]) * kMaxAimYaw;
                uc.aim_pitch = clean(c[kContAimPitch]) * kMaxAimPitch;
            }
            uc.trigger = d[kDiscTrigger] != 0;
            uc.speed = static_cast<SpeedMode>(clamp(d[kDiscSpeed], 0, 2));
            if (d[kDiscStance] == kStanceKeep) {
                const UnitAux& a = world_.aux_of(s);
                uc.stance = a.stance_timer > 0.0f ? a.stance_to : static_cast<Stance>(world_.stance[s]);
            } else {
                uc.stance = static_cast<Stance>(clamp(d[kDiscStance], 0, 2));
            }
            world_.set_control(world_.id_of(s), uc);
        }
    }

    // 2. Simulate; credit shots, hits and kills to the agent that was in the shooter's slot at the start.
    gen_at_start_.assign(S, 0);
    for (size_t s = 0; s < std::min(world_.slot_count(), S); ++s) gen_at_start_[s] = world_.gen[s];
    auto agent_index = [&](uint32_t slot, int* team) -> long {
        if (slot >= S) return -1;
        for (int t = 0; t < kTeams; ++t)
            if (was_agent_[static_cast<size_t>(t) * S + slot]) { *team = t; return static_cast<long>(static_cast<size_t>(t) * S + slot); }
        return -1;
    };
    for (int k = 0; k < cfg_.control_ticks && !over_; ++k) {
        world_.tick();
        for (const ShotEvent& ev : world_.drain_shots()) {
            int t = 0;
            const long i = ev.shooter >= 0 ? agent_index(static_cast<uint32_t>(ev.shooter), &t) : -1;
            if (i < 0) continue;
            ++shots_[static_cast<size_t>(i)];
            ++info.shots[t];
            if (ev.target >= 0 && world_.team_of[static_cast<size_t>(ev.target)] != t) {
                ++hits_[static_cast<size_t>(i)];
                ++info.hits[t];
                reward_[static_cast<size_t>(i)] += cfg_.w_hit;
            }
        }
        for (const DeathEvent& d : world_.drain_deaths()) {
            if (unit_def(d.type).category == Category::Structure || d.killer == kNoUnit) continue;
            const uint32_t ks = id_slot(d.killer);
            if (ks >= S || gen_at_start_[ks] != id_gen(d.killer)) continue;
            int t = 0;
            const long i = agent_index(ks, &t);
            if (i < 0) continue;
            if (t == d.team) {
                reward_[static_cast<size_t>(i)] -= cfg_.w_friendly_kill;
                ++fkills_[static_cast<size_t>(i)];
                ++info.friendly_kills[t];
            } else {
                reward_[static_cast<size_t>(i)] += cfg_.w_kill;
                ++kills_[static_cast<size_t>(i)];
                ++info.kills[t];
            }
        }
        over_ = check_end();
    }

    // 3. Per-agent death / survival terms.
    for (int t = 0; t < kTeams; ++t) {
        for (size_t s = 0; s < S; ++s) {
            const size_t i = static_cast<size_t>(t) * S + s;
            if (!was_agent_[i]) continue;
            const bool lost = !is_agent(s, t) || world_.gen[s] != gen_at_start_[s];
            if (lost) {
                reward_[i] -= cfg_.w_death;
                died_[i] = 1;
                ++info.deaths[t];
            } else {
                reward_[i] += cfg_.w_alive;
                ++steps_alive_[i];
            }
            if (lost || over_) done_[i] = 1;
        }
    }
    write_outputs();
    for (int t = 0; t < kTeams; ++t)
        for (size_t s = 0; s < S; ++s) info.agents[t] += agent_[static_cast<size_t>(t) * S + s];
    info.episode_over = over_;
    info.tick = world_.tick_count();
    return info;
}

void BodyEnv::write_outputs() {
    const size_t S = static_cast<size_t>(S_), K = static_cast<size_t>(cfg_.sight_k);
    const size_t n = std::min(world_.slot_count(), S);
    std::fill(agent_.begin(), agent_.end(), uint8_t{0});
    std::fill(known_.begin(), known_.end(), uint8_t{0});
    std::fill(proprio_.begin(), proprio_.end(), 0.0f);
    std::fill(entities_.begin(), entities_.end(), 0.0f);
    std::fill(entity_type_.begin(), entity_type_.end(), -1);
    std::fill(sight_.begin(), sight_.end(), -1);
    std::fill(sight_n_.begin(), sight_n_.end(), 0);
    const GameMap& m = world_.map();

    // Global entity table.
    for (size_t s = 0; s < n; ++s) {
        if (!world_.alive[s]) continue;
        const UnitAux& a = world_.aux_of(s);
        float* e = entities_.data() + s * kEntityCount;
        e[kEnAlive] = 1.0f;
        e[kEnTeam] = static_cast<float>(world_.team_of[s]);
        e[kEnX] = world_.x[s];
        e[kEnY] = world_.y[s];
        e[kEnZ] = m.surface_height(world_.pos(s));
        e[kEnHeadingCos] = std::cos(world_.heading[s]);
        e[kEnHeadingSin] = std::sin(world_.heading[s]);
        e[kEnStance] = static_cast<float>(world_.stance[s]);
        e[kEnAimYaw] = a.aim_yaw;
        e[kEnAimPitch] = a.aim_pitch;
        e[kEnVelX] = (world_.x[s] - world_.prev_x[s]) / kDt;
        e[kEnVelY] = (world_.y[s] - world_.prev_y[s]) / kDt;
        e[kEnStructure] = unit_def(static_cast<UnitType>(world_.type_of[s])).category == Category::Structure ? 1.0f : 0.0f;
        entity_type_[s] = world_.type_of[s];
        known_[static_cast<size_t>(world_.team_of[s]) * S + s] = 1;  // a side knows its own units
    }

    // Agents: proprioception and sight.
    for (size_t s = 0; s < n; ++s) {
        for (int t = 0; t < kTeams; ++t) {
            if (!is_agent(s, t)) continue;
            const size_t i = static_cast<size_t>(t) * S + s;
            agent_[i] = 1;
            const UnitAux& a = world_.aux_of(s);
            float* p = proprio_.data() + i * kProprioCount;
            const float h = world_.heading[s], c = std::cos(h), sn = std::sin(h);
            const float vx = (world_.x[s] - world_.prev_x[s]) / kDt, vy = (world_.y[s] - world_.prev_y[s]) / kDt;
            p[kPrPosX] = world_.x[s];
            p[kPrPosY] = world_.y[s];
            p[kPrGroundZ] = m.surface_height(world_.pos(s));
            p[kPrEyeHeight] = world_.eye_height(s);
            p[kPrHeadingCos] = c;
            p[kPrHeadingSin] = sn;
            p[kPrVelFwd] = vx * c + vy * sn;
            p[kPrVelLeft] = -vx * sn + vy * c;
            p[kPrStand + std::min<int>(world_.stance[s], 2)] = 1.0f;
            p[kPrStanceChange] = a.stance_timer > 0.0f && a.stance_total > 0.0f ? a.stance_timer / a.stance_total : 0.0f;
            p[kPrAimYaw] = a.aim_yaw;
            p[kPrAimPitch] = a.aim_pitch;
            p[kPrAimStill] = std::min(a.aim_still, 2.0f);
            p[kPrCooldown] = std::max(0.0f, world_.cooldown[s]);
            p[kPrUnderFire] = std::max(0.0f, a.under_fire);
            p[kPrLastMoveFwd] = a.control.move.x;
            p[kPrLastMoveLeft] = a.control.move.y;
            p[kPrLastTurn] = a.control.turn;
            p[kPrLastTrigger] = a.control.trigger ? 1.0f : 0.0f;
            p[kPrLastWalk + static_cast<int>(a.control.speed)] = 1.0f;
            const int target = a.stance_timer > 0.0f ? static_cast<int>(a.stance_to) : world_.stance[s];
            p[kPrTargetStand + std::min(target, 2)] = 1.0f;
            const float rt = unit_def(static_cast<UnitType>(world_.type_of[s])).ready_time;
            p[kPrWeaponReady] = a.weapon_ready ? 1.0f : (rt > 0.0f ? std::min(1.0f, a.ready_timer / rt) : 1.0f);

            seen_.clear();
            world_.units_seen_by(s, seen_);
            const size_t cnt = std::min(seen_.size(), K);
            sight_n_[i] = static_cast<int32_t>(cnt);
            for (size_t k = 0; k < cnt; ++k) sight_[i * K + k] = static_cast<int32_t>(seen_[k]);
            for (uint32_t u : seen_) if (u < S) known_[static_cast<size_t>(t) * S + u] = 1;
        }
    }
    was_agent_ = agent_;
}

void BodyEnv::build_static() {
    const GameMap& m = world_.map();
    const int W = m.width(), H = m.height();
    const float cs = m.cell_size();
    static_.assign(static_cast<size_t>(kSlCount) * W * H, 0.0f);
    auto at = [&](int layer, int cx, int cy) -> float& {
        return static_[(static_cast<size_t>(layer) * H + static_cast<size_t>(cy)) * W + static_cast<size_t>(cx)];
    };
    for (int cy = 0; cy < H; ++cy)
        for (int cx = 0; cx < W; ++cx) {
            at(kSlGround, cx, cy) = m.ground_height(m.cell_center(cx, cy));
            at(kSlTerrain0 + static_cast<int>(m.terrain(cx, cy)), cx, cy) = 1.0f;
        }
    // Props: the top height above the ground of everything whose footprint covers the cell centre (thin walls and
    // hedges are widened to half a cell so they always mark the cells they cross).
    for (const Prop& pr : m.props()) {
        int layer = -1;
        switch (pr.kind) {
            case Prop::Building: layer = kSlBuilding; break;
            case Prop::Tree: layer = kSlCanopy; break;
            case Prop::Wall: layer = kSlWall; break;
            case Prop::Hedge: layer = kSlHedge; break;
            default: continue;
        }
        const bool round = pr.kind == Prop::Tree;
        const float hx = round ? 0.5f * pr.sx : std::max(0.5f * pr.sx, 0.5f * cs);
        const float hy = round ? 0.5f * pr.sx : std::max(0.5f * pr.sy, 0.5f * cs);
        const float r = std::sqrt(hx * hx + hy * hy);
        const float c = std::cos(pr.rot), sn = std::sin(pr.rot);
        for (int cy = std::max(0, m.cell_y(pr.y - r)); cy <= std::min(H - 1, m.cell_y(pr.y + r)); ++cy)
            for (int cx = std::max(0, m.cell_x(pr.x - r)); cx <= std::min(W - 1, m.cell_x(pr.x + r)); ++cx) {
                const Vec2 q = m.cell_center(cx, cy);
                const float dx = q.x - pr.x, dy = q.y - pr.y;
                const bool in = round ? dx * dx + dy * dy <= hx * hx
                                      : std::fabs(dx * c + dy * sn) <= hx && std::fabs(-dx * sn + dy * c) <= hy;
                if (in) at(layer, cx, cy) = std::max(at(layer, cx, cy), pr.sz);
            }
    }
}

std::vector<std::string> BodyEnv::proprio_names() {
    return {"pos_x", "pos_y", "ground_z", "eye_height", "heading_cos", "heading_sin", "vel_fwd", "vel_left",
            "stance_stand", "stance_crouch", "stance_prone", "stance_change", "aim_yaw", "aim_pitch", "aim_still",
            "cooldown", "under_fire", "last_move_fwd", "last_move_left", "last_turn", "last_trigger", "last_walk",
            "last_run", "last_crawl", "target_stand", "target_crouch", "target_prone", "weapon_ready"};
}

std::vector<std::string> BodyEnv::entity_names() {
    return {"alive", "team", "x", "y", "z", "heading_cos", "heading_sin", "stance", "aim_yaw", "aim_pitch",
            "vel_x", "vel_y", "structure"};
}

std::vector<std::string> BodyEnv::static_names() {
    std::vector<std::string> n = {"ground_height"};
    for (int t = 0; t < static_cast<int>(Terrain::Count); ++t)
        n.push_back(std::string("terrain_") + terrain_props(static_cast<Terrain>(t)).name);
    for (const char* s : {"building_height", "canopy_height", "wall_height", "hedge_height"}) n.push_back(s);
    return n;
}

}  // namespace sf
