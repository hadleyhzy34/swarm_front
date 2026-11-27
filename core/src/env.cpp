#include "sf/env.h"

#include <algorithm>
#include <sstream>

namespace sf {
namespace {

bool mobile(const World& w, size_t s) {
    return w.alive[s] && unit_def(static_cast<UnitType>(w.type_of[s])).category != Category::Structure;
}

const char* command_name(CommandType t) {
    switch (t) {
        case CommandType::Move: return "move";
        case CommandType::AttackMove: return "attack_move";
        case CommandType::AttackUnit: return "attack_unit";
        case CommandType::Patrol: return "patrol";
        case CommandType::Stop: return "stop";
        case CommandType::Hold: return "hold";
        case CommandType::Produce: return "produce";
        case CommandType::CancelProduce: return "cancel_produce";
        case CommandType::SetRally: return "set_rally";
        case CommandType::SetStance: return "set_stance";
    }
    return "?";
}

}  // namespace

namespace {
// Slots needed: every unit of both sides plus the HQs, rounded up to a multiple of 64.
ObsConfig fit_slots(ObsConfig obs, const EnvConfig& cfg) {
    obs.max_slots = std::max(obs.max_slots, slots_needed(cfg));
    return obs;
}
}  // namespace

Env::Env(EnvConfig cfg, ObsConfig obs)
    : cfg_(std::move(cfg)), builders_{ObservationBuilder(fit_slots(obs, cfg_)), ObservationBuilder(fit_slots(obs, cfg_))} {}

void Env::submit(Command c) {
    replay_.commands.push_back({world_.tick_count(), c});
    world_.submit(std::move(c));
}

void Env::reset(uint32_t seed, const SideBuffers& out, float* static_out) {
    world_.new_game(seed, /*default_roster=*/false);
    for (int t = 0; t < kTeams; ++t) world_.set_resources(t, 0.0f, 0.0f);
    for (auto& b : builders_) b.reset();
    replay_ = Replay{};
    replay_.seed = seed;
    over_ = false;
    winner_ = -1;

    spawn_spacing_ = spawn_units(world_, cfg_, seed, &replay_.spawns);
    world_.refresh_visibility();

    if (static_out) builders_[0].build_static(world_, static_out);
    const size_t S = static_cast<size_t>(obs_config().max_slots);
    for (int t = 0; t < kTeams; ++t) {
        builders_[t].build(world_, t, out[t]);
        was_agent_[t].assign(out[t].agent, out[t].agent + S);
    }
}

int Env::check_end() const {
    bool any[kTeams] = {false, false};
    for (size_t s = 0; s < world_.slot_count(); ++s)
        if (mobile(world_, s)) any[world_.team_of[s]] = true;
    if (!any[0] && !any[1]) return 2;
    if (!any[0]) return 1;
    if (!any[1]) return 0;
    if (world_.tick_count() >= static_cast<uint64_t>(cfg_.max_ticks)) return 2;
    return -1;
}

StepInfo Env::step(const SideActions& act, const SideBuffers& out, const std::array<float*, kTeams>& reward,
                   const std::array<uint8_t*, kTeams>& done) {
    const int S = obs_config().max_slots;
    StepInfo info;
    for (int t = 0; t < kTeams; ++t) {
        std::fill(reward[t], reward[t] + S, 0.0f);
        std::fill(done[t], done[t] + S, uint8_t{0});
    }
    if (over_) {
        info.episode_over = true;
        info.winner = winner_;
        return info;
    }

    // Generations at the start of the step: kill credit goes to the unit that was the agent in that slot.
    gen_at_start_.assign(static_cast<size_t>(S), 0);
    for (size_t s = 0; s < std::min(world_.slot_count(), static_cast<size_t>(S)); ++s) gen_at_start_[s] = world_.gen[s];

    for (int t = 0; t < kTeams; ++t) {
        cmds_.clear();
        info.apply[t] = ActionDecoder::decode(world_, t, out[t], act[t], builders_[t], cmds_);
        for (Command& c : cmds_) submit(std::move(c));
    }

    std::array<int, kTeams> side_kills{};
    for (int i = 0; i < cfg_.step_ticks && !over_; ++i) {
        world_.tick();
        world_.drain_shots();
        for (const DeathEvent& d : world_.drain_deaths()) {
            if (unit_def(d.type).category == Category::Structure) continue;
            ++info.losses[d.team];
            if (d.killer == kNoUnit) continue;
            const uint32_t ks = id_slot(d.killer);
            if (ks >= static_cast<uint32_t>(S) || gen_at_start_[ks] != id_gen(d.killer)) continue;
            for (int t = 0; t < kTeams; ++t) {
                if (!was_agent_[t][ks]) continue;
                if (t == d.team) {
                    reward[t][ks] -= cfg_.w_friendly_kill;
                } else {
                    reward[t][ks] += cfg_.w_kill;
                    ++info.kills[t];
                    ++side_kills[t];
                }
            }
        }
        const int end = check_end();
        if (end >= 0) {
            over_ = true;
            winner_ = end;
        }
    }
    replay_.end_tick = world_.tick_count();
    if (over_) replay_.winner = winner_;

    for (int t = 0; t < kTeams; ++t) {
        int before = 0;
        for (int s = 0; s < S; ++s) before += was_agent_[t][static_cast<size_t>(s)];
        builders_[t].build(world_, t, out[t]);
        const float share = before > 0 ? cfg_.w_team_kill * static_cast<float>(side_kills[t]) / static_cast<float>(before) : 0.0f;
        for (int s = 0; s < S; ++s) {
            if (!was_agent_[t][static_cast<size_t>(s)]) continue;
            const bool lost = !out[t].agent[s] || out[t].agent_reset[s];
            reward[t][s] += share + (lost ? -cfg_.w_death : cfg_.w_alive);
            if (lost || over_) done[t][s] = 1;
        }
        was_agent_[t].assign(out[t].agent, out[t].agent + S);
        for (int s = 0; s < S; ++s) info.agents[t] += out[t].agent[s];
    }
    info.episode_over = over_;
    info.winner = winner_;
    return info;
}

// ---------------------------------------------------------------- replay

std::string Replay::to_json() const {
    std::ostringstream o;
    o.precision(9);
    o << "{\n  \"version\": 1,\n  \"map\": \"" << map << "\",\n  \"seed\": " << seed << ",\n  \"end_tick\": " << end_tick
      << ",\n  \"winner\": " << winner << ",\n  \"spawns\": [";
    for (size_t i = 0; i < spawns.size(); ++i) {
        const SpawnRecord& s = spawns[i];
        o << (i ? ",\n" : "\n") << "    {\"key\": \"" << s.key << "\", \"team\": " << s.team << ", \"x\": " << s.pos.x
          << ", \"y\": " << s.pos.y << ", \"heading\": " << s.heading << "}";
    }
    o << "\n  ],\n  \"commands\": [";
    for (size_t i = 0; i < commands.size(); ++i) {
        const Command& c = commands[i].cmd;
        o << (i ? ",\n" : "\n") << "    {\"tick\": " << commands[i].tick << ", \"type\": \"" << command_name(c.type)
          << "\", \"team\": " << static_cast<int>(c.team) << ", \"units\": [";
        for (size_t k = 0; k < c.units.size(); ++k) o << (k ? ", " : "") << c.units[k];
        o << "], \"x\": " << c.point.x << ", \"y\": " << c.point.y << ", \"target\": " << c.target
          << ", \"queue\": " << (c.queue ? "true" : "false") << ", \"stance\": " << static_cast<int>(c.stance) << "}";
    }
    o << "\n  ]\n}\n";
    return o.str();
}

uint64_t Replay::run_headless() const {
    World w;
    w.new_game(seed, false);
    for (int t = 0; t < kTeams; ++t) w.set_resources(t, 0.0f, 0.0f);
    for (const SpawnRecord& s : spawns) {
        const int type = unit_registry().find(s.key);
        if (type >= 0) w.spawn(static_cast<UnitType>(type), s.team, s.pos, s.heading);
    }
    w.refresh_visibility();
    size_t next = 0;
    while (w.tick_count() < end_tick) {
        while (next < commands.size() && commands[next].tick == w.tick_count()) w.submit(commands[next++].cmd);
        w.tick();
        w.drain_shots();
        w.drain_deaths();
    }
    return w.state_hash();
}

}  // namespace sf
