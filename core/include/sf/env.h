#pragma once
// Self-play battle environment (docs/01_milestones/02_AI_AGENTS.md, "Vertical demo").
//
// One Env = one World where BOTH sides are agents controlled by the policy. Production is off. Two spawn layouts:
//   Uniform (default): all 2N units spread evenly over the whole map, the two sides interleaved like a checkerboard,
//                      so every agent starts with enemies and allies nearby and no samples are spent marching.
//   Blocks:            one block per side, start_distance metres from the map centre on its own HQ's side (M2 runs).
//
// Reward is per agent and per step: kills credited to the shooter, a penalty on death, a small bonus for every step
// alive, and an optional share of the side's kills. An episode ends when a side has no mobile units left, or after
// max_ticks.
//
// Everything the policy does goes through Commands, and every Command is recorded, so a Replay
// (map, seed, spawns, commands) reproduces the game bit for bit (ADR 0001, 0003).
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "sf/obs.h"
#include "sf/spawn.h"
#include "sf/world.h"

namespace sf {

// Units and start layout (sf/spawn.h) + timing and rewards.
struct EnvConfig : SpawnSpec {
    int max_ticks = 3600;          // 3 minutes
    int step_ticks = 5;            // sim ticks per env step (4 steps/s)
    // Per-agent reward terms
    float w_kill = 1.0f;           // + per enemy this agent destroyed
    float w_friendly_kill = 1.0f;  // - per own unit this agent destroyed (HE splash)
    float w_death = 1.0f;          // - when this agent is destroyed
    float w_alive = 0.002f;        // + per step this agent survives
    float w_team_kill = 0.1f;      // + side's enemy kills this step, split over the side's agents at step start
};

using SideBuffers = std::array<ObsBuffers, kTeams>;
using SideActions = std::array<ActionArrays, kTeams>;

struct CommandRecord {
    uint64_t tick = 0;  // World::tick_count() when submitted (applied at the start of tick + 1)
    Command cmd;
};

struct Replay {
    std::string map = "river_crossing";
    uint32_t seed = 0;
    std::vector<SpawnRecord> spawns;
    std::vector<CommandRecord> commands;
    uint64_t end_tick = 0;
    int winner = -1;  // 0/1, 2 draw, -1 unfinished
    std::string to_json() const;
    // Rebuilds the game in a fresh World (built-in unit registry) and runs it to end_tick.
    // Returns World::state_hash() at the end; tests use it to prove determinism.
    uint64_t run_headless() const;
};

struct StepInfo {
    bool episode_over = false;
    int winner = -1;                   // when over: 0/1 = the side with units left, 2 = draw (timeout or both gone)
    std::array<int, kTeams> kills{};   // enemy mobile units destroyed by this side's agents this step
    std::array<int, kTeams> losses{};  // this side's mobile units destroyed this step (any cause)
    std::array<int, kTeams> agents{};  // live agents after the step
    std::array<ApplyStats, kTeams> apply{};
};

class Env {
public:
    explicit Env(EnvConfig cfg = {}, ObsConfig obs = {});
    const EnvConfig& config() const { return cfg_; }
    const ObsConfig& obs_config() const { return builders_[0].config(); }
    ObsLayout layout() const { return builders_[0].layout(world_); }

    // New episode. Writes each side's first observation into out[team], and the static map into static_out if
    // non-null ([static_c, static_h, static_w]; the same for both sides).
    void reset(uint32_t seed, const SideBuffers& out, float* static_out = nullptr);

    // Applies each side's actions to its agents flagged in the previous observation, advances step_ticks (or to
    // the end of the episode), then writes the next observations. reward[t][s] / done[t][s] are per agent slot:
    //   reward: for every slot that was an agent of side t in the previous observation;
    //   done = 1 if that agent was destroyed during the step, or the episode ended.
    // After an episode ends, call reset() before stepping again.
    StepInfo step(const SideActions& act, const SideBuffers& out, const std::array<float*, kTeams>& reward,
                  const std::array<uint8_t*, kTeams>& done);

    const World& world() const { return world_; }
    World& world() { return world_; }
    const Replay& replay() const { return replay_; }
    bool episode_over() const { return over_; }
    float spawn_spacing() const { return spawn_spacing_; }  // grid spacing of the last Uniform reset (m)

private:
    void submit(Command c);
    int check_end() const;

    EnvConfig cfg_;
    World world_;
    std::array<ObservationBuilder, kTeams> builders_;
    Replay replay_;
    bool over_ = false;
    int winner_ = -1;
    float spawn_spacing_ = 0.0f;
    std::array<std::vector<uint8_t>, kTeams> was_agent_;
    std::vector<uint32_t> gen_at_start_;
    std::vector<Command> cmds_;
};

}  // namespace sf
