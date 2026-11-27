#pragma once
// M3 body env: every soldier is an ego-centric agent driving its own body (docs/01_milestones/03_EMBODIED_AGENTS.md,
// E2; ADR 0010 body control, 0011 aimed 3D shots, 0013 ego-centric agents, 0014 pretraining data).
//
// Every unit is `controlled`: nothing moves, turns, aims or fires unless the policy says so. Each control step
// (control_ticks sim ticks, 10 Hz by default) every agent gives one action:
//   continuous [kContCount] in [-1, 1]: move forward, move left (clipped to the unit disc), turn rate,
//                                        aim yaw (x 60 deg, relative to the body), aim pitch (x 15 deg)
//                                        (or, with aim_rate, aim yaw/pitch swing rates; see BodyEnvConfig)
//   discrete   [kDiscCount]:            trigger (0/1), speed mode (walk/run/crawl), stance (stand/crouch/prone, or
//                                        kStanceKeep: hold the current stance, or the one being changed to)
// Timed mechanics run in the sim, not in the action: a stance change takes the type's enter/exit time (no moving or
// firing meanwhile, the new target is only read once it is done); the trigger fires only when the reload is done,
// the weapon is up (ready_time after running) and no stance change is under way. Otherwise it does nothing.
// The round flies along the aim plus the sim's dispersion; whatever it reaches first is hit.
//
// Tasks (ADR 0015): every agent always has one task. The generator gives each agent a MOVE_TO (share
// tasks.p_move_to) or SURVIVE where it stands; a MOVE_TO that arrives hands over to SURVIVE at the goal. Rewards are
// per agent and per task: each verb has its own row of reward weights (TaskReward), and a term counts only where its
// row lists it (ADR 0015 §3). No team share, no side win (ADR 0013). Per-agent outcome counters (kills, friendly
// kills, shots, hits, steps alive, died, tasks done) describe each agent's own episode.
//
// Outputs (all slot-indexed; S = slots(); side-major where there is a side axis):
//   agent [2,S]           1 = a live unit of this side in this slot
//   proprio [2,S,P]       the agent's body state (ProprioFeature): pose, eye height, velocity, stance, aim, weapon,
//                         last action
//   entities [S,E]        the global entity table, every unit of both sides (EntityFeature), + entity_type [S]
//   known [2,S]           units the side knows of: its own, plus every unit one of its agents sees
//   sight [2,S,K] / sight_count [2,S]   who each agent sees from eye height (World::units_seen_by), nearest first
//   static [C,H,W]        G-buffer-like top-down map layers on the 2 m grid (StaticLayer), set at reset
//   task [2,S,TF]         the agent's task (TaskFeature): verb, world anchor, radius, seconds since issued
//   task_geodesic [2,S]   privileged: walking distance (m) to a MOVE_TO goal on the 2 m grid, -1 otherwise
//   embodiment [2,S,EF]   what the agent is (EmbodimentFeature): static descriptor of its unit type
//   reward [2,S], done [2,S], outcome counters [2,S]
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "sf/spawn.h"
#include "sf/world.h"

namespace sf {

// ---- Tasks (ADR 0015) ----
enum TaskVerb : int { kTaskSurvive, kTaskMoveTo, kTaskCount };

// One row of reward weights. Every term is about this agent only; all weights are magnitudes (signs are fixed).
struct TaskReward {
    float alive = 0.0f;     // + per step alive
    float death = 0.0f;     // - once, when it dies
    float friendly = 0.0f;  // - per own-side unit it killed
    float kill = 0.0f;      // + per enemy it killed
    float hit = 0.0f;       // + per round of it that hit an enemy
    float progress = 0.0f;  // + walking distance gained towards the goal / distance at issue (sums to 1 on arrival)
    float arrive = 0.0f;    // + once, on arrival
    float time = 0.0f;      // - per step until the task is done
    float outside = 0.0f;   // - per step x min(1, (d - r) / r) while farther than r from the anchor
};

// SURVIVE: alive, death, friendly fire, stay in the area. MOVE_TO: death, friendly fire, progress, arrival, time.
std::array<TaskReward, kTaskCount> default_task_rewards();
const char* task_verb_name(int verb);
int task_verb_from_name(const std::string& name);  // -1 if unknown

struct TaskGenConfig {
    float p_move_to = 0.0f;        // share of agents given a MOVE_TO at reset; the rest SURVIVE where they stand
    float goal_min = 20.0f;        // straight-line distance of a MOVE_TO goal (m)
    float goal_max = 120.0f;
    float move_tolerance = 3.0f;   // arrived when the walking distance to the goal is below this (m)
    float survive_radius = 10.0f;  // SURVIVE area around the anchor (m)
};

struct AgentTask {
    int verb = kTaskSurvive;
    Vec2 anchor{};          // world metres: SURVIVE area centre or MOVE_TO goal
    float radius = 10.0f;   // SURVIVE: area radius; MOVE_TO: arrival tolerance
    uint64_t issued_tick = 0;
    int field = -1;         // MOVE_TO: index of the goal's geodesic field
    float d0 = 0.0f;        // MOVE_TO: walking distance when issued
    float d_prev = 0.0f;    // MOVE_TO: walking distance after the last step
};

enum TaskFeature : int { kTkVerb, kTkAnchorX, kTkAnchorY, kTkRadius, kTkElapsed, kTkCount };

// Static descriptor of an agent's unit type (ADR 0015 §4): what the unit is, not the state it is in.
enum EmbodimentFeature : int {
    kEmSpeed, kEmTurnRate, kEmSight, kEmRadius, kEmHeight,             // m/s, rad/s, m, m, m
    kEmRange, kEmReload, kEmDispersion, kEmPenetration, kEmBlast,      // m, s, rad, mm, m
    kEmReadyTime,                                                      // s to raise the weapon after running
    kEmCrouch, kEmProne,                                               // 1 = stance available
    kEmCrouchTime, kEmProneTime,                                       // s to get down into it
    kEmWeapon0,                                                        // + WeaponClass one-hot (6)
    kEmCount = kEmWeapon0 + 6
};

struct BodyEnvConfig : SpawnSpec {
    BodyEnvConfig() { units = {{"rifleman", 200}}; }
    int max_ticks = 3600;      // 3 minutes
    int control_ticks = 2;     // sim ticks per control step (10 Hz)
    int sight_k = 32;          // units listed per agent's sight
    bool random_map = false;   // a new random map (random_map_spec) every episode instead of river_crossing
    // Action interface. aim_rate: the aim actions are swing rates (x kAimRate) from the current weapon direction
    // instead of absolute angles, so "hold the aim" is the zero action. deadzone: |move|, |turn| and aim rates
    // below it are exactly zero (rescaled outside), so a noisy policy can still stand still and let its aim settle.
    bool aim_rate = false;
    float deadzone = 0.0f;
    TaskGenConfig tasks;
    // Reward weights per task verb (ADR 0015 §3, initial values to be confirmed before the P1 runs).
    std::array<TaskReward, kTaskCount> task_reward = default_task_rewards();
};

enum BodyCont : int { kContMoveFwd, kContMoveLeft, kContTurn, kContAimYaw, kContAimPitch, kContCount };
enum BodyDisc : int { kDiscTrigger, kDiscSpeed, kDiscStance, kDiscCount };
constexpr int kStanceKeep = 3;  // stance action: keep the current stance / finish the change under way

enum ProprioFeature : int {
    kPrPosX, kPrPosY, kPrGroundZ, kPrEyeHeight,  // m
    kPrHeadingCos, kPrHeadingSin,
    kPrVelFwd, kPrVelLeft,                       // m/s in the body frame
    kPrStand, kPrCrouch, kPrProne,               // current stance one-hot
    kPrStanceChange,                             // remaining share of a stance transition (0 = settled)
    kPrAimYaw, kPrAimPitch,                      // rad, relative to the body
    kPrAimStill,                                 // s the aim has been steady (capped at 2)
    kPrCooldown,                                 // s until the weapon can fire
    kPrUnderFire,                                // s left of "rounds passed close" (suppression)
    kPrLastMoveFwd, kPrLastMoveLeft, kPrLastTurn, kPrLastTrigger,
    kPrLastWalk, kPrLastRun, kPrLastCrawl,
    kPrTargetStand, kPrTargetCrouch, kPrTargetProne,  // stance being changed to (= current stance when settled)
    kPrWeaponReady,                              // 1 = weapon up; else progress bringing it up after running
    kProprioCount
};

enum EntityFeature : int {
    kEnAlive, kEnTeam, kEnX, kEnY, kEnZ, kEnHeadingCos, kEnHeadingSin, kEnStance, kEnAimYaw, kEnAimPitch,
    kEnVelX, kEnVelY, kEnStructure,
    kEntityCount
};

// Heights are metres above the ground; terrain is one-hot.
enum StaticLayer : int {
    kSlGround,
    kSlTerrain0,  // + Terrain index (7 classes)
    kSlBuilding = kSlTerrain0 + static_cast<int>(Terrain::Count),
    kSlCanopy, kSlWall, kSlHedge,
    kSlCount
};

struct BodyStepInfo {
    bool episode_over = false;
    uint64_t tick = 0;
    std::array<int, kTeams> agents{};          // live agents after the step
    std::array<int, kTeams> kills{};           // enemies killed by this side's agents this step
    std::array<int, kTeams> friendly_kills{};  // own-side units killed by this side's agents this step
    std::array<int, kTeams> deaths{};          // this side's agents that died this step
    std::array<int, kTeams> shots{}, hits{};   // rounds fired; rounds that hit an enemy unit
};

class BodyEnv {
public:
    explicit BodyEnv(BodyEnvConfig cfg = {});
    const BodyEnvConfig& config() const { return cfg_; }
    int slots() const { return S_; }

    void reset(uint32_t seed);
    // cont: [2, S, kContCount] float, disc: [2, S, kDiscCount] int32. Only slots that were agents are read.
    BodyStepInfo step(const float* cont, const int32_t* disc);

    const World& world() const { return world_; }
    World& world() { return world_; }
    bool episode_over() const { return over_; }
    float spawn_spacing() const { return spawn_spacing_; }

    // Buffers (overwritten by reset/step)
    const uint8_t* agent() const { return agent_.data(); }
    const float* proprio() const { return proprio_.data(); }
    const float* entities() const { return entities_.data(); }
    const int32_t* entity_type() const { return entity_type_.data(); }
    const uint8_t* known() const { return known_.data(); }
    const int32_t* sight() const { return sight_.data(); }
    const int32_t* sight_count() const { return sight_n_.data(); }
    const float* static_layers() const { return static_.data(); }
    const float* task() const { return task_out_.data(); }
    const float* task_geodesic() const { return task_geo_.data(); }
    const float* embodiment() const { return embod_.data(); }
    const float* reward() const { return reward_.data(); }
    const uint8_t* done() const { return done_.data(); }
    // Per-agent outcome counters for the current episode
    const int32_t* kills() const { return kills_.data(); }
    const int32_t* friendly_kills() const { return fkills_.data(); }
    const int32_t* shots() const { return shots_.data(); }
    const int32_t* hits() const { return hits_.data(); }
    const int32_t* steps_alive() const { return steps_alive_.data(); }
    const uint8_t* died() const { return died_.data(); }
    const int32_t* tasks_done() const { return tasks_done_.data(); }
    const int32_t* first_verb() const { return first_verb_.data(); }  // task verb each agent started with

    // Give an agent a task (players, scenarios, tests). MOVE_TO: radius = arrival tolerance; returns false (and
    // leaves the task unchanged) if the goal can't be reached on foot. Outputs are refreshed.
    bool set_task(int team, int slot, int verb, Vec2 anchor, float radius);
    const AgentTask& task_of(int team, int slot) const { return tasks_[static_cast<size_t>(team) * S_ + slot]; }
    // Walking distance (m) from p to the goal of geodesic field `field` (bilinear between free cells; inf if none).
    float geodesic_at(int field, Vec2 p) const;
    int geodesic_field(Vec2 goal);   // computes (or reuses) the field of the goal's cell; -1 if the cell is blocked
    // After World::add_cover: rebuild the static layers, the walkable grid and the geodesic cache.
    void refresh_map();
    int static_w() const { return world_.map().width(); }
    int static_h() const { return world_.map().height(); }

    static std::vector<std::string> proprio_names();
    static std::vector<std::string> entity_names();
    static std::vector<std::string> static_names();
    static std::vector<std::string> task_names();
    static std::vector<std::string> embodiment_names();

private:
    bool is_agent(size_t s, int team) const;
    void build_static();
    void build_walkable();
    void generate_tasks(uint32_t seed);
    bool assign_move_to(size_t i, size_t slot, Vec2 goal, float tolerance);
    void write_outputs();
    bool check_end() const;

    BodyEnvConfig cfg_;
    World world_;
    int S_ = 0;
    bool over_ = false;
    float spawn_spacing_ = 0.0f;
    std::vector<uint32_t> gen_at_start_, seen_;
    std::vector<uint8_t> agent_, known_, done_, died_, was_agent_;
    std::vector<float> proprio_, entities_, static_, reward_, task_out_, task_geo_, embod_;
    std::vector<int32_t> entity_type_, sight_, sight_n_, kills_, fkills_, shots_, hits_, steps_alive_, tasks_done_,
        first_verb_;
    std::vector<AgentTask> tasks_;
    std::vector<uint8_t> walkable_;                 // [H*W] 1 = a foot soldier can stand in the cell
    std::vector<std::vector<float>> fields_;        // geodesic fields (walking metres to a goal cell)
    std::vector<std::pair<int, int>> field_cell_;   // (goal cell, field index), small linear cache
};

}  // namespace sf
