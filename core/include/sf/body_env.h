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
// With body_arm (BodyEnvConfig; M3 §3.1, user decision 2026-11-28) the discrete actions are instead two choices that
// decide which continuous values count (a parameterized action space, no deadzone needed):
//   disc[kDiscArm]  arm:  nothing (weapon held still) / aim (swing the weapon: aim yaw/pitch rates) / trigger (fire
//                         along the current aim). Aim only in a stationary body mode (treated as nothing otherwise).
//   disc[kDiscBody] body: the mode to be in: walk / run / crawl (move: move fwd/left) / stand / crouch / prone (that
//                         posture, no translation); choosing the current mode again keeps it (no separate "keep",
//                         user decision 2026-11-28). Walk and run stand up, crawl lies down. With crouch_walk a 7th
//                         option, crouch walk (move in the crouch posture; user decision 2026-11-29).
//   disc[2] is ignored. Turn counts only with arm = nothing, so aiming or firing leaves the body still.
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
// SURVIVE: stay alive in an area. MOVE_TO: walk to a place. KILL_AT: kill a designated enemy (the target).
// ENGAGE_FROM: go to a place and kill enemies from inside its area (user decision 2026-11-28, M3 §4).
// ATTACK_AREA (user decision 2026-11-28, with the first-person view; replaces KILL_AT in the mix): kill enemies inside
// a given area, from anywhere.
enum TaskVerb : int { kTaskSurvive, kTaskMoveTo, kTaskKillAt, kTaskEngageFrom, kTaskAttackArea, kTaskCount };

// One row of reward weights. Every term is about this agent only; all weights are magnitudes (signs are fixed).
struct TaskReward {
    float alive = 0.0f;     // + per step alive
    float death = 0.0f;     // - once, when it dies
    float friendly = 0.0f;  // - per own-side unit it killed
    float kill = 0.0f;      // + per enemy it killed (ENGAGE_FROM: only while inside the area; ATTACK_AREA: victims inside)
    float hit = 0.0f;       // + per round that hit an enemy (KILL_AT: the target only; ENGAGE_FROM: from inside;
                            //   ATTACK_AREA: enemies inside the area)
    float target_kill = 0.0f;  // + once, when it kills its KILL_AT target
    float progress = 0.0f;  // + each new best walking distance gained / distance at issue (sums to <= 1 on arrival)
    float arrive = 0.0f;    // + once, on arrival
    float time = 0.0f;      // - per step until the task is done (ATTACK_AREA: until its first kill)
    float outside = 0.0f;   // - per step x min(1, (d - r) / r) while farther than r from the anchor
};

// SURVIVE: alive, death, friendly fire, stay in the area. MOVE_TO: death, friendly fire, progress, arrival, time.
// KILL_AT: death, target kill, hits on the target, time. ENGAGE_FROM: death, progress, arrival, time (until there),
// then staying inside, kills and hits from inside. ATTACK_AREA: death, kills and hits of enemies inside the area,
// time until the first such kill.
std::array<TaskReward, kTaskCount> default_task_rewards();
const char* task_verb_name(int verb);
int task_verb_from_name(const std::string& name);  // -1 if unknown

struct TaskGenConfig {
    float p_move_to = 0.0f;        // share of agents given a MOVE_TO at reset
    float p_kill_at = 0.0f;        // ... a KILL_AT (needs enemies, e.g. dummies)
    float p_engage_from = 0.0f;    // ... an ENGAGE_FROM ...
    float p_attack_area = 0.0f;    // ... an ATTACK_AREA; the rest (and any that found no valid task) SURVIVE in place
    float goal_min = 20.0f;        // straight-line distance of a MOVE_TO goal (m)
    float goal_max = 120.0f;
    bool goal_log = false;         // MOVE_TO distance log-uniform in [goal_min, goal_max] (more short ones)
    float kill_min = 10.0f;        // KILL_AT: target at this straight-line distance (m)
    float kill_max = 40.0f;
    float engage_min = 10.0f;      // ENGAGE_FROM: the place at this distance from the agent (m) ...
    float engage_max = 60.0f;
    float engage_radius = 5.0f;    // ... with this radius ...
    float engage_enemy_min = 15.0f;  // ... and an enemy this far from the place (m)
    float engage_enemy_max = 40.0f;
    float attack_min = 10.0f;      // ATTACK_AREA: the area's centre this far from the agent (m), on an enemy ...
    float attack_max = 40.0f;
    float attack_radius_min = 5.0f;  // ... with a radius in this range (m); the enemy is inside it
    float attack_radius_max = 15.0f;
    // ATTACK_AREA v2 (user decision 2026-11-29): no time limit inside the task beyond a step budget; the task ends (to
    // SURVIVE where the agent stands) when the budget is spent or no live enemy is left inside the area. 0 = no budget.
    float attack_budget_s = 0.0f;
    bool attack_end_cleared = false;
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
    float d_best = 0.0f;    // MOVE_TO: smallest walking distance so far (progress pays only for beating it)
    int target = -1;        // KILL_AT: the target's slot ...
    uint32_t target_gen = 0;  // ... and generation (the slot may be reused)
    bool arrived = false;   // ENGAGE_FROM: reached the area once
    int kills_inside = 0;   // ENGAGE_FROM: kills made from inside the area; ATTACK_AREA: kills of enemies inside it
    bool target_killed = false;  // KILL_AT: this agent killed the target this step
};

// kTkTarget: KILL_AT target slot (an entities row), -1 otherwise; the observation flags that unit's seen token.
enum TaskFeature : int { kTkVerb, kTkAnchorX, kTkAnchorY, kTkRadius, kTkElapsed, kTkTarget, kTkCount };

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
    // body_arm: the arm + body action choices above (needs aim_rate; use deadzone 0). Off: trigger, speed, stance.
    bool body_arm = false;
    // aim_command (with body_arm; user decision 2026-11-28): arm = aim is an aim *command*: the aim values are the
    // direction to aim at relative to the body (x 60 deg yaw, x 15 deg pitch), and the env carries it out as one
    // committed action: the weapon swings there and is held until it has been on target for aim_settle_hold s (at
    // most aim_commit_max s), with the body still; actions are ignored meanwhile (proprio "aiming" = 1). Interrupts end
    // it early: rounds passing close (under fire rises) or the KILL_AT target dying. Precision builds only while the
    // weapon is aimed (UnitControl::aim_gated): arm = aim or trigger in a stationary mode; anything else lowers it.
    bool aim_command = false;
    float aim_settle_hold = 0.6f;
    float aim_commit_max = 1.5f;
    // crosshair (with body_arm; user decisions 2026-11-28, M3 §3.1 / §7, the first-person view): the weapon points along
    // the body (no aim yaw offset) and the view is centred on it; turn (all modes, full rate) and the aim pitch value
    // are rates (look pitch, look_pitch_rate rad/s at full); with fine_curve both map as a * |a| (small corrections
    // are easy, full rate stays). Arm = aim raises the sights (only in a stationary mode; ads_raise s), aim or trigger
    // keep them up, anything else or moving lowers them; precision only with the sights up (hip fire otherwise).
    // Trigger works in any state. No aim command / commitment. Proprio "aiming" = raise progress 0..1, "aimed" = up.
    bool crosshair = false;
    float ads_raise = 0.3f;
    float ads_spread = 1.0f;   // weapon spread multiplier with the sights up (user decision 2026-11-29: 0.5 from px3)
    // Simple sights (user decision 2026-11-29, from px4): raising takes ads_raise s, no trigger meanwhile (the env
    // ignores it); once up, the spread is fixed (ads_spread, no settle timer; turning while aimed doesn't widen it); a
    // shot drops the sights, and they can be raised again only once the weapon has reloaded. Hip fire: 2.5x.
    bool simple_sights = false;
    // Fine aim with the sights up (user decision 2026-11-29, px6): once the sights are up (as the agent saw them at the
    // start of the step), turn and look pitch run at ads_turn_scale of their full rates (1/6: turn 9 -> 1.5 rad/s, look
    // pitch 1.5 -> 0.25 rad/s), so action noise moves the crosshair ~1 deg instead of ~6. Full rates while raising.
    // 1 = off (px1-px5).
    float ads_turn_scale = 1.0f;
    float look_pitch_rate = 1.5f;
    bool fine_curve = true;
    // Body-mode movement rules (user decisions 2026-11-29; M3 §3.1). All off by default (runs before px5).
    // crouch_walk: a 7th body option, crouch walk: move in the crouch posture (World::speed_factor 0.35 of the type's
    //   speed; moving-crouched spread), weapon kept up, hip fire allowed, no sights; crouch <-> crouch walk is no
    //   posture change. Off: the body choice is clamped to the six options before it.
    bool crouch_walk = false;
    // run_steer: running is forward only, steered by the turn rate like a two-wheeled robot: move fwd in [0, 1] is
    //   the speed (backwards = stop), move left is ignored.
    bool run_steer = false;
    // strafe_speed: speed share when moving straight sideways or backwards in walk / crawl / crouch walk (and run
    //   without run_steer): x (s + (1 - s) * max(0, cos(angle from forward))^2). 1 = no penalty.
    float strafe_speed = 1.0f;
    // solid_bodies (user decision 2026-12-02): controlled infantry can't move into another unit (World::set_solid_bodies;
    //   slides along or stops, as at walls); off: bodies shove each other apart. Avoiding them is learned from the time
    //   lost (no reward term).
    bool solid_bodies = false;
    // Passive enemy dummies (task scenery, M3 §6; not opponents): side-1 units of the first unit type at random
    // passable points of the spawn area, random heading and posture (stand / crouch / prone, as the type allows). They
    // never move, turn or fire and are not agents. Use with one_side (side 0 = the agents).
    int dummies = 0;
    TaskGenConfig tasks;
    // Reward weights per task verb (ADR 0015 §3, initial values to be confirmed before the P1 runs).
    std::array<TaskReward, kTaskCount> task_reward = default_task_rewards();
};

enum BodyCont : int { kContMoveFwd, kContMoveLeft, kContTurn, kContAimYaw, kContAimPitch, kContCount };
enum BodyDisc : int { kDiscTrigger, kDiscSpeed, kDiscStance, kDiscCount };
constexpr int kStanceKeep = 3;  // stance action: keep the current stance / finish the change under way
// body_arm action set: disc[kDiscArm], disc[kDiscBody] (same slots as trigger and speed).
constexpr int kDiscArm = 0, kDiscBody = 1;
enum ArmAction : int { kArmNothing, kArmAim, kArmTrigger, kArmCount };
enum BodyMode : uint8_t { kModeWalk, kModeRun, kModeCrawl, kModeStand, kModeCrouch, kModeProne, kModeCrouchWalk,
                          kModeCount };
// The body choice is the mode itself (BodyAction == BodyMode).
enum BodyAction : int { kBodyWalk, kBodyRun, kBodyCrawl, kBodyStand, kBodyCrouch, kBodyProne, kBodyCrouchWalk,
                        kBodyCount };
inline bool mode_moves(int m) { return m == kModeWalk || m == kModeRun || m == kModeCrawl || m == kModeCrouchWalk; }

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
    kPrModeWalk, kPrModeRun, kPrModeCrawl, kPrModeStand, kPrModeCrouch, kPrModeProne,  // body mode (body_arm only)
    kPrModeCrouchWalk,                           // (crouch_walk only)
    kPrAiming, kPrAimed,                         // aim_command: an aim commitment under way; the weapon is aimed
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
    // Per agent, the last step's contacts (World::bump bits OR'ed over its ticks): 1 terrain, 2 unit, 4 blocked
    const uint8_t* bumps() const { return bumps_.data(); }
    // Per-agent outcome counters for the current episode
    const int32_t* kills() const { return kills_.data(); }
    const int32_t* friendly_kills() const { return fkills_.data(); }
    const int32_t* shots() const { return shots_.data(); }
    const int32_t* hits() const { return hits_.data(); }
    const int32_t* target_hits() const { return target_hits_.data(); }  // rounds that hit its KILL_AT target
    const int32_t* steps_alive() const { return steps_alive_.data(); }
    const uint8_t* died() const { return died_.data(); }
    const int32_t* tasks_done() const { return tasks_done_.data(); }
    const int32_t* first_verb() const { return first_verb_.data(); }  // task verb each agent started with
    // The agent's first MOVE_TO this episode: walking distance when issued (m, 0 if none) and seconds from issue to
    // arrival (-1 if it hasn't arrived). For the P1a gate: arrival time vs the walking distance at top speed.
    const float* first_d0() const { return first_d0_.data(); }
    const float* first_arrive_s() const { return first_arrive_s_.data(); }
    // ATTACK_AREA readouts per agent and episode: kills of enemies inside its areas; live enemies inside them at issue.
    const int32_t* area_kills() const { return area_kills_.data(); }
    const int32_t* area_enemies() const { return area_enemies_.data(); }

    // Give an agent a task (players, scenarios, tests). MOVE_TO: radius = arrival tolerance; returns false (and
    // leaves the task unchanged) if the goal can't be reached on foot. Outputs are refreshed.
    bool set_task(int team, int slot, int verb, Vec2 anchor, float radius);
    // KILL_AT with target_slot (a live enemy unit) as the target.
    bool set_kill_task(int team, int slot, int target_slot);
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
    void spawn_dummies(uint32_t seed);
    // body_arm action set: one agent's arm + body choice and continuous values -> its UnitControl.
    void control_body_arm(size_t i, size_t s, const float* c, const int32_t* d, float dz);
    void control_crosshair(size_t i, size_t s, const float* c, const int32_t* d);  // cfg_.crosshair
    void generate_tasks(uint32_t seed);
    bool assign_move_to(size_t i, size_t slot, Vec2 goal, float tolerance, int verb = kTaskMoveTo);
    bool assign_kill(size_t i, size_t slot, size_t target);
    void hand_over_to_survive(size_t i, Vec2 anchor);
    void write_outputs();
    bool check_end() const;

    BodyEnvConfig cfg_;
    World world_;
    int S_ = 0;
    bool over_ = false;
    float spawn_spacing_ = 0.0f;
    std::vector<uint32_t> gen_at_start_, seen_;
    std::vector<uint8_t> agent_, known_, done_, died_, was_agent_, bumps_;
    std::vector<float> first_d0_, first_arrive_s_;
    std::vector<uint8_t> mode_;                     // body_arm: each agent's body mode (BodyMode)
    std::vector<int32_t> target_hits_;              // per agent and episode: hits on its KILL_AT target
    std::vector<int32_t> area_kills_, area_enemies_;  // per agent and episode: ATTACK_AREA readouts
    int enemies_inside(int team, Vec2 c, float r) const;
    std::vector<uint8_t> dummy_;                    // [S] 1 = a passive dummy (never an agent)
    // aim_command state per agent: committing, time in the commitment, the commanded direction, under fire before
    std::vector<uint8_t> committing_, aimed_;
    std::vector<float> commit_t_, aim_tgt_yaw_, aim_tgt_pitch_, under_fire_prev_, ads_t_;
    std::vector<float> proprio_, entities_, static_, reward_, task_out_, task_geo_, embod_;
    std::vector<int32_t> entity_type_, sight_, sight_n_, kills_, fkills_, shots_, hits_, steps_alive_, tasks_done_,
        first_verb_;
    std::vector<AgentTask> tasks_;
    std::vector<uint8_t> walkable_;                 // [H*W] 1 = a foot soldier can stand in the cell
    std::vector<std::vector<float>> fields_;        // geodesic fields (walking metres to a goal cell)
    std::vector<std::pair<int, int>> field_cell_;   // (goal cell, field index), small linear cache
};

}  // namespace sf
