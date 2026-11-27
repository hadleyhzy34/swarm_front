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
// Rewards are per agent and only about that agent (ADR 0013): + per enemy it killed, - per own-side unit it killed,
// - when it dies, + per step alive. No team share, no side win. Per-agent outcome counters (kills, friendly kills,
// shots, hits, steps alive, died) describe each agent's own episode.
//
// Outputs (all slot-indexed; S = slots(); side-major where there is a side axis):
//   agent [2,S]           1 = a live unit of this side in this slot
//   proprio [2,S,P]       the agent's body state (ProprioFeature): pose, eye height, velocity, stance, aim, weapon,
//                         last action
//   entities [S,E]        the global entity table, every unit of both sides (EntityFeature), + entity_type [S]
//   known [2,S]           units the side knows of: its own, plus every unit one of its agents sees
//   sight [2,S,K] / sight_count [2,S]   who each agent sees from eye height (World::units_seen_by), nearest first
//   static [C,H,W]        G-buffer-like top-down map layers on the 2 m grid (StaticLayer), set at reset
//   reward [2,S], done [2,S], outcome counters [2,S]
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "sf/spawn.h"
#include "sf/world.h"

namespace sf {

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
    // Per-agent reward terms (ADR 0013)
    float w_kill = 1.0f;           // + per enemy this agent killed
    float w_friendly_kill = 1.0f;  // - per own-side unit this agent killed
    float w_death = 1.0f;          // - when this agent dies
    float w_alive = 0.002f;        // + per step alive (to be tuned)
    float w_hit = 0.0f;            // + per round of this agent that hit an enemy (optional shaping; off by default)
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
    const float* reward() const { return reward_.data(); }
    const uint8_t* done() const { return done_.data(); }
    // Per-agent outcome counters for the current episode
    const int32_t* kills() const { return kills_.data(); }
    const int32_t* friendly_kills() const { return fkills_.data(); }
    const int32_t* shots() const { return shots_.data(); }
    const int32_t* hits() const { return hits_.data(); }
    const int32_t* steps_alive() const { return steps_alive_.data(); }
    const uint8_t* died() const { return died_.data(); }
    int static_w() const { return world_.map().width(); }
    int static_h() const { return world_.map().height(); }

    static std::vector<std::string> proprio_names();
    static std::vector<std::string> entity_names();
    static std::vector<std::string> static_names();

private:
    bool is_agent(size_t s, int team) const;
    void build_static();
    void write_outputs();
    bool check_end() const;

    BodyEnvConfig cfg_;
    World world_;
    int S_ = 0;
    bool over_ = false;
    float spawn_spacing_ = 0.0f;
    std::vector<uint32_t> gen_at_start_, seen_;
    std::vector<uint8_t> agent_, known_, done_, died_, was_agent_;
    std::vector<float> proprio_, entities_, static_, reward_;
    std::vector<int32_t> entity_type_, sight_, sight_n_, kills_, fkills_, shots_, hits_, steps_alive_;
};

}  // namespace sf
