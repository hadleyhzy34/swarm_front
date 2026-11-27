#pragma once
// Per-unit observations and actions for learned agents: hand-coded perception "P1" in team-vision mode
// (docs/01_milestones/02_AI_AGENTS.md §3, docs/04_adr/0009_P1_PERCEPTION_FOR_VERTICAL_DEMO.md).
//
//  * Agent index = sim slot. Every per-agent array has max_slots rows; rows that are not live agents of the
//    observing side are zero (agent[s] == 0).
//  * Leak rule: nothing a side cannot see reaches its buffers. Enemy rows exist only while
//    World::unit_visible_to() is true, and their order fields are always zero. Enemy rasters use visible units only.
//  * All buffers are caller-owned (NumPy/torch memory through the bindings) and fully overwritten by build().
#include <cstdint>
#include <string>
#include <vector>

#include "sf/world.h"

namespace sf {

enum class TaskType : uint8_t { None = 0, TakePoint = 1, Count };

// Policy head "type". Keep = do nothing; the current order continues.
enum class ActionType : uint8_t { Keep = 0, Move, AttackMove, AttackUnit, Hold, Stop, SetStance, Count };
constexpr int kActionTypes = static_cast<int>(ActionType::Count);
constexpr int kStanceChoices = 4;  // StanceMode: auto, stand, crouch, prone

// Static map channels [C_s, H, W] at the sim cell size (2 m).
enum StaticChannel : int {
    kStTerrain0 = 0,                                       // one-hot Terrain (Grass … Bridge): 7 channels
    kStHeight = kStTerrain0 + static_cast<int>(Terrain::Count),  // ground height / 10 m
    kStPassFoot,
    kStPassVehicle,
    kStaticChannels
};

// Dynamic side channels [C_d, Hd, Wd] at cell_size * dyn_downsample.
enum DynChannel : int {
    kDyUnexplored = 0, kDyExplored, kDyVisible,            // fraction of fine cells in each visibility state
    kDyAllyInf, kDyAllyVeh, kDyAllyStruct,                 // own unit counts (× 0.25)
    kDyEnemyInf, kDyEnemyVeh, kDyEnemyStruct,              // VISIBLE enemy counts (× 0.25)
    kDyCaptureArea,                                        // 1 inside a capture radius
    kDyCaptureProgress,                                    // side-relative progress: +1 = ours, -1 = theirs
    kDyEnemyBelief,                                        // last-seen enemy density, decays; cleared where seen empty
    kDynamicChannels
};

// Self features [S, F_self]. Positions in "agent frame" are (forward, left) offsets / 100 m.
enum SelfFeature : int {
    kSfStance0 = 0,                     // 3: one-hot Stance
    kSfStanceMode0 = 3,                 // 4: one-hot StanceMode
    kSfMoving = 7,
    kSfCooldown,                        // cooldown / reload (0 without weapon)
    kSfWeaponReady,
    kSfUnderFire,
    kSfCalm,                            // min(calm, 10 s) / 10
    kSfChangingStance,
    kSfOrder0,                          // 6: one-hot OrderType of the current order (Idle if none)
    kSfOrderPoint = kSfOrder0 + 6,      // 2: current order point, agent frame
    kSfQueueLen = kSfOrderPoint + 2,    // min(orders, 4) / 4
    kSfHasPath,
    kSfTask0,                           // 2: one-hot TaskType
    kSfTaskPoint = kSfTask0 + 2,        // 2: task point, agent frame
    kSfPos = kSfTaskPoint + 2,          // 2: x / world_w, y / world_h
    kSfHeading = kSfPos + 2,            // 2: cos, sin
    kSfSinceDecision = kSfHeading + 2,  // ticks since last decision / (2 × interval), clamped to 1
    kSfHasWeapon,
    kSfEngaging,                        // has an auto-acquired target
    kSelfFeatures
};

// Entity features [S, F_ent]: one row per slot the side may know about.
enum EntFeature : int {
    kEfPresent = 0,
    kEfAlly, kEfEnemy,
    kEfCategory0,                       // 3: one-hot Category
    kEfPos = kEfCategory0 + 3,          // 2: x / world_w, y / world_h
    kEfHeading = kEfPos + 2,            // 2: cos, sin
    kEfStance0 = kEfHeading + 2,        // 3: one-hot Stance
    kEfMoving = kEfStance0 + 3,
    kEfFiredRecently,                   // fired within about the last second
    kEfIntegrity,                       // integrity / hits_to_destroy
    kEfOrder0,                          // 6: one-hot OrderType   (allies only, else 0)
    kEfOrderPoint = kEfOrder0 + 6,      // 2: order point / world size (allies only)
    kEfEngaging = kEfOrderPoint + 2,    // (allies only)
    kEntityFeatures
};

struct ObsConfig {
    int max_slots = 256;            // S = A: capacity; units in higher slots are not observed (counted)
    int k_enemy = 8;                // nearest visible enemies per agent
    int k_ally = 8;                 // nearest allies per agent
    float enemy_radius = 150.0f;    // m
    float ally_radius = 60.0f;      // m
    int dyn_downsample = 2;         // dynamic rasters at 2 × 2 m = 4 m
    int decision_interval = 10;     // ticks between periodic decisions
    float belief_decay = 0.95f;     // per build() for kDyEnemyBelief
    // Move-target crops in the agent frame (u = forward, v = left). Cell index = row * L + col, row along u.
    int crop_cells = 32;            // L
    float local_cell_m = 2.0f;
    float local_forward_m = 16.0f;  // the local crop is centred this far ahead of the agent
    float context_cell_m = 8.0f;    // the context crop is centred on the agent
};

struct ObsLayout {
    int slots = 0, k_enemy = 0, k_ally = 0;
    int static_c = 0, static_h = 0, static_w = 0;
    int dyn_c = 0, dyn_h = 0, dyn_w = 0;
    int self_f = 0, ent_f = 0;
    int action_types = kActionTypes, move_cells = 0, stance_choices = kStanceChoices;
};

// Caller-owned output buffers. Shapes in ObsLayout terms; S = slots.
struct ObsBuffers {
    float* dynamic = nullptr;          // [dyn_c, dyn_h, dyn_w]
    float* self = nullptr;             // [S, self_f]
    float* entities = nullptr;         // [S, ent_f]
    int32_t* self_type = nullptr;      // [S] unit type id of the agent, -1 if not an agent
    int32_t* ent_type = nullptr;       // [S] unit type id of the entity, -1 if the row is empty
    float* pose = nullptr;             // [S, 3] x (m), y (m), heading (rad)
    int32_t* enemy_idx = nullptr;      // [S, k_enemy] slots of the nearest visible enemies, -1 = empty
    int32_t* ally_idx = nullptr;       // [S, k_ally] slots of the nearest allies (self excluded), -1 = empty
    uint8_t* agent = nullptr;          // [S] 1 = live agent of the observing side
    uint8_t* needs_decision = nullptr; // [S]
    uint8_t* agent_reset = nullptr;    // [S] 1 = a new unit occupies this slot (zero recurrent state)
    uint8_t* action_mask = nullptr;    // [S, action_types]
};

// Owns a set of buffers for one layout (C++ callers: tests, bench, controllers). Python allocates its own.
struct ObsStorage {
    explicit ObsStorage(const ObsLayout& l);
    ObsBuffers buffers();
    std::vector<float> dynamic, self, entities, pose;
    std::vector<int32_t> self_type, ent_type, enemy_idx, ally_idx;
    std::vector<uint8_t> agent, needs_decision, agent_reset, action_mask;
};

// One action per agent slot, as parallel arrays of length S. Ignored where needs_decision was 0.
struct ActionArrays {
    const int32_t* type = nullptr;       // ActionType
    const int32_t* move_cell = nullptr;  // [0, move_cells)
    const int32_t* target = nullptr;     // [0, k_enemy): index into this agent's enemy_idx row
    const int32_t* stance = nullptr;     // StanceMode
};

struct ApplyStats {
    int commands = 0;   // Commands submitted
    int decided = 0;    // agents whose decision was consumed (Keep included)
    int invalid = 0;    // masked or out-of-range choices (ignored, counted for diagnostics)
};

// Builds observations for one side of one World and keeps the small per-slot state that decision scheduling
// and the belief channel need. One builder per (env, side). Not thread-safe; different builders are independent.
class ObservationBuilder {
public:
    explicit ObservationBuilder(const ObsConfig& cfg = {});
    const ObsConfig& config() const { return cfg_; }
    ObsLayout layout(const World& w) const;

    // Forget all per-slot state (call on a new episode).
    void reset();
    // Per-agent task (scenario or commander). Applies to the agent in `slot` until changed or the slot is reused.
    void set_task(int slot, TaskType type, Vec2 point);
    void set_task_all(const World& w, int team, TaskType type, Vec2 point);

    void build_static(const World& w, float* out) const;  // [static_c, static_h, static_w], once per map
    void build(const World& w, int team, const ObsBuffers& out);

    // Called by ActionDecoder for every agent whose decision was consumed.
    void mark_decided(int slot, uint64_t tick);
    int unobserved_slots() const { return unobserved_; }

    // Move-target geometry, shared with the Python model (same formula).
    static Vec2 move_cell_to_world(const ObsConfig& cfg, Vec2 pos, float heading, int cell);
    static std::vector<std::string> self_feature_names();
    static std::vector<std::string> entity_feature_names();
    static std::vector<std::string> static_channel_names();
    static std::vector<std::string> dynamic_channel_names();

private:
    struct SlotState {
        uint32_t gen = 0;            // generation last seen as an agent (0 = none)
        uint64_t last_decision = 0;
        bool decided_once = false;
        bool prev_under_fire = false;
        bool prev_orders_empty = false;
        int prev_enemies = 0;
        TaskType task = TaskType::None;
        Vec2 task_point{};
        uint32_t task_gen = 0;       // generation the task belongs to (0 = any unit in the slot)
    };
    ObsConfig cfg_;
    std::vector<SlotState> slots_;
    std::vector<float> belief_;
    int unobserved_ = 0;
};

// Turns the policy's actions into Commands (same path as the mouse and the scripted AI; ADR 0003).
// Decoding doesn't touch the World: the caller submits (and records) the returned commands.
class ActionDecoder {
public:
    // `obs` must be the buffers of the last build() for `team` (enemy_idx, pose, needs_decision, action_mask).
    // Appends one Command per non-Keep valid action to `out`, and marks consumed decisions in `builder`.
    static ApplyStats decode(const World& w, int team, const ObsBuffers& obs, const ActionArrays& act,
                             ObservationBuilder& builder, std::vector<Command>& out);
};

}  // namespace sf
