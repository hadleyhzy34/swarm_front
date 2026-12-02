#pragma once
// The authoritative GLOBAL game state + fixed-tick systems.
//
// Design (see docs/00_overview/02_ARCHITECTURE.md):
//  * Hot per-unit data is stored as structure-of-arrays (x[], y[], heading[], integrity[] ...) so
//    systems and future batched observation kernels can stream over it (SIMD / threads / GPU).
//  * Derived global layers (team visibility grids, spatial hash) are computed ONCE per tick.
//    Any agent's observation is then a cheap function of (global layers, agent pose) rather
//    than a per-agent query against the engine.
//  * All external control (player mouse/keyboard, scripted opponent, future AI agents) enters
//    exclusively through Command -> per-unit Order queues. That is the task interface.
#include <array>
#include <cstdint>
#include <deque>
#include <vector>

#include "sf/map.h"
#include "sf/pathfinding.h"
#include "sf/unit_types.h"

namespace sf {

constexpr int kTeams = 2;
constexpr int kTickRate = 20;
constexpr float kDt = 1.0f / static_cast<float>(kTickRate);

// Stable handle: high 32 bits = generation (starts at 1), low 32 bits = slot. 0 = none.
using UnitId = uint64_t;
constexpr UnitId kNoUnit = 0;
inline uint32_t id_slot(UnitId id) { return static_cast<uint32_t>(id & 0xFFFFFFFFu); }
inline uint32_t id_gen(UnitId id) { return static_cast<uint32_t>(id >> 32); }
inline UnitId make_id(uint32_t slot, uint32_t gen) { return (static_cast<UnitId>(gen) << 32) | slot; }

enum class OrderType : uint8_t { Idle, Move, AttackMove, AttackUnit, Patrol, Hold };

struct Order {
    OrderType type = OrderType::Idle;
    Vec2 point{};
    Vec2 point2{};  // patrol return point
    UnitId target = kNoUnit;
};

enum class CommandType : uint8_t { Move, AttackMove, AttackUnit, Patrol, Stop, Hold, Produce, CancelProduce, SetRally, SetStance };

struct Command {
    CommandType type = CommandType::Stop;
    uint8_t team = 0;
    std::vector<UnitId> units;
    Vec2 point{};
    UnitId target = kNoUnit;
    bool queue = false;  // shift-queue instead of replace
    UnitType produce{};
    StanceMode stance = StanceMode::Auto;
};

enum class ShotOutcome : uint8_t { Miss, Blocked, Deflected, Hit, Kill };

// What an aimed 3D shot (ADR 0011) ended on.
enum class HitKind : uint8_t { None = 0, Ground, Building, Tree, Cover, Unit };
enum class BodyPart : uint8_t { None = 0, Head, Torso, Legs, Hull };

struct ShotEvent {
    Vec2 from, to;        // muzzle and actual impact/end point of the sampled projectile
    WeaponClass cls;
    ShotOutcome outcome;  // Blocked = stopped by a building/trees/cover or a teammate (no friendly fire); Hit = structure damaged
    HitKind hit = HitKind::None;   // aimed shots: what the ray reached first
    BodyPart part = BodyPart::None;
    float z_from = 0.0f, z_to = 0.0f;  // aimed shots: heights (m above sea level) of muzzle and end point
    int32_t shooter = -1, target = -1;  // aimed shots: slots of the shooter and of the unit hit (-1 = none)
};

// ---- Body-level control for learned agents (ADR 0010, docs/01_milestones/03_EMBODIED_AGENTS.md §3.1) ----
enum class SpeedMode : uint8_t { Walk = 0, Run = 1, Crawl = 2 };

struct UnitControl {
    Vec2 move{};                    // desired velocity in the body frame (x = forward, y = left), length <= 1
    SpeedMode speed = SpeedMode::Walk;
    float turn = 0.0f;              // body yaw rate as a fraction of turn_rate, [-1, 1] (+ = counter-clockwise)
    float aim_yaw = 0.0f;           // weapon yaw relative to the body (rad), clamped to +-kMaxAimYaw
    float aim_pitch = 0.0f;         // weapon pitch (rad, + = up), clamped to +-kMaxAimPitch
    bool trigger = false;           // fire when able (cooldown done, weapon ready, not changing stance)
    Stance stance = Stance::Stand;  // target stance (falls back to what the unit type has)
    // Aim gating (M3 §3.1, user decision 2026-11-28): with aim_gated, precision (the settle timer) builds only while
    // the weapon is aimed (aimed = true), held still, with the body still; otherwise the timer stays at 0, so a shot
    // fired without aiming first is a hip shot (2.5x spread). Off: any stillness settles (the earlier rule).
    bool aim_gated = false;
    bool aimed = false;
    float aimed_spread = 1.0f;      // spread multiplier while aimed (sights up; M3 E6, user decision 2026-11-29)
    bool settle = true;             // false (simple sights): no settle timer; aimed = 1x, a hip shot (gated) = 2.5x
};

constexpr float kMaxAimYaw = 1.0472f;    // 60 degrees
constexpr float kMaxAimPitch = 0.2618f;  // 15 degrees
constexpr float kAimRate = 4.0f;         // rad/s the weapon can swing

struct DeathEvent {
    Vec2 pos;
    float heading;
    UnitType type;
    uint8_t team;
    UnitId killer = kNoUnit;  // shooter whose hit took the last integrity point (kNoUnit if unknown)
    UnitId unit = kNoUnit;    // the unit that died
};

struct ProductionItem {
    UnitType type;
    float remaining;  // seconds
};

// A faction is DATA (game/data/factions/*.json): which unit types a side fields. Any unit
// type may appear in any faction's roster.
struct FactionDef {
    std::string key = "default";
    int hq_type = -1;                     // unit type id of its HQ (-1 = registry key "hq")
    std::vector<UnitType> roster;         // buildable at the HQ (empty = every buildable type)
    std::vector<UnitType> ai_build_order; // what the scripted AI produces, in a loop
};

struct TeamState {
    float manpower = 0.0f, fuel = 0.0f;
    float income_manpower = 0.0f, income_fuel = 0.0f;
    std::vector<ProductionItem> queue;
    UnitId hq = kNoUnit;
    Vec2 rally{};
    bool defeated = false;
    FactionDef faction;
};

struct CapturePoint {
    Vec2 pos;
    float radius = 14.0f;
    int owner = -1;         // -1 neutral
    float progress = 0.0f;  // +1 = team 0 owns, -1 = team 1 owns
};

// Cold per-unit data (touched by order logic only).
struct UnitAux {
    std::deque<Order> orders;
    std::vector<Vec2> path;
    size_t path_idx = 0;
    Vec2 path_goal{};
    bool has_path = false;
    UnitId engage = kNoUnit;  // auto-acquired target
    UnitId fire_target = kNoUnit;
    Vec2 desired_dir{};       // movement intent this tick (unit vector or zero)
    float desired_speed = 0.0f;
    int repath_timer = 0;
    int stuck_ticks = 0;
    // Stance & weapon state (units whose type has stances / a ready_time)
    StanceMode stance_mode = StanceMode::Auto;
    Stance stance_from = Stance::Stand, stance_to = Stance::Stand;
    float stance_timer = 0.0f;   // > 0 while changing stance (cannot move or fire)
    float stance_total = 0.0f;   // duration of the current transition
    float under_fire = 0.0f;     // seconds since last being shot at / shelled nearby (counts down)
    float calm = 0.0f;           // seconds without targets or incoming fire (auto stance)
    float ready_timer = 0.0f;    // progress bringing the weapon up
    bool weapon_ready = true;
    UnitId last_hit_by = kNoUnit;  // shooter of the latest hit that cost integrity (kill credit; not hashed)
    // Body control (controlled units only)
    UnitControl control;
    float aim_yaw = 0.0f, aim_pitch = 0.0f;  // current weapon direction relative to the body
    float aim_still = 0.0f;                  // seconds the weapon direction has been steady (aim settles)
};

class World {
public:
    // default_roster=false starts with only the HQs; units then come from a scenario
    // (spawn()/set_resources()), see docs/02_tutorials/01_SCENARIOS.md.
    void new_game(uint32_t seed, bool default_roster = true);
    // Set before new_game(): the map to build (docs/02_tutorials/02_MAPS.md). Default: river_crossing_spec().
    void set_map_spec(const MapSpec& spec) { map_spec_ = spec; }
    const MapSpec& map_spec() const { return map_spec_; }
    void set_resources(int team, float manpower, float fuel);
    // Set before new_game(): decides the HQ type, HQ roster and AI build order of a team.
    void set_faction(int team, FactionDef faction);
    bool can_produce(int team, UnitType type) const;
    // Forward direction of a team's HQ (towards the map centre): the frame scenarios use.
    Vec2 hq_forward(int team) const;
    // Re-run visibility now (after scenario spawns, so the first frame shows them).
    void refresh_visibility() { rebuild_spatial(); update_visibility(); }

    // Deterministic input: commands are buffered and applied at the start of the next tick.
    void submit(Command cmd) { pending_.push_back(std::move(cmd)); }
    void tick();

    // ---- Queries ----
    const GameMap& map() const { return map_; }
    uint64_t tick_count() const { return tick_; }
    float game_time() const { return static_cast<float>(tick_) * kDt; }
    size_t slot_count() const { return x.size(); }
    bool valid(UnitId id) const;
    int slot_of(UnitId id) const { return valid(id) ? static_cast<int>(id_slot(id)) : -1; }
    UnitId id_of(size_t slot) const { return make_id(static_cast<uint32_t>(slot), gen[slot]); }
    Vec2 pos(size_t s) const { return {x[s], y[s]}; }
    size_t alive_count() const { return alive_count_; }
    const UnitAux& aux_of(size_t s) const { return aux_[s]; }

    const TeamState& team(int t) const { return teams_[t]; }
    const std::vector<CapturePoint>& capture_points() const { return captures_; }
    int winner() const { return winner_; }

    // Visibility layers: 0 = unexplored, 1 = explored (fogged), 2 = visible now.
    const std::vector<uint8_t>& visibility(int t) const { return vis_[t]; }
    bool cell_visible(int t, int cx, int cy) const;
    bool unit_visible_to(size_t s, int viewer_team) const;  // viewer < 0 = sees everything

    // Nearest alive unit within radius (team_filter -1 = any team; viewer_team -1 = ignore fog).
    UnitId pick_unit(Vec2 p, float radius, int team_filter, int viewer_team) const;

    // Events accumulate until drained (renderer / logs).
    std::vector<ShotEvent> drain_shots() { auto v = std::move(shots_); shots_.clear(); return v; }
    std::vector<DeathEvent> drain_deaths() { auto v = std::move(deaths_); deaths_.clear(); return v; }

    // Spatial hash query over alive units. f(slot) for each unit whose centre is within r.
    template <typename F>
    void query_radius(Vec2 c, float r, F&& f) const;

    // Hash of the full simulation state, for determinism tests and replay verification.
    uint64_t state_hash() const;

    // ---- Body-level control (ADR 0010). Set between ticks; held until changed. ----
    void set_controlled(UnitId id, bool on);
    void set_control(UnitId id, const UnitControl& c);
    bool is_controlled(size_t s) const { return s < controlled.size() && controlled[s]; }
    float muzzle_height(size_t s) const;          // above the unit's surface, by stance
    float eye_height(size_t s) const { return muzzle_height(s) + 0.1f; }
    // Aimed 3D ray against ground, buildings, trees and unit hitboxes; ignores `exclude`. For tests and probes.
    struct RayHit { float t = 0.0f; HitKind kind = HitKind::None; int unit = -1; BodyPart part = BodyPart::None; };
    RayHit trace_ray(const float origin[3], const float dir[3], float max_len, size_t exclude, bool soft_canopy);

    UnitId spawn(UnitType type, int team, Vec2 p, float heading);

    // ---- Unit-level sight from eye height (ADR 0011, M3 §3.4) ----
    // Observer s sees unit t when t is within s's sight range (type sight x stance multiplier), inside the field of
    // view (kSightHalfFov either side of the body heading; any direction within kSightNear), and the line from s's
    // eye to t's head or torso centre is clear of ground, buildings, tree trunks, dense canopy (>= kSightCanopy m
    // crossed), walls, hedges and wrecks. Units don't block sight. Deterministic (no random rolls).
    static constexpr float kSightHalfFov = 1.0472f;  // 60 deg
    static constexpr float kSightNear = 5.0f;        // m: noticed in any direction
    static constexpr float kSightCanopy = 4.0f;      // m of canopy that hides what is behind it
    bool unit_sees(size_t s, size_t t);
    // Every alive unit (either side, not s itself) that s sees, appended to out as slots, nearest first.
    void units_seen_by(size_t s, std::vector<uint32_t>& out);
    // The eye-to-point line test itself (points in world metres, z absolute).
    bool sight_clear(const float eye[3], const float point[3]);
    float sight_range(size_t s) const;
    // Sight target points of t (head and torso centre, or hull centre and top for vehicles), z absolute.
    void sight_points(size_t t, float out[2][3]) const;

    // ---- Cover for aimed rays (ADR 0011) ----
    // A destroyed vehicle leaves its hull as a box that stops rounds (centre x, y; yaw; half extents; on the ground).
    struct Wreck { float x, y, rot, hx, hy, hz; };
    const std::vector<Wreck>& wrecks() const { return wrecks_; }
    // Scenarios and tests: add a wall / hedge / building prop after new_game() (it joins the ray index).
    void add_cover(const Prop& p);
    // Low cover blocks bodies too (M3 P0): true if a disc of radius r at p overlaps a wall or hedge footprint.
    // Applied to controlled infantry only; M2 pathfinding doesn't know about walls yet.
    bool cover_blocks(Vec2 p, float r) const;

    // ---- Global state, structure-of-arrays (indexed by slot) ----
    std::vector<float> x, y, heading, cooldown;
    std::vector<uint16_t> integrity;  // penetrating hits left before destruction (1 for units)
    std::vector<float> prev_x, prev_y, prev_heading;  // for render interpolation
    std::vector<uint8_t> team_of, type_of, alive, moving;
    // Per slot, set each tick by update_movement for controlled infantry (M3, user decision 2026-12-02): kBumpTerrain =
    // the commanded step went into terrain (building, water, wall, hedge), kBumpUnit = it came closer to another unit
    // than the bodies' spacing, kBumpBlocked = the unit moved less than half the commanded step.
    std::vector<uint8_t> bump;
    static constexpr uint8_t kBumpTerrain = 1, kBumpUnit = 2, kBumpBlocked = 4;
    // Solid bodies (M3, user decision 2026-12-02): controlled infantry can't move closer to another live unit than the
    // bodies' spacing (radii + 0.2 m), as with walls (it slides along or stops); off: units shove each other apart.
    void set_solid_bodies(bool on) { solid_bodies_ = on; }
    bool solid_bodies() const { return solid_bodies_; }
    std::vector<uint8_t> controlled;  // 1 = driven by UnitControl (ADR 0010): no orders, auto-targeting or auto-fire
    std::vector<uint8_t> stance;  // Stance (current, settled)
    std::vector<uint32_t> gen;

private:
    void apply_command(const Command& c);
    void issue_group(const Command& c, OrderType ot);
    void update_economy();
    void update_captures();
    void rebuild_spatial();
    void update_visibility();
    void update_orders();
    void update_stances();
    void update_controlled_body(size_t s);
    ShotOutcome resolve_part_hit(size_t shooter, size_t t, BodyPart part, Vec2 from);
    float stance_mult_height(size_t s) const;
    float stance_mult_dispersion(size_t s) const;
    float stance_mult_blast(size_t s) const;
    void update_combat();
    void update_movement();
    void cleanup_and_victory();

    void kill(size_t s);
    void push_order(size_t s, const Order& o, bool queue);
    void pop_order(size_t s);
    bool follow_path(size_t s, Vec2 goal, float arrive_radius);
    UnitId acquire_target(size_t s, float max_range) const;
    void fire(size_t s, size_t t);
    void fire_aimed(size_t s);  // controlled units: 3D ray along the unit's aim (ADR 0011)
    void build_prop_index();
    float speed_factor(size_t s) const;  // controlled units: max speed fraction by stance and speed mode
    float move_dispersion(size_t s) const;
    float trace_terrain(Vec2 from, Vec2 dir, float max_len);
    ShotOutcome resolve_hit(size_t shooter, size_t target, Vec2 from);
    ShotOutcome detonate(size_t shooter, Vec2 p, size_t exclude);
    Vec2 spawn_point_near(Vec2 p, MoveClass mc, int team);

    GameMap map_;
    MapSpec map_spec_ = river_crossing_spec();
    Pathfinder pathfinder_;
    Rng rng_;
    uint64_t tick_ = 0;
    int winner_ = -1;
    int path_budget_ = 0;  // A* searches allowed this tick (spreads big group orders over ticks)
    size_t alive_count_ = 0;

    std::vector<UnitAux> aux_;
    bool solid_bodies_ = false;
    std::vector<uint32_t> free_slots_;
    std::array<TeamState, kTeams> teams_{};
    std::array<FactionDef, kTeams> factions_{};
    std::vector<CapturePoint> captures_;
    std::vector<Command> pending_;
    std::vector<ShotEvent> shots_;
    std::vector<DeathEvent> deaths_;

    // Visibility per team (global derived layer).
    std::array<std::vector<uint8_t>, kTeams> vis_;

    // Spatial hash (counting-sort buckets, rebuilt each tick).
    static constexpr float kBucket = 8.0f;
    int bw_ = 0, bh_ = 0;
    std::vector<uint32_t> bucket_start_, bucket_items_, bucket_cursor_;

    // Double-buffered movement output (lets movement run in parallel later).
    std::vector<float> next_x_, next_y_;

    // Static prop index (buildings, trees) for 3D rays: 8 m buckets, built once per map.
    static constexpr float kPropBucket = 8.0f;
    int pw_ = 0, ph_ = 0;
    std::vector<uint32_t> prop_start_, prop_items_;
    std::vector<uint32_t> prop_stamp_;
    std::vector<float> prop_z0_;  // per prop: ground level its ray volume starts from
    uint32_t stamp_ = 0;
    std::vector<Wreck> wrecks_;
};

template <typename F>
void World::query_radius(Vec2 c, float r, F&& f) const {
    int x0 = clamp(static_cast<int>((c.x - r) / kBucket), 0, bw_ - 1);
    int x1 = clamp(static_cast<int>((c.x + r) / kBucket), 0, bw_ - 1);
    int y0 = clamp(static_cast<int>((c.y - r) / kBucket), 0, bh_ - 1);
    int y1 = clamp(static_cast<int>((c.y + r) / kBucket), 0, bh_ - 1);
    float r2 = r * r;
    for (int by = y0; by <= y1; ++by) {
        for (int bx = x0; bx <= x1; ++bx) {
            int b = by * bw_ + bx;
            for (uint32_t k = bucket_start_[b]; k < bucket_start_[b + 1]; ++k) {
                uint32_t s = bucket_items_[k];
                if (!alive[s]) continue;
                float dx = x[s] - c.x, dy = y[s] - c.y;
                if (dx * dx + dy * dy <= r2) f(static_cast<size_t>(s));
            }
        }
    }
}

}  // namespace sf
