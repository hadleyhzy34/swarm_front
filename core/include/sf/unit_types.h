#pragma once
// Unit types are DATA. A process-wide UnitRegistry holds every unit type's definition; the
// Godot client fills it from game/data/units/*.json (see docs/02_tutorials/03_UNITS_AND_FACTIONS.md), and
// headless tools/tests use the built-in defaults below. Simulation code never assumes which
// types exist: it reads stats through unit_def(type) and looks types up by key.
//
// Combat model: there are NO hit points. Every shot is a projectile sampled from the
// weapon's dispersion distribution and traced through the world. Whatever it physically
// intersects first is hit; a hit that defeats the target's armour destroys it.
#include <cstdint>
#include <string>
#include <vector>

#include "sf/map.h"

namespace sf {

// A unit type id is an index into the registry. The named values are only the ids of the
// BUILT-IN default table (used by tests/benchmarks); data-driven games use any id < count.
enum class UnitType : uint8_t {
    Rifleman,
    MachineGunner,
    AntiTank,
    MediumTank,
    HeavyTank,
    Artillery,
    HQ,
};
constexpr int kMaxUnitTypes = 255;

enum class Category : uint8_t { Infantry, Vehicle, Structure };
enum class WeaponClass : uint8_t { SmallArms, MachineGun, Rocket, TankGun, Howitzer, None };

struct WeaponDef {
    WeaponClass cls = WeaponClass::None;
    float range = 0.0f;         // engagement range (m); rounds fly on to 1.25x range
    float min_range = 0.0f;
    float reload = 1.0f;        // seconds between shots
    float dispersion = 0.0f;    // 1-sigma angular error in radians (stationary shooter).
                                // Indirect fire: impact scatter sigma = 1.5 m + dispersion * distance
    float penetration = 0.0f;   // mm-ish, compared with the armour facing the shot
    float blast_radius = 0.0f;  // >0: high-explosive; soft targets inside may be killed
    bool indirect = false;      // lobbed over obstacles at team-visible targets
};

// Body stances (data per unit type). Lower stances shrink the silhouette (harder to hit in the
// projectile model), steady the aim and reduce blast exposure, but must be entered/left over
// real time (matched to the transition animations) and you cannot walk while down.
enum class Stance : uint8_t { Stand = 0, Crouch = 1, Prone = 2 };
enum class StanceMode : uint8_t { Auto = 0, Stand = 1, Crouch = 2, Prone = 3 };

struct StanceDef {
    bool available = false;
    float height = 1.0f;      // silhouette height multiplier
    float dispersion = 1.0f;  // own aim error multiplier
    float blast = 1.0f;       // HE kill-probability multiplier
    float sight = 1.0f;       // sight range multiplier
    float enter_time = 0.0f;  // seconds to get down into this stance (from standing)
    float exit_time = 0.0f;   // seconds to get up from this stance
};

struct UnitDef {
    std::string key;                // stable id used by data files / scenarios, e.g. "german_rifleman"
    std::string name;               // display name
    Category category = Category::Infantry;
    MoveClass move_class = MoveClass::Foot;
    int hits_to_destroy = 1;        // 1 for every unit; structures absorb several penetrating hits
    float armor_front = 0.0f, armor_rear = 0.0f;  // 0 = soft target
    float speed = 3.0f;             // m/s on grass (0 = static)
    float turn_rate = 9.0f;         // rad/s
    float sight = 40.0f;            // metres
    float radius = 0.5f;            // collision / hit radius (m), the horizontal silhouette
    float height = 1.7f;            // vertical silhouette (m): taller targets catch more rounds
    float mass = 1.0f;              // for separation push weighting
    bool fire_on_move = false;
    float cost_manpower = 0.0f, cost_fuel = 0.0f, build_time = 5.0f;
    bool buildable = true;
    WeaponDef weapon;
    StanceDef crouch, prone;  // unavailable by default: the unit always stands
    float ready_time = 0.0f;  // seconds to bring a slung weapon up after moving (0 = always ready)

    bool has_stances() const { return crouch.available || prone.available; }
    const StanceDef* stance_def(Stance s) const {
        return s == Stance::Crouch ? &crouch : (s == Stance::Prone ? &prone : nullptr);
    }
};

class UnitRegistry {
public:
    UnitRegistry() { reset_to_builtin(); }
    void reset_to_builtin();
    void clear() { defs_.clear(); }
    // Adds (or replaces, if the key exists) a definition; returns its id, or -1 if full.
    int add(UnitDef def);
    const UnitDef& get(UnitType t) const { return defs_[static_cast<size_t>(t)]; }
    int size() const { return static_cast<int>(defs_.size()); }
    bool valid(int id) const { return id >= 0 && id < size(); }
    int find(const std::string& key_or_name) const;  // -1 if missing

private:
    std::vector<UnitDef> defs_;
};

UnitRegistry& unit_registry();
inline const UnitDef& unit_def(UnitType t) { return unit_registry().get(t); }
inline int unit_type_count() { return unit_registry().size(); }
inline bool has_weapon(const UnitDef& d) { return d.weapon.cls != WeaponClass::None; }
inline bool is_soft(const UnitDef& d) { return d.armor_front <= 0.0f; }

}  // namespace sf
