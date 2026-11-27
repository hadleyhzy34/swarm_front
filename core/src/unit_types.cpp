#include "sf/unit_types.h"

namespace sf {

namespace {
using WC = WeaponClass;

UnitDef make(const char* key, const char* name, Category cat, MoveClass mc, int hits, float arm_f, float arm_r,
             float speed, float turn, float sight, float radius, float height, float mass, bool fire_move,
             float mp, float fuel, float build, bool buildable, WeaponDef w) {
    UnitDef d;
    d.key = key; d.name = name; d.category = cat; d.move_class = mc; d.hits_to_destroy = hits;
    d.armor_front = arm_f; d.armor_rear = arm_r; d.speed = speed; d.turn_rate = turn; d.sight = sight;
    d.radius = radius; d.height = height; d.mass = mass; d.fire_on_move = fire_move;
    d.cost_manpower = mp; d.cost_fuel = fuel; d.build_time = build; d.buildable = buildable; d.weapon = w;
    return d;
}
}  // namespace

// Built-in defaults: the same units as game/data/units/*.json, so headless tests and tools
// work without the data files. Order matches the UnitType enum.
void UnitRegistry::reset_to_builtin() {
    // clang-format off
    //                     cls             range  min   reload disp    pen    blast  indirect
    const WeaponDef rifle    {WC::SmallArms,  32.f,  0.f, 1.6f,  0.035f,   2.f, 0.0f, false};
    const WeaponDef mg       {WC::MachineGun, 40.f,  0.f, 0.22f, 0.060f,   4.f, 0.0f, false};
    const WeaponDef bazooka  {WC::Rocket,     30.f,  0.f, 5.5f,  0.030f, 110.f, 1.5f, false};
    const WeaponDef med_gun  {WC::TankGun,    48.f,  0.f, 4.0f,  0.012f,  90.f, 2.0f, false};
    const WeaponDef heavy_gun{WC::TankGun,    58.f,  0.f, 6.0f,  0.010f, 150.f, 2.5f, false};
    const WeaponDef howitzer {WC::Howitzer,  130.f, 28.f, 8.0f,  0.035f,  70.f, 7.0f, true};
    const WeaponDef hq_mg    {WC::MachineGun, 36.f,  0.f, 0.35f, 0.060f,   4.f, 0.0f, false};
    using C = Category; using M = MoveClass;
    defs_ = {
    //    key              name              category     move        hits armF   armR  speed turn  sight rad   height mass  fireMove mp     fuel   build buildable weapon
    make("rifleman",       "Rifleman",       C::Infantry, M::Foot,     1,   0.f,  0.f, 3.6f, 9.0f, 42.f, 0.5f, 1.7f,  1.f, true,   50.f,   0.f,  4.f, true,  rifle),
    make("machine_gunner", "Machine Gunner", C::Infantry, M::Foot,     1,   0.f,  0.f, 3.0f, 9.0f, 42.f, 0.5f, 1.7f,  1.f, false,  70.f,   0.f,  6.f, true,  mg),
    make("anti_tank",      "Anti-Tank Team", C::Infantry, M::Foot,     1,   0.f,  0.f, 3.2f, 9.0f, 38.f, 0.5f, 1.7f,  1.f, false,  80.f,  10.f,  6.f, true,  bazooka),
    make("medium_tank",    "Medium Tank",    C::Vehicle,  M::Vehicle,  1,  80.f, 40.f, 8.0f, 1.3f, 46.f, 2.2f, 2.6f, 30.f, true,  160.f,  80.f, 14.f, true,  med_gun),
    make("heavy_tank",     "Heavy Tank",     C::Vehicle,  M::Vehicle,  1, 125.f, 60.f, 5.0f, 0.8f, 46.f, 2.7f, 2.9f, 50.f, true,  260.f, 150.f, 22.f, true,  heavy_gun),
    make("field_howitzer", "Field Howitzer", C::Vehicle,  M::Vehicle,  1,  10.f, 10.f, 2.6f, 1.2f, 32.f, 1.8f, 1.9f, 15.f, false, 130.f,  60.f, 16.f, true,  howitzer),
    make("hq",             "Headquarters",   C::Structure,M::Vehicle, 12,  60.f, 60.f, 0.0f, 0.0f, 55.f, 4.5f, 6.5f, 1e6f, true,    0.f,   0.f,  0.f, false, hq_mg),
    };
    // clang-format on
}

int UnitRegistry::add(UnitDef def) {
    int existing = find(def.key);
    if (existing >= 0) {
        defs_[static_cast<size_t>(existing)] = std::move(def);
        return existing;
    }
    if (size() >= kMaxUnitTypes) return -1;
    defs_.push_back(std::move(def));
    return size() - 1;
}

int UnitRegistry::find(const std::string& key_or_name) const {
    for (size_t i = 0; i < defs_.size(); ++i)
        if (defs_[i].key == key_or_name) return static_cast<int>(i);
    for (size_t i = 0; i < defs_.size(); ++i)
        if (defs_[i].name == key_or_name) return static_cast<int>(i);
    return -1;
}

UnitRegistry& unit_registry() {
    static UnitRegistry registry;
    return registry;
}

}  // namespace sf
