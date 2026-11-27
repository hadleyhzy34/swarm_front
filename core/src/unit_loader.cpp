#include "sf/unit_loader.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

namespace sf {

UnitDef unit_def_from_json(const std::string& key, const Json& j) {
    auto f = [](const Json& o, const char* k, float def) { return static_cast<float>(o.get_num(k, def)); };
    UnitDef u;
    u.key = key;
    u.name = j.get_str("name", key);
    const std::string cat = j.get_str("category", "infantry");
    u.category = cat == "vehicle" ? Category::Vehicle : (cat == "structure" ? Category::Structure : Category::Infantry);
    const std::string mc = j.get_str("move_class", u.category == Category::Infantry ? "foot" : "vehicle");
    u.move_class = mc == "foot" ? MoveClass::Foot : MoveClass::Vehicle;
    u.hits_to_destroy = static_cast<int>(j.get_num("hits_to_destroy", 1.0));
    const Json& armor = j["armor"];
    u.armor_front = f(armor, "front", 0.0f);
    u.armor_rear = f(armor, "rear", u.armor_front);
    u.speed = f(j, "speed", 3.0f);
    u.turn_rate = f(j, "turn_rate", u.category == Category::Infantry ? 9.0f : 1.2f);
    u.sight = f(j, "sight", 40.0f);
    u.radius = f(j, "radius", 0.5f);
    u.height = f(j, "height", 1.7f);
    u.mass = f(j, "mass", 1.0f);
    u.fire_on_move = j.get_bool("fire_on_move", false);
    const Json& cost = j["cost"];
    u.cost_manpower = f(cost, "manpower", 0.0f);
    u.cost_fuel = f(cost, "fuel", 0.0f);
    u.build_time = f(cost, "build_time", 5.0f);
    u.buildable = j.get_bool("buildable", true);
    if (j.has("weapon")) {
        const Json& wd = j["weapon"];
        static const std::pair<const char*, WeaponClass> kClasses[] = {
            {"small_arms", WeaponClass::SmallArms}, {"machine_gun", WeaponClass::MachineGun},
            {"rocket", WeaponClass::Rocket},         {"tank_gun", WeaponClass::TankGun},
            {"howitzer", WeaponClass::Howitzer}};
        const std::string wc = wd.get_str("class", "small_arms");
        u.weapon.cls = WeaponClass::SmallArms;
        for (const auto& c : kClasses)
            if (wc == c.first) u.weapon.cls = c.second;
        u.weapon.range = f(wd, "range", 30.0f);
        u.weapon.min_range = f(wd, "min_range", 0.0f);
        u.weapon.reload = f(wd, "reload", 1.5f);
        u.weapon.dispersion = f(wd, "dispersion", 0.04f);
        u.weapon.penetration = f(wd, "penetration", 2.0f);
        u.weapon.blast_radius = f(wd, "blast_radius", 0.0f);
        u.weapon.indirect = wd.get_bool("indirect", false);
    }
    u.ready_time = f(j, "ready_time", 0.0f);
    const Json& stances = j["stances"];
    for (const char* name : {"crouch", "prone"}) {
        if (!stances.has(name)) continue;
        const Json& sd = stances[name];
        const bool crouch = std::string(name) == "crouch";
        StanceDef& out = crouch ? u.crouch : u.prone;
        out.available = true;
        out.height = f(sd, "height", crouch ? 0.62f : 0.3f);
        out.dispersion = f(sd, "dispersion", 1.0f);
        out.blast = f(sd, "blast", 1.0f);
        out.sight = f(sd, "sight", 1.0f);
        out.enter_time = f(sd, "enter_time", 0.8f);
        out.exit_time = f(sd, "exit_time", 0.8f);
    }
    return u;
}

int load_unit_types_dir(const std::string& dir, std::vector<std::string>* errors) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(dir, ec))
        if (e.is_regular_file() && e.path().extension() == ".json") files.push_back(e.path());
    if (ec) {
        if (errors) errors->push_back("cannot read " + dir + ": " + ec.message());
        return -1;
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) { return a.stem() < b.stem(); });

    UnitRegistry& reg = unit_registry();
    reg.clear();
    int n = 0;
    for (const fs::path& p : files) {
        std::ifstream in(p);
        std::stringstream ss;
        ss << in.rdbuf();
        std::string err;
        const Json j = Json::parse(ss.str(), &err);
        if (!j.is_object()) {
            if (errors) errors->push_back(p.string() + ": " + (err.empty() ? "not a JSON object" : err));
            continue;
        }
        if (reg.add(unit_def_from_json(p.stem().string(), j)) < 0) {
            if (errors) errors->push_back(p.string() + ": registry full");
            continue;
        }
        ++n;
    }
    return n;
}

}  // namespace sf
