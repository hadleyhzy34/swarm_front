#pragma once
// A Game = the World plus whoever is driving each team.
// Team 0 is the human (commands arrive from the Godot client); team 1 is a placeholder
// scripted opponent. Later, the agent hierarchy plugs in here as just another controller
// that emits the same Commands.
#include <memory>
#include <vector>

#include "sf/world.h"

namespace sf {

class Controller {
public:
    virtual ~Controller() = default;
    virtual void update(World& world) = 0;  // called once per tick, before World::tick()
};

class ScriptedOpponent final : public Controller {
public:
    explicit ScriptedOpponent(int team) : team_(team) {}
    void update(World& world) override;

private:
    void think_production(World& w);
    void think_army(World& w);

    int team_;
    size_t build_idx_ = 0;
    int wave_size_ = 6;
    bool opened_ = false;
};

class Game {
public:
    void new_game(uint32_t seed, bool ai_opponent = true, bool default_roster = true);
    // Give a team to the scripted opponent (true) or leave it to the player/external controller.
    void set_ai(int team, bool enabled);
    void tick();
    World& world() { return world_; }
    const World& world() const { return world_; }

private:
    World world_;
    std::vector<std::unique_ptr<Controller>> controllers_;
    std::array<bool, kTeams> ai_teams_{};
};

}  // namespace sf
