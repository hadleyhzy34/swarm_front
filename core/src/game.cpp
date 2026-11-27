#include "sf/game.h"
#include "sf/unit_types.h"

#include <algorithm>

namespace sf {

void Game::new_game(uint32_t seed, bool ai_opponent, bool default_roster) {
  world_.new_game(seed, default_roster);
  controllers_.clear();
  ai_teams_ = {false, false};
  if (ai_opponent)
    set_ai(1, true);
}

void Game::set_ai(int team, bool enabled) {
  if (team < 0 || team >= kTeams)
    return;
  ai_teams_[team] = enabled;
  controllers_.clear();
  for (int t = 0; t < kTeams; ++t)
    if (ai_teams_[t])
      controllers_.push_back(std::make_unique<ScriptedOpponent>(t));
}

void Game::tick() {
  for (auto &c : controllers_)
    c->update(world_);
  world_.tick();
}

// ---------------------------------------------------------------- scripted
// opponent Deliberately simple and rule-based: it exists so the platform is
// playable before the agent system lands. It only uses the public Command
// interface, like the human does.

void ScriptedOpponent::update(World &w) {
  uint64_t t = w.tick_count();
  if (t % kTickRate != 7)
    return; // think once per second
  think_production(w);
  if ((t / kTickRate) % 3 == 0)
    think_army(w);
}

void ScriptedOpponent::think_production(World &w) {
  // Build order comes from the team's faction (data); fall back to its roster.
  const TeamState &ts = w.team(team_);
  std::vector<UnitType> fallback;
  if (ts.faction.ai_build_order.empty() && ts.faction.roster.empty()) {
    // No faction data (headless default): a generic build order, by key.
    static const char *kKeys[] = {"rifleman", "rifleman", "machine_gunner", "anti_tank", "medium_tank",
                                  "rifleman", "anti_tank", "rifleman", "machine_gunner", "heavy_tank",
                                  "rifleman", "field_howitzer", "medium_tank"};
    for (const char *k : kKeys) {
      int id = unit_registry().find(k);
      if (id >= 0)
        fallback.push_back(static_cast<UnitType>(id));
    }
  }
  const std::vector<UnitType> &order = !fallback.empty() ? fallback
                                       : ts.faction.ai_build_order.empty() ? ts.faction.roster
                                                                           : ts.faction.ai_build_order;
  if (order.empty() || ts.queue.size() >= 2 || !w.valid(ts.hq))
    return;
  UnitType ut = order[build_idx_ % order.size()];
  if (!w.can_produce(team_, ut)) {
    ++build_idx_;  // not in roster / not buildable: skip it
    return;
  }
  const UnitDef &d = unit_def(ut);
  if (ts.manpower < d.cost_manpower || ts.fuel < d.cost_fuel)
    return;
  Command c;
  c.type = CommandType::Produce;
  c.team = static_cast<uint8_t>(team_);
  c.produce = ut;
  w.submit(std::move(c));
  ++build_idx_;
}

void ScriptedOpponent::think_army(World &w) {
  const int enemy = 1 - team_;
  int hq_slot = w.slot_of(w.team(team_).hq);
  if (hq_slot < 0)
    return;
  const Vec2 hq = w.pos(static_cast<size_t>(hq_slot));

  std::vector<UnitId> idle;
  bool threatened = false;
  for (size_t s = 0; s < w.slot_count(); ++s) {
    if (!w.alive[s])
      continue;
    if (w.team_of[s] == team_) {
      if (unit_def(static_cast<UnitType>(w.type_of[s])).speed > 0.0f &&
          w.aux_of(s).orders.empty())
        idle.push_back(w.id_of(s));
    } else if (w.team_of[s] == enemy && w.unit_visible_to(s, team_) &&
               dist(w.pos(s), hq) < 50.0f) {
      threatened = true;
    }
  }
  if (idle.empty())
    return;

  auto attack_move = [&](std::vector<UnitId> units, Vec2 p) {
    Command c;
    c.type = CommandType::AttackMove;
    c.team = static_cast<uint8_t>(team_);
    c.units = std::move(units);
    c.point = p;
    w.submit(std::move(c));
  };

  if (threatened) {
    attack_move(idle, hq);
    return;
  }

  const auto &caps = w.capture_points();
  std::vector<size_t> order(caps.size());
  for (size_t i = 0; i < caps.size(); ++i)
    order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return dist(caps[a].pos, hq) < dist(caps[b].pos, hq);
  });

  if (!opened_) {
    // Opening: split the starting company between the nearest point and the
    // centre.
    opened_ = true;
    size_t half = idle.size() / 2;
    std::vector<UnitId> a(idle.begin(), idle.begin() + static_cast<long>(half)),
        b(idle.begin() + static_cast<long>(half), idle.end());
    if (!order.empty())
      attack_move(a, caps[order[0]].pos);
    if (order.size() > 1)
      attack_move(b, caps[order[1]].pos);
    return;
  }

  if (static_cast<int>(idle.size()) < wave_size_)
    return;
  Vec2 target = w.map().hq_site(enemy);
  for (size_t i : order) {
    if (caps[i].owner != team_) {
      target = caps[i].pos;
      break;
    }
  }
  attack_move(idle, target);
  wave_size_ = std::min(14, wave_size_ + 1);
}

} // namespace sf
