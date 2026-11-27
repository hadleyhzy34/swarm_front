// Headless throughput benchmark: N extra units per side, both sides scripted, full battle.
// Usage: sf_bench [units_per_team=300] [seconds=120]
//        sf_bench --obs [units_per_team=300] [seconds=60]   also builds both sides' observations every tick
//        sf_bench --battle [units_per_side=200] [steps=400] [uniform|blocks]   self-play battle env: steps/s incl. obs
//        sf_bench --aimed [units_per_side=200] [ticks=400]    body-controlled units firing aimed 3D rays
//        sf_bench --body [units_per_side=200] [steps=300]     M3 body env: control steps/s incl. sight lists
//        sf_bench --sight [units_per_side=200]                every unit's eye-height sight list (uniform layout)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "sf/body_env.h"
#include "sf/env.h"
#include "sf/game.h"
#include "sf/obs.h"

using namespace sf;

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Self-play battle env throughput. Every action is Keep, so the load is real combat driven by the sim's own
// auto-engage (no scripted controller): uniform = the training layout, blocks = front rows 30 m apart.
void bench_battle(int per_side, int max_steps, bool blocks) {
    EnvConfig ec;
    const int mg = per_side / 5;
    ec.units = {{"rifleman", per_side - mg}, {"machine_gunner", mg}};
    ec.spawn = blocks ? SpawnLayout::Blocks : SpawnLayout::Uniform;
    ec.start_distance = 15.0f;
    Env env(ec);
    const ObsLayout l = env.layout();
    const size_t S = static_cast<size_t>(l.slots);
    ObsStorage o0(l), o1(l);
    std::vector<int32_t> keep(S, 0);
    std::vector<float> r0(S), r1(S);
    std::vector<uint8_t> d0(S), d1(S);
    const ActionArrays k{keep.data(), keep.data(), keep.data(), keep.data()};
    env.reset(1, {o0.buffers(), o1.buffers()});
    long agent_steps = 0;
    int steps = 0, kills = 0;
    auto t0 = std::chrono::steady_clock::now();
    StepInfo info;
    while (steps < max_steps && !env.episode_over()) {
        info = env.step({k, k}, {o0.buffers(), o1.buffers()}, {r0.data(), r1.data()}, {d0.data(), d1.data()});
        agent_steps += info.agents[0] + info.agents[1];
        kills += info.kills[0] + info.kills[1];
        ++steps;
    }
    const double sec = ms_since(t0) / 1000.0;
    if (!blocks) std::printf("uniform spawn: grid spacing %.1f m\n", env.spawn_spacing());
    std::printf("battle %d v %d (slots %d): %d steps in %.2fs -> %.1f env steps/s, %.0f agent-steps/s | "
                "%d kills credited, %d + %d agents left\n",
                per_side, per_side, l.slots, steps, sec, steps / sec, agent_steps / sec, kills, info.agents[0], info.agents[1]);
}

// Every unit body-controlled, the two lines facing each other 30 m apart, trigger held: the cost of aimed 3D rays
// (ground march, prop index, hitboxes) plus body integration, per tick.
void bench_aimed(int per_side, int ticks) {
    World w;
    w.new_game(3, false);
    const auto rif = static_cast<UnitType>(unit_registry().find("rifleman"));
    const Vec2 c{w.map().world_w() * 0.5f, w.map().world_h() * 0.5f};
    std::vector<UnitId> ids;
    for (int t = 0; t < kTeams; ++t)
        for (int i = 0; i < per_side; ++i) {
            const float row = static_cast<float>(i / 40), col = static_cast<float>(i % 40) - 19.5f;
            Vec2 p = c + Vec2{col * 3.0f, (t == 0 ? -15.0f - row * 3.0f : 15.0f + row * 3.0f)};
            p = w.map().nearest_passable(p, MoveClass::Foot, 16);
            ids.push_back(w.spawn(rif, t, p, t == 0 ? kPi * 0.5f : -kPi * 0.5f));
        }
    for (UnitId id : ids) {
        w.set_controlled(id, true);
        UnitControl uc;
        uc.trigger = true;
        w.set_control(id, uc);
    }
    w.refresh_visibility();
    long shots = 0, unit_hits = 0;
    auto t0 = std::chrono::steady_clock::now();
    double worst = 0.0;
    for (int i = 0; i < ticks; ++i) {
        auto s0 = std::chrono::steady_clock::now();
        w.tick();
        for (const ShotEvent& ev : w.drain_shots()) { ++shots; unit_hits += ev.hit == HitKind::Unit; }
        w.drain_deaths();
        worst = std::max(worst, ms_since(s0));
    }
    const double ms = ms_since(t0) / ticks;
    std::printf("aimed %d v %d: %.3f ms/tick avg, %.2f ms worst | %ld shots (%.0f per second of game), %.1f%% hit a unit | %zu alive\n",
                per_side, per_side, ms, worst, shots, shots / (ticks * kDt), 100.0 * unit_hits / std::max(1L, shots), w.alive_count());
}

}  // namespace

// Eye-height sight for every unit of a uniform-spawn battle: who sees whom.
void bench_sight(int per_side) {
    EnvConfig ec;
    ec.units = {{"rifleman", per_side}};
    Env env(ec);
    const ObsLayout l = env.layout();
    ObsStorage o0(l), o1(l);
    env.reset(1, {o0.buffers(), o1.buffers()});
    World& w = env.world();
    std::vector<uint32_t> seen;
    long pairs = 0;
    const int reps = 10;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        pairs = 0;
        for (size_t s = 0; s < w.slot_count(); ++s) {
            seen.clear();
            w.units_seen_by(s, seen);
            pairs += static_cast<long>(seen.size());
        }
    }
    const double ms = ms_since(t0) / reps;
    std::printf("sight %d v %d (grid %.1f m): %.2f ms for every unit's list, %.1f units seen per unit\n", per_side,
                per_side, env.spawn_spacing(), ms, static_cast<double>(pairs) / (2.0 * per_side));
}

// M3 body env: every agent walks forward, sweeps its aim and holds the trigger; outputs (proprio, entity table,
// sight lists) are rebuilt every control step.
void bench_body(int per_side, int steps) {
    BodyEnvConfig cfg;
    cfg.units = {{"rifleman", per_side}};
    BodyEnv env(cfg);
    const size_t S = static_cast<size_t>(env.slots());
    std::vector<float> cont(kTeams * S * kContCount, 0.0f);
    std::vector<int32_t> disc(kTeams * S * kDiscCount, 0);
    for (size_t i = 0; i < kTeams * S; ++i) {
        cont[i * kContCount + kContMoveFwd] = 0.5f;
        disc[i * kDiscCount + kDiscTrigger] = 1;
    }
    int n = 0, shots = 0, kills = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (; n < steps && !env.episode_over(); ++n) {
        for (size_t i = 0; i < kTeams * S; ++i) cont[i * kContCount + kContAimYaw] = std::sin(0.1f * static_cast<float>(n + i));
        const BodyStepInfo info = env.step(cont.data(), disc.data());
        shots += info.shots[0] + info.shots[1];
        kills += info.kills[0] + info.kills[1];
    }
    const double sec = ms_since(t0) / 1000.0;
    std::printf("body env %d v %d: %d control steps in %.2fs -> %.0f steps/s (%.1f x real time at 10 Hz) | %d shots, %d kills\n",
                per_side, per_side, n, sec, n / sec, n / sec / 10.0, shots, kills);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--body") == 0) {
        bench_body(argc > 2 ? std::atoi(argv[2]) : 200, argc > 3 ? std::atoi(argv[3]) : 300);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--sight") == 0) {
        bench_sight(argc > 2 ? std::atoi(argv[2]) : 200);
        return 0;
    }
    bool obs = false;
    if (argc > 1 && std::strcmp(argv[1], "--aimed") == 0) {
        bench_aimed(argc > 2 ? std::atoi(argv[2]) : 200, argc > 3 ? std::atoi(argv[3]) : 400);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--battle") == 0) {
        bench_battle(argc > 2 ? std::atoi(argv[2]) : 200, argc > 3 ? std::atoi(argv[3]) : 400,
                     argc > 4 && std::strcmp(argv[4], "blocks") == 0);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--obs") == 0) {
        obs = true;
        --argc;
        ++argv;
    }
    int per_team = argc > 1 ? std::atoi(argv[1]) : 300;
    int seconds = argc > 2 ? std::atoi(argv[2]) : (obs ? 60 : 120);

    World w;
    w.new_game(1337);
    Rng rng(99);
    const UnitType mix[] = {UnitType::Rifleman, UnitType::Rifleman, UnitType::Rifleman, UnitType::MachineGunner,
                            UnitType::AntiTank, UnitType::MediumTank, UnitType::HeavyTank};
    for (int t = 0; t < kTeams; ++t) {
        Vec2 base = w.map().hq_site(t);
        Vec2 fwd = (Vec2{w.map().world_w() * 0.5f, w.map().world_h() * 0.5f} - base).normalized();
        for (int i = 0; i < per_team; ++i) {
            UnitType ut = mix[i % 7];
            Vec2 p = base + fwd * rng.range(30.0f, 70.0f) + fwd.perp() * rng.range(-120.0f, 120.0f);
            w.spawn(ut, t, w.map().nearest_passable(p, unit_def(ut).move_class), angle_of(fwd));
        }
    }
    // Everyone attack-moves to the far HQ.
    for (int t = 0; t < kTeams; ++t) {
        Command c;
        c.type = CommandType::AttackMove;
        c.team = static_cast<uint8_t>(t);
        c.point = w.map().hq_site(1 - t);
        for (size_t s = 0; s < w.slot_count(); ++s)
            if (w.alive[s] && w.team_of[s] == t) c.units.push_back(w.id_of(s));
        w.submit(c);
    }

    ScriptedOpponent a(0), b(1);
    ObsConfig oc;
    oc.max_slots = 1024;
    ObservationBuilder ob[2] = {ObservationBuilder(oc), ObservationBuilder(oc)};
    ObsStorage ost[2] = {ObsStorage(ob[0].layout(w)), ObsStorage(ob[1].layout(w))};
    double obs_ms = 0.0, obs_worst = 0.0;
    long obs_agents = 0;
    const int ticks = seconds * kTickRate;
    size_t start_units = w.alive_count();
    double worst = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ticks; ++i) {
        auto s0 = std::chrono::steady_clock::now();
        a.update(w);
        b.update(w);
        w.tick();
        w.drain_shots();
        w.drain_deaths();
        if (obs) {
            for (int t = 0; t < kTeams; ++t) {
                auto o0 = std::chrono::steady_clock::now();
                ob[t].build(w, t, ost[t].buffers());
                const double m = ms_since(o0);
                obs_ms += m;
                if (m > obs_worst) obs_worst = m;
                for (uint8_t ag : ost[t].agent) obs_agents += ag;
            }
            continue;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
        if (ms > worst) worst = ms;
    }
    double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (obs) {
        const double builds = 2.0 * ticks;
        std::printf("observations: %.3f ms per side-build avg, %.2f ms worst, %.0f agents per build avg, %.2f us per agent\n",
                    obs_ms / builds, obs_worst, obs_agents / builds, 1000.0 * obs_ms / std::max(1L, obs_agents));
        std::printf("(total wall time includes the sim: %.2fs for %d ticks)\n", total, ticks);
        return 0;
    }
    double per_tick = total * 1000.0 / ticks;
    std::printf("units at start: %zu, alive at end: %zu\n", start_units, w.alive_count());
    std::printf("%d ticks in %.2fs  ->  %.3f ms/tick avg, %.2f ms worst  (%.0fx real-time)\n",
                ticks, total, per_tick, worst, (1000.0 / kTickRate) / per_tick);
    return 0;
}
