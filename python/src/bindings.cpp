// Python bindings for the self-play battle env (docs/01_milestones/02_AI_AGENTS.md §5.2).
//
// BattleEnv owns both sides' observation buffers as contiguous [2, ...] arrays (side 0 first). Python sees them as
// read-only NumPy views with no copy: reset() and step() overwrite them in place, so copy what you want to keep.
// step() takes the actions as int32, C-contiguous arrays of shape [2, S] (no implicit conversion) and releases the GIL
// while the sim runs. Tutorial: docs/02_tutorials/07_PYTHON_BINDINGS.md.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>

#include "sf/body_env.h"
#include "sf/env.h"
#include "sf/obs.h"
#include "sf/unit_loader.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace sf;

namespace {

// Per-task reward terms by name (BodyEnvConfig::task_reward, ADR 0015 §3).
float TaskReward::* reward_term(const std::string& name) {
    static const std::pair<const char*, float TaskReward::*> terms[] = {
        {"alive", &TaskReward::alive}, {"death", &TaskReward::death}, {"friendly", &TaskReward::friendly},
        {"kill", &TaskReward::kill}, {"hit", &TaskReward::hit}, {"progress", &TaskReward::progress},
        {"arrive", &TaskReward::arrive}, {"time", &TaskReward::time}, {"outside", &TaskReward::outside},
        {"target_kill", &TaskReward::target_kill}};
    for (const auto& [n, p] : terms)
        if (name == n) return p;
    throw std::invalid_argument("unknown reward term: " + name);
}

int verb_of(const std::string& name) {
    const int v = task_verb_from_name(name);
    if (v < 0) throw std::invalid_argument("unknown task verb: " + name);
    return v;
}

std::vector<std::string> reward_term_names() {
    return {"alive", "death", "friendly", "kill", "hit", "progress", "arrive", "time", "outside", "target_kill"};
}

template <typename T>
struct Field {
    std::vector<T> data;
    size_t per_side = 0;
    void init(size_t n) { per_side = n; data.assign(n * kTeams, T{}); }
    T* side(int t) { return data.data() + per_side * static_cast<size_t>(t); }
};

class BattleEnv {
public:
    BattleEnv(EnvConfig ec, ObsConfig oc, uint32_t seed) : env_(std::move(ec), oc) {
        l_ = env_.layout();
        const size_t S = static_cast<size_t>(l_.slots);
        dynamic_.init(static_cast<size_t>(l_.dyn_c) * l_.dyn_h * l_.dyn_w);
        self_.init(S * l_.self_f);
        entities_.init(S * l_.ent_f);
        pose_.init(S * 3);
        self_type_.init(S);
        ent_type_.init(S);
        enemy_idx_.init(S * l_.k_enemy);
        ally_idx_.init(S * l_.k_ally);
        agent_.init(S);
        needs_.init(S);
        reset_flag_.init(S);
        mask_.init(S * l_.action_types);
        reward_.init(S);
        done_.init(S);
        static_.assign(static_cast<size_t>(l_.static_c) * l_.static_h * l_.static_w, 0.0f);
        reset(seed);
    }

    void reset(uint32_t seed) {
        nb::gil_scoped_release nogil;
        env_.reset(seed, buffers(), static_.data());
    }

    nb::dict step(nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> type,
                  nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> move_cell,
                  nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> target,
                  nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> stance) {
        const size_t S = static_cast<size_t>(l_.slots);
        for (auto* a : {&type, &move_cell, &target, &stance})
            if (a->shape(0) != kTeams || a->shape(1) != S)
                throw std::invalid_argument("actions must have shape [2, slots]");
        SideActions act;
        for (int t = 0; t < kTeams; ++t)
            act[t] = {type.data() + S * t, move_cell.data() + S * t, target.data() + S * t, stance.data() + S * t};
        StepInfo info;
        {
            nb::gil_scoped_release nogil;
            info = env_.step(act, buffers(), {reward_.side(0), reward_.side(1)}, {done_.side(0), done_.side(1)});
        }
        nb::dict d;
        d["episode_over"] = info.episode_over;
        d["winner"] = info.winner;
        d["kills"] = info.kills;
        d["losses"] = info.losses;
        d["agents"] = info.agents;
        d["commands"] = std::array<int, kTeams>{info.apply[0].commands, info.apply[1].commands};
        d["invalid"] = std::array<int, kTeams>{info.apply[0].invalid, info.apply[1].invalid};
        d["tick"] = env_.world().tick_count();
        return d;
    }

    nb::dict obs(nb::handle self) {
        const size_t S = static_cast<size_t>(l_.slots), T = kTeams;
        nb::dict d;
        d["dynamic"] = view(dynamic_.data.data(), {T, (size_t)l_.dyn_c, (size_t)l_.dyn_h, (size_t)l_.dyn_w}, self);
        d["self"] = view(self_.data.data(), {T, S, (size_t)l_.self_f}, self);
        d["entities"] = view(entities_.data.data(), {T, S, (size_t)l_.ent_f}, self);
        d["pose"] = view(pose_.data.data(), {T, S, 3}, self);
        d["self_type"] = view(self_type_.data.data(), {T, S}, self);
        d["ent_type"] = view(ent_type_.data.data(), {T, S}, self);
        d["enemy_idx"] = view(enemy_idx_.data.data(), {T, S, (size_t)l_.k_enemy}, self);
        d["ally_idx"] = view(ally_idx_.data.data(), {T, S, (size_t)l_.k_ally}, self);
        d["agent"] = view(agent_.data.data(), {T, S}, self);
        d["needs_decision"] = view(needs_.data.data(), {T, S}, self);
        d["agent_reset"] = view(reset_flag_.data.data(), {T, S}, self);
        d["action_mask"] = view(mask_.data.data(), {T, S, (size_t)l_.action_types}, self);
        return d;
    }
    nb::object static_map(nb::handle self) {
        return view(static_.data(), {(size_t)l_.static_c, (size_t)l_.static_h, (size_t)l_.static_w}, self);
    }
    nb::object reward(nb::handle self) { return view(reward_.data.data(), {(size_t)kTeams, (size_t)l_.slots}, self); }
    nb::object done(nb::handle self) { return view(done_.data.data(), {(size_t)kTeams, (size_t)l_.slots}, self); }

    nb::dict layout() const {
        const GameMap& m = env_.world().map();
        nb::dict d;
        d["slots"] = l_.slots;
        d["k_enemy"] = l_.k_enemy;
        d["k_ally"] = l_.k_ally;
        d["static_c"] = l_.static_c;
        d["static_h"] = l_.static_h;
        d["static_w"] = l_.static_w;
        d["dyn_c"] = l_.dyn_c;
        d["dyn_h"] = l_.dyn_h;
        d["dyn_w"] = l_.dyn_w;
        d["self_f"] = l_.self_f;
        d["ent_f"] = l_.ent_f;
        d["action_types"] = l_.action_types;
        d["move_cells"] = l_.move_cells;
        d["stance_choices"] = l_.stance_choices;
        d["cell_size"] = m.cell_size();
        d["world_w"] = m.world_w();
        d["world_h"] = m.world_h();
        d["unit_types"] = unit_type_count();
        return d;
    }

    const Env& env() const { return env_; }

private:
    // Read-only NumPy view of C++ memory; `owner` (the Python BattleEnv) stays alive while the view exists.
    // Read-only because the next step() decodes actions against these buffers (enemy_idx, pose, masks).
    template <typename T>
    static nb::object view(T* p, std::initializer_list<size_t> shape, nb::handle owner) {
        return nb::cast(nb::ndarray<nb::numpy, const T>(p, shape, owner));
    }

    SideBuffers buffers() {
        SideBuffers b;
        for (int t = 0; t < kTeams; ++t) {
            ObsBuffers& o = b[t];
            o.dynamic = dynamic_.side(t);
            o.self = self_.side(t);
            o.entities = entities_.side(t);
            o.pose = pose_.side(t);
            o.self_type = self_type_.side(t);
            o.ent_type = ent_type_.side(t);
            o.enemy_idx = enemy_idx_.side(t);
            o.ally_idx = ally_idx_.side(t);
            o.agent = agent_.side(t);
            o.needs_decision = needs_.side(t);
            o.agent_reset = reset_flag_.side(t);
            o.action_mask = mask_.side(t);
        }
        return b;
    }

    Env env_;
    ObsLayout l_;
    Field<float> dynamic_, self_, entities_, pose_, reward_;
    Field<int32_t> self_type_, ent_type_, enemy_idx_, ally_idx_;
    Field<uint8_t> agent_, needs_, reset_flag_, mask_, done_;
    std::vector<float> static_;
};


// Units and start layout fields (sf/spawn.h), shared by EnvConfig and BodyEnvConfig.
template <typename C>
void def_spawn(nb::class_<C>& c) {
    c.def_prop_rw("units", [](const C& x) { return x.units; }, [](C& x, const std::vector<std::pair<std::string, int>>& v) { x.units = v; },
                  "list of (unit type key, count) per side")
        .def_prop_rw(
            "spawn", [](const C& x) { return std::string(x.spawn == SpawnLayout::Blocks ? "blocks" : "uniform"); },
            [](C& x, const std::string& v) {
                if (v == "uniform") x.spawn = SpawnLayout::Uniform;
                else if (v == "blocks") x.spawn = SpawnLayout::Blocks;
                else throw nb::value_error("spawn must be \"uniform\" or \"blocks\"");
            },
            "\"uniform\" (all units spread evenly over the map, sides interleaved) or \"blocks\" (one block per side)");
#define SF_SPAWN_FIELD(name) c.def_prop_rw(#name, [](const C& x) { return x.name; }, [](C& x, decltype(SpawnSpec::name) v) { x.name = v; })
    SF_SPAWN_FIELD(spawn_extent);
    SF_SPAWN_FIELD(spawn_margin);
    SF_SPAWN_FIELD(spawn_jitter);
    SF_SPAWN_FIELD(one_side);
    SF_SPAWN_FIELD(start_distance);
    SF_SPAWN_FIELD(spacing);
    SF_SPAWN_FIELD(block_columns);
#undef SF_SPAWN_FIELD
}

// M3 body env. Buffers are owned by the C++ BodyEnv; Python gets read-only views (overwritten by reset/step).
class PyBodyEnv {
public:
    PyBodyEnv(BodyEnvConfig cfg, uint32_t seed) : env_(std::move(cfg)) { reset(seed); }
    void reset(uint32_t seed) {
        nb::gil_scoped_release nogil;
        env_.reset(seed);
    }
    nb::dict step(nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> cont,
                  nb::ndarray<const int32_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> disc) {
        const size_t S = static_cast<size_t>(env_.slots());
        if (cont.shape(0) != kTeams || cont.shape(1) != S || cont.shape(2) != kContCount)
            throw std::invalid_argument("cont must be float32 [2, slots, " + std::to_string(kContCount) + "]");
        if (disc.shape(0) != kTeams || disc.shape(1) != S || disc.shape(2) != kDiscCount)
            throw std::invalid_argument("disc must be int32 [2, slots, " + std::to_string(kDiscCount) + "]");
        BodyStepInfo info;
        {
            nb::gil_scoped_release nogil;
            info = env_.step(cont.data(), disc.data());
        }
        nb::dict d;
        d["episode_over"] = info.episode_over;
        d["tick"] = info.tick;
        d["agents"] = info.agents;
        d["kills"] = info.kills;
        d["friendly_kills"] = info.friendly_kills;
        d["deaths"] = info.deaths;
        d["shots"] = info.shots;
        d["hits"] = info.hits;
        return d;
    }
    nb::dict obs(nb::handle self) {
        const size_t S = static_cast<size_t>(env_.slots()), T = kTeams, K = static_cast<size_t>(env_.config().sight_k);
        nb::dict d;
        d["agent"] = view(env_.agent(), {T, S}, self);
        d["proprio"] = view(env_.proprio(), {T, S, (size_t)kProprioCount}, self);
        d["entities"] = view(env_.entities(), {S, (size_t)kEntityCount}, self);
        d["entity_type"] = view(env_.entity_type(), {S}, self);
        d["known"] = view(env_.known(), {T, S}, self);
        d["sight"] = view(env_.sight(), {T, S, K}, self);
        d["sight_count"] = view(env_.sight_count(), {T, S}, self);
        d["task"] = view(env_.task(), {T, S, (size_t)kTkCount}, self);
        d["task_geodesic"] = view(env_.task_geodesic(), {T, S}, self);  // privileged: reward / critic only
        d["embodiment"] = view(env_.embodiment(), {T, S, (size_t)kEmCount}, self);
        return d;
    }
    nb::dict outcome(nb::handle self) {
        const size_t S = static_cast<size_t>(env_.slots()), T = kTeams;
        nb::dict d;
        d["kills"] = view(env_.kills(), {T, S}, self);
        d["friendly_kills"] = view(env_.friendly_kills(), {T, S}, self);
        d["shots"] = view(env_.shots(), {T, S}, self);
        d["hits"] = view(env_.hits(), {T, S}, self);
        d["target_hits"] = view(env_.target_hits(), {T, S}, self);
        d["steps_alive"] = view(env_.steps_alive(), {T, S}, self);
        d["died"] = view(env_.died(), {T, S}, self);
        d["tasks_done"] = view(env_.tasks_done(), {T, S}, self);
        d["bumps"] = view(env_.bumps(), {T, S}, self);
        d["first_verb"] = view(env_.first_verb(), {T, S}, self);
        d["first_d0"] = view(env_.first_d0(), {T, S}, self);
        d["first_arrive_s"] = view(env_.first_arrive_s(), {T, S}, self);
        d["area_kills"] = view(env_.area_kills(), {T, S}, self);
        d["area_enemies"] = view(env_.area_enemies(), {T, S}, self);
        return d;
    }
    nb::object static_layers(nb::handle self) {
        return view(env_.static_layers(), {(size_t)kSlCount, (size_t)env_.static_h(), (size_t)env_.static_w()}, self);
    }
    nb::object reward(nb::handle self) { return view(env_.reward(), {(size_t)kTeams, (size_t)env_.slots()}, self); }
    nb::object done(nb::handle self) { return view(env_.done(), {(size_t)kTeams, (size_t)env_.slots()}, self); }
    nb::dict layout() const {
        const GameMap& m = env_.world().map();
        nb::dict d;
        d["slots"] = env_.slots();
        d["sight_k"] = env_.config().sight_k;
        d["n_cont"] = static_cast<int>(kContCount);
        d["n_disc"] = static_cast<int>(kDiscCount);
        d["disc_choices"] = std::vector<int>{2, 3, 3};
        d["proprio_f"] = static_cast<int>(kProprioCount);
        d["entity_f"] = static_cast<int>(kEntityCount);
        d["static_c"] = static_cast<int>(kSlCount);
        d["static_h"] = env_.static_h();
        d["static_w"] = env_.static_w();
        d["cell_size"] = m.cell_size();
        d["world_w"] = m.world_w();
        d["world_h"] = m.world_h();
        d["unit_types"] = unit_type_count();
        d["max_aim_yaw"] = kMaxAimYaw;
        d["max_aim_pitch"] = kMaxAimPitch;
        d["task_f"] = static_cast<int>(kTkCount);
        d["embodiment_f"] = static_cast<int>(kEmCount);
        d["task_verbs"] = static_cast<int>(kTaskCount);
        return d;
    }
    BodyEnv& env() { return env_; }
    const BodyEnv& env() const { return env_; }

private:
    template <typename T>
    static nb::object view(const T* p, std::initializer_list<size_t> shape, nb::handle owner) {
        return nb::cast(nb::ndarray<nb::numpy, const T>(p, shape, owner));
    }
    BodyEnv env_;
};

}  // namespace

NB_MODULE(_swarmfront, m) {
    m.doc() = "Swarmfront simulation bindings: self-play battle env with per-unit observations";

    nb::class_<ObsConfig>(m, "ObsConfig")
        .def(nb::init<>())
        .def_rw("max_slots", &ObsConfig::max_slots)
        .def_rw("k_enemy", &ObsConfig::k_enemy)
        .def_rw("k_ally", &ObsConfig::k_ally)
        .def_rw("enemy_radius", &ObsConfig::enemy_radius)
        .def_rw("ally_radius", &ObsConfig::ally_radius)
        .def_rw("dyn_downsample", &ObsConfig::dyn_downsample)
        .def_rw("decision_interval", &ObsConfig::decision_interval)
        .def_rw("belief_decay", &ObsConfig::belief_decay)
        .def_rw("crop_cells", &ObsConfig::crop_cells)
        .def_rw("local_cell_m", &ObsConfig::local_cell_m)
        .def_rw("local_forward_m", &ObsConfig::local_forward_m)
        .def_rw("context_cell_m", &ObsConfig::context_cell_m);

    nb::class_<EnvConfig> env_config(m, "EnvConfig");
    env_config.def(nb::init<>());
    def_spawn(env_config);
    env_config
        .def_rw("max_ticks", &EnvConfig::max_ticks)
        .def_rw("step_ticks", &EnvConfig::step_ticks)
        .def_rw("w_kill", &EnvConfig::w_kill)
        .def_rw("w_friendly_kill", &EnvConfig::w_friendly_kill)
        .def_rw("w_death", &EnvConfig::w_death)
        .def_rw("w_alive", &EnvConfig::w_alive)
        .def_rw("w_team_kill", &EnvConfig::w_team_kill);

    nb::class_<BattleEnv>(m, "BattleEnv")
        .def(nb::init<EnvConfig, ObsConfig, uint32_t>(), "env_config"_a = EnvConfig{}, "obs_config"_a = ObsConfig{},
             "seed"_a = 0)
        .def("reset", &BattleEnv::reset, "seed"_a)
        // noconvert: only int32, C-contiguous [2, S] arrays. Without it nanobind would silently cast (e.g. float
        // actions truncated to int) and copy.
        .def("step", &BattleEnv::step, "type"_a.noconvert(), "move_cell"_a.noconvert(), "target"_a.noconvert(),
             "stance"_a.noconvert())
        .def_prop_ro("obs", [](nb::handle self) { return nb::cast<BattleEnv&>(self).obs(self); })
        .def_prop_ro("static_map", [](nb::handle self) { return nb::cast<BattleEnv&>(self).static_map(self); })
        .def_prop_ro("reward", [](nb::handle self) { return nb::cast<BattleEnv&>(self).reward(self); })
        .def_prop_ro("done", [](nb::handle self) { return nb::cast<BattleEnv&>(self).done(self); })
        .def_prop_ro("layout", &BattleEnv::layout)
        .def_prop_ro("episode_over", [](const BattleEnv& e) { return e.env().episode_over(); })
        .def_prop_ro("spawn_spacing", [](const BattleEnv& e) { return e.env().spawn_spacing(); },
                     "grid spacing (m) of the last uniform reset")
        .def("state_hash", [](const BattleEnv& e) { return e.env().world().state_hash(); })
        .def("replay_json", [](const BattleEnv& e) { return e.env().replay().to_json(); });

    // ---- M3 body env (docs/01_milestones/03_EMBODIED_AGENTS.md E2; ADR 0013)
    nb::class_<BodyEnvConfig> body_config(m, "BodyEnvConfig");
    body_config.def(nb::init<>());
    def_spawn(body_config);
    body_config.def_rw("max_ticks", &BodyEnvConfig::max_ticks)
        .def_rw("control_ticks", &BodyEnvConfig::control_ticks)
        .def_rw("sight_k", &BodyEnvConfig::sight_k)
        .def_rw("random_map", &BodyEnvConfig::random_map)
        .def_rw("aim_rate", &BodyEnvConfig::aim_rate)
        .def_rw("deadzone", &BodyEnvConfig::deadzone)
        .def_rw("body_arm", &BodyEnvConfig::body_arm)
        .def_rw("dummies", &BodyEnvConfig::dummies)
        .def_rw("aim_command", &BodyEnvConfig::aim_command)
        .def_rw("aim_settle_hold", &BodyEnvConfig::aim_settle_hold)
        .def_rw("aim_commit_max", &BodyEnvConfig::aim_commit_max)
        .def_rw("crosshair", &BodyEnvConfig::crosshair)
        .def_rw("ads_raise", &BodyEnvConfig::ads_raise)
        .def_rw("ads_spread", &BodyEnvConfig::ads_spread)
        .def_rw("simple_sights", &BodyEnvConfig::simple_sights)
        .def_rw("ads_turn_scale", &BodyEnvConfig::ads_turn_scale)
        .def_rw("crouch_walk", &BodyEnvConfig::crouch_walk)
        .def_rw("run_steer", &BodyEnvConfig::run_steer)
        .def_rw("strafe_speed", &BodyEnvConfig::strafe_speed)
        .def_rw("solid_bodies", &BodyEnvConfig::solid_bodies)
        .def_rw("look_pitch_rate", &BodyEnvConfig::look_pitch_rate)
        .def_rw("fine_curve", &BodyEnvConfig::fine_curve)
        .def_rw("tasks", &BodyEnvConfig::tasks)
        // Per-task reward weights (magnitudes; signs are fixed by the term), e.g. set_reward("move_to", "time", 0.002)
        .def("set_reward", [](BodyEnvConfig& c, const std::string& verb, const std::string& term, float v) {
                 c.task_reward[static_cast<size_t>(verb_of(verb))].*reward_term(term) = v;
             }, "verb"_a, "term"_a, "value"_a)
        .def("reward", [](const BodyEnvConfig& c, const std::string& verb, const std::string& term) {
                 return c.task_reward[static_cast<size_t>(verb_of(verb))].*reward_term(term);
             }, "verb"_a, "term"_a)
        .def("rewards", [](const BodyEnvConfig& c) {
                 nb::dict d;
                 for (int v = 0; v < kTaskCount; ++v) {
                     nb::dict row;
                     for (const std::string& t : reward_term_names()) row[t.c_str()] = c.task_reward[static_cast<size_t>(v)].*reward_term(t);
                     d[task_verb_name(v)] = row;
                 }
                 return d;
             });
    nb::class_<TaskGenConfig>(m, "TaskGenConfig")
        .def(nb::init<>())
        .def_rw("p_move_to", &TaskGenConfig::p_move_to)
        .def_rw("p_kill_at", &TaskGenConfig::p_kill_at)
        .def_rw("p_engage_from", &TaskGenConfig::p_engage_from)
        .def_rw("p_attack_area", &TaskGenConfig::p_attack_area)
        .def_rw("attack_min", &TaskGenConfig::attack_min)
        .def_rw("attack_max", &TaskGenConfig::attack_max)
        .def_rw("attack_radius_min", &TaskGenConfig::attack_radius_min)
        .def_rw("attack_radius_max", &TaskGenConfig::attack_radius_max)
        .def_rw("attack_budget_s", &TaskGenConfig::attack_budget_s)
        .def_rw("attack_end_cleared", &TaskGenConfig::attack_end_cleared)
        .def_rw("goal_min", &TaskGenConfig::goal_min)
        .def_rw("goal_max", &TaskGenConfig::goal_max)
        .def_rw("goal_log", &TaskGenConfig::goal_log)
        .def_rw("kill_min", &TaskGenConfig::kill_min)
        .def_rw("kill_max", &TaskGenConfig::kill_max)
        .def_rw("engage_min", &TaskGenConfig::engage_min)
        .def_rw("engage_max", &TaskGenConfig::engage_max)
        .def_rw("engage_radius", &TaskGenConfig::engage_radius)
        .def_rw("engage_enemy_min", &TaskGenConfig::engage_enemy_min)
        .def_rw("engage_enemy_max", &TaskGenConfig::engage_enemy_max)
        .def_rw("move_tolerance", &TaskGenConfig::move_tolerance)
        .def_rw("survive_radius", &TaskGenConfig::survive_radius);

    nb::class_<PyBodyEnv>(m, "BodyEnv")
        .def(nb::init<BodyEnvConfig, uint32_t>(), "config"_a = BodyEnvConfig{}, "seed"_a = 0)
        .def("reset", &PyBodyEnv::reset, "seed"_a)
        // cont: float32 [2, S, 5] in [-1, 1] (move_fwd, move_left, turn, aim_yaw, aim_pitch);
        // disc: int32 [2, S, 3] (trigger 0/1, speed walk/run/crawl, stance stand/crouch/prone). No implicit casts.
        .def("step", &PyBodyEnv::step, "cont"_a.noconvert(), "disc"_a.noconvert())
        .def_prop_ro("obs", [](nb::handle self) { return nb::cast<PyBodyEnv&>(self).obs(self); })
        .def_prop_ro("outcome", [](nb::handle self) { return nb::cast<PyBodyEnv&>(self).outcome(self); })
        .def_prop_ro("static_layers", [](nb::handle self) { return nb::cast<PyBodyEnv&>(self).static_layers(self); })
        .def_prop_ro("reward", [](nb::handle self) { return nb::cast<PyBodyEnv&>(self).reward(self); })
        .def_prop_ro("done", [](nb::handle self) { return nb::cast<PyBodyEnv&>(self).done(self); })
        .def_prop_ro("layout", &PyBodyEnv::layout)
        .def_prop_ro("episode_over", [](const PyBodyEnv& e) { return e.env().episode_over(); })
        .def_prop_ro("spawn_spacing", [](const PyBodyEnv& e) { return e.env().spawn_spacing(); })
        .def("state_hash", [](const PyBodyEnv& e) { return e.env().world().state_hash(); })
        // Give one agent a task: verb "survive" (anchor = area centre, radius = area radius) or "move_to"
        // (anchor = goal, radius = arrival tolerance). False if not an agent, or the goal can't be reached on foot.
        .def("set_kill_task", [](PyBodyEnv& e, int team, int slot, int target_slot) {
                 return e.env().set_kill_task(team, slot, target_slot);
             }, "team"_a, "slot"_a, "target_slot"_a)
        .def("set_task", [](PyBodyEnv& e, int team, int slot, const std::string& verb, float x, float y, float radius) {
                 return e.env().set_task(team, slot, verb_of(verb), Vec2{x, y}, radius);
             }, "team"_a, "slot"_a, "verb"_a, "x"_a, "y"_a, "radius"_a);
    m.def("proprio_feature_names", &BodyEnv::proprio_names);
    m.def("body_task_feature_names", &BodyEnv::task_names);
    m.def("body_embodiment_feature_names", &BodyEnv::embodiment_names);
    m.def("task_verbs", [] {
        std::vector<std::string> v;
        for (int i = 0; i < kTaskCount; ++i) v.push_back(task_verb_name(i));
        return v;
    });
    m.def("reward_terms", &reward_term_names);
    m.def("body_entity_feature_names", &BodyEnv::entity_names);
    m.def("body_static_layer_names", &BodyEnv::static_names);

    m.def("self_feature_names", &ObservationBuilder::self_feature_names);
    m.def("entity_feature_names", &ObservationBuilder::entity_feature_names);
    m.def("static_channel_names", &ObservationBuilder::static_channel_names);
    m.def("dynamic_channel_names", &ObservationBuilder::dynamic_channel_names);
    m.def("move_cell_to_world",
          [](const ObsConfig& c, float x, float y, float heading, int cell) {
              const Vec2 p = ObservationBuilder::move_cell_to_world(c, {x, y}, heading, cell);
              return std::pair<float, float>{p.x, p.y};
          },
          "obs_config"_a, "x"_a, "y"_a, "heading"_a, "cell"_a);
    // Unit types: the registry is global to the process; set it BEFORE creating environments.
    m.def("load_unit_types",
          [](const std::string& dir) {
              std::vector<std::string> errors;
              const int n = load_unit_types_dir(dir, &errors);
              return std::pair<int, std::vector<std::string>>{n, errors};
          },
          "dir"_a, "Replace the unit registry with every <key>.json in dir (sorted by key, like the Godot client).");
    m.def("use_builtin_unit_types", [] { unit_registry().reset_to_builtin(); });
    m.def("unit_type_keys", [] {
        std::vector<std::string> keys;
        for (int i = 0; i < unit_type_count(); ++i) keys.push_back(unit_def(static_cast<UnitType>(i)).key);
        return keys;
    });
    m.attr("ACTION_KEEP") = static_cast<int>(ActionType::Keep);
    m.attr("STANCE_KEEP") = sf::kStanceKeep;  // BodyEnv stance action: keep / finish the change under way
    m.attr("ACTION_TYPES") = std::vector<std::string>{"keep", "move", "attack_move", "attack_unit", "hold", "stop", "set_stance"};
}
