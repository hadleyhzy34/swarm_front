"""M3 BodyEnv bindings: shapes, ego-centric rewards, hold fire, determinism (docs/01_milestones/03_EMBODIED_AGENTS.md E2)."""
import pathlib

import numpy as np
import pytest

import swarmfront as sf


def make(per_side=40, extent=0.5, seed=3):
    cfg = sf.BodyEnvConfig()
    cfg.units = [("rifleman", per_side)]
    cfg.spawn_extent = extent
    return sf.BodyEnv(cfg, seed=seed)


def test_shapes_and_names():
    env = make()
    L = env.layout
    S = L["slots"]
    o = env.obs
    assert o["agent"].shape == (2, S) and o["agent"].sum(1).tolist() == [40, 40]
    assert o["proprio"].shape == (2, S, L["proprio_f"]) and len(sf.proprio_feature_names()) == L["proprio_f"]
    assert o["entities"].shape == (S, L["entity_f"]) and len(sf.body_entity_feature_names()) == L["entity_f"]
    assert o["sight"].shape == (2, S, L["sight_k"])
    assert env.static_layers.shape == (L["static_c"], L["static_h"], L["static_w"])
    assert len(sf.body_static_layer_names()) == L["static_c"]
    assert not o["proprio"].flags.writeable


def test_actions_are_checked():
    env = make()
    S = env.layout["slots"]
    with pytest.raises(TypeError):
        env.step(np.zeros((2, S, 5), np.float64), np.zeros((2, S, 3), np.int32))  # no silent cast
    with pytest.raises(ValueError):
        env.step(np.zeros((2, S, 4), np.float32), np.zeros((2, S, 3), np.int32))


def test_no_trigger_no_shots_and_each_agent_gets_its_own_reward():
    env = make()
    S = env.layout["slots"]
    cont = np.zeros((2, S, 5), np.float32)
    cont[..., 0] = 1.0  # everyone walks forward
    disc = np.zeros((2, S, 3), np.int32)
    for _ in range(30):
        info = env.step(cont, disc)
        assert sum(info["shots"]) == 0
        r = np.array(env.reward)
        alive = np.array(env.obs["agent"]).astype(bool)
        # every agent SURVIVEs where it stands (10 m area; walking 3 s stays inside): only the survival bonus
        assert np.allclose(r[alive], sf.BodyEnvConfig().reward("survive", "alive")) and np.all(r[~alive] == 0)
    assert np.abs(np.array(env.obs["proprio"])[..., sf.proprio_feature_names().index("vel_fwd")]).max() > 0.5


def test_deterministic():
    def run():
        env = make(seed=9)
        S = env.layout["slots"]
        rng = np.random.default_rng(0)
        for _ in range(60):
            cont = rng.uniform(-1, 1, (2, S, 5)).astype(np.float32)
            disc = np.stack([rng.integers(0, 2, (2, S)), rng.integers(0, 3, (2, S)), np.zeros((2, S), int)], -1).astype(np.int32)
            env.step(cont, disc)
        return env.state_hash(), np.array(env.outcome["shots"]).sum()
    a, b = run(), run()
    assert a == b and a[1] > 0


def test_game_unit_types_with_stances():
    root = pathlib.Path(__file__).resolve().parents[2]
    sf.load_unit_types(str(root / "game" / "data" / "units"))
    try:
        cfg = sf.BodyEnvConfig()
        cfg.units = [("german_rifleman_v1", 20)]
        env = sf.BodyEnv(cfg, seed=1)
        S = env.layout["slots"]
        disc = np.zeros((2, S, 3), np.int32)
        disc[..., 2] = 2  # everyone goes prone
        for _ in range(30):
            env.step(np.zeros((2, S, 5), np.float32), disc)
        names = sf.proprio_feature_names()
        p = np.array(env.obs["proprio"])[np.array(env.obs["agent"]).astype(bool)]
        assert np.all(p[:, names.index("stance_prone")] == 1.0)
        assert np.all(p[:, names.index("eye_height")] < 0.5)
    finally:
        sf.use_builtin_unit_types()


def test_tasks_rewards_and_embodiment_are_exported():
    cfg = sf.BodyEnvConfig()
    cfg.units = [("rifleman", 30)]
    cfg.one_side = True
    cfg.tasks.p_move_to = 1.0
    cfg.set_reward("move_to", "time", 0.005)
    assert cfg.reward("move_to", "time") == pytest.approx(0.005) and cfg.rewards()["survive"]["kill"] == 0.0
    env = sf.BodyEnv(cfg, seed=2)
    o = env.obs
    alive = np.array(o["agent"]).astype(bool)
    assert alive[0].sum() == 30 and alive[1].sum() == 0          # one side only
    task = np.array(o["task"])[alive]
    verbs = sf.task_verbs()
    assert (task[:, 0] == verbs.index("move_to")).mean() > 0.9
    geo = np.array(o["task_geodesic"])[alive]
    assert (geo[task[:, 0] == 1] > 10).all()
    emb = np.array(o["embodiment"])[alive]
    names = sf.body_embodiment_feature_names()
    assert np.allclose(emb[:, names.index("speed")], emb[0, names.index("speed")]) and emb[0, names.index("sight")] > 20
    S = env.layout["slots"]
    env.step(np.zeros((2, S, 5), np.float32), np.zeros((2, S, 3), np.int32))
    r = np.array(env.reward)[alive]
    assert np.allclose(r[task[:, 0] == 1], -0.005)               # standing still in MOVE_TO: only the time cost
    with pytest.raises(ValueError):
        cfg.set_reward("move_to", "nope", 1.0)
