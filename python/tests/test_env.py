"""BattleEnv bindings: shapes, in-place views, determinism and replay from Python."""
import json

import numpy as np

import swarmfront as sf


def small_config():
    ec = sf.EnvConfig()
    ec.units = [("rifleman", 40), ("machine_gunner", 10)]
    ec.spawn = "blocks"
    ec.start_distance = 25.0
    return ec


def rollout(seed=5, steps=120):
    env = sf.BattleEnv(small_config(), sf.ObsConfig(), seed=seed)
    S = env.layout["slots"]
    rng = np.random.default_rng(0)
    total = 0.0
    for _ in range(steps):
        mask = env.obs["action_mask"]                                    # [2, S, 7]
        logits = rng.random(mask.shape) + mask * 10.0                    # choose among valid types
        a_type = logits.argmax(-1).astype(np.int32)
        cell = rng.integers(0, env.layout["move_cells"], (2, S), dtype=np.int32)
        target = rng.integers(0, env.layout["k_enemy"], (2, S), dtype=np.int32)
        stance = np.zeros((2, S), np.int32)
        info = env.step(a_type, cell, target, stance)
        total += float(env.reward.sum())
        if info["episode_over"]:
            break
    return env, total


def test_layout_and_views():
    env = sf.BattleEnv(small_config(), sf.ObsConfig(), seed=1)
    L, o = env.layout, env.obs
    assert o["self"].shape == (2, L["slots"], L["self_f"])
    assert o["agent"].sum(1).tolist() == [50, 50]
    before = o["self"].copy()
    z = np.zeros((2, L["slots"]), np.int32)
    env.step(z, z, z, z)
    assert not np.array_equal(before, o["self"])                         # same view, updated in place


def test_deterministic_and_replay_json():
    env1, r1 = rollout()
    env2, r2 = rollout()
    assert env1.state_hash() == env2.state_hash()
    assert r1 == r2
    rep = json.loads(env1.replay_json())
    assert len(rep["spawns"]) == 100 and len(rep["commands"]) > 10


def test_unit_types_from_game_data():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    n, errors = sf.load_unit_types(str(root / "game" / "data" / "units"))
    try:
        keys = sf.unit_type_keys()
        assert n == 10 and not errors and keys == sorted(keys)
        ec = sf.EnvConfig()
        ec.units = [("german_rifleman_v1", 20)]
        env = sf.BattleEnv(ec, sf.ObsConfig(), seed=0)
        assert env.obs["agent"].sum(1).tolist() == [20, 20]
        assert env.layout["unit_types"] == 10
    finally:
        sf.use_builtin_unit_types()


def test_spawn_layouts():
    ec = sf.EnvConfig()
    assert ec.spawn == "uniform"
    ec.units = [("rifleman", 50)]
    env = sf.BattleEnv(ec, sf.ObsConfig(), seed=1)
    assert env.obs["agent"].sum(1).tolist() == [50, 50]
    assert 25.0 < env.spawn_spacing < 40.0          # 100 units over ~300 x 300 m
    ec.spawn = "blocks"
    assert sf.BattleEnv(ec, sf.ObsConfig(), seed=1).spawn_spacing == 0.0
    try:
        ec.spawn = "ring"
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
