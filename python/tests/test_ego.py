"""Ego-centric observation, policy and recurrent PPO (docs/01_milestones/03_EMBODIED_AGENTS.md E3)."""
import math
import pathlib

import numpy as np
import pytest
import torch

import swarmfront as sf
from swarmfront_rl.ego.obs import (CRITIC_GEO, MAP_C, SELF_F, UNIT_C, CropGeometry, build, critic_maps, crop_maps,
                                   static_tensor, to_torch, unit_maps)
from swarmfront_rl.ego.fusion import FusionPolicy
from swarmfront_rl.ego.policy import EgoPolicy, to_env_disc
from swarmfront_rl.ego.ppo import Rollout, evaluate_rows

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def env():
    sf.load_unit_types(str(ROOT / "game" / "data" / "units"))
    cfg = sf.BodyEnvConfig()
    cfg.units = [("german_rifleman_v1", 40)]
    cfg.spawn_extent = 0.5
    e = sf.BodyEnv(cfg, seed=4)
    yield e
    sf.use_builtin_unit_types()


def test_seen_units_are_in_the_agent_frame(env):
    ob = build(to_torch(env.obs, "cpu"))
    m = ob["ent_mask"] & ob["agent"][:, None]
    fx, fy, dist = ob["ent"][..., 0] * 40, ob["ent"][..., 1] * 40, ob["ent"][..., 2] * 40
    assert m.sum() > 50
    assert torch.allclose(torch.sqrt(fx ** 2 + fy ** 2)[m], dist[m], atol=1e-2)
    far = m & (dist > 5.5)
    # outside 5 m only the 120 deg cone ahead is seen: x forward >= cos(60 deg) * distance
    assert (fx[far] >= 0.5 * dist[far] - 0.05).all()


def test_crop_rotates_with_the_heading_and_covers_only_the_field_of_view():
    C, H, W = MAP_C - 1, 160, 160
    g = CropGeometry()
    crops = []
    for heading, (tx, ty) in ((0.0, (121.0, 101.0)), (math.pi / 2, (101.0, 121.0)), (math.pi, (81.0, 101.0))):
        st = torch.zeros(C, H, W)
        st[8, int(ty // 2), int(tx // 2)] = 1.0          # one building cell 20 m straight ahead of (101, 101)
        crops.append(crop_maps(st, torch.tensor([[101.0, 101.0, heading, 0.0]]), (320.0, 320.0), g)[0, 8])
    assert torch.allclose(crops[0], crops[1], atol=1e-4) and torch.allclose(crops[0], crops[2], atol=1e-4)
    r, c = np.unravel_index(int(crops[0].argmax()), crops[0].shape)
    assert abs(c - (g.cols - 1) / 2) <= 1.0 and abs((g.far_m - (r + 0.5) * g.cell_m) - 20.0) <= 2.0
    # a building behind the agent (20 m) is outside its view; one 3 m behind is within the all-round radius
    for back, seen in ((20.0, False), (3.0, True)):
        st = torch.zeros(C, H, W)
        st[8] = 0.0
        st[8, 50, int((101.0 - back) // 2)] = 1.0
        crop = crop_maps(st, torch.tensor([[101.0, 101.0, 0.0, 0.0]]), (320.0, 320.0), g)[0, 8]
        assert (crop.max() > 0.2) == seen
    crop = crop_maps(torch.ones(C, H, W), torch.tensor([[160.0, 160.0, 0.3, 0.0]]), (320.0, 320.0), g)[0]
    valid = crop[-1]
    u = g.far_m - (torch.arange(g.rows, dtype=torch.float32) + 0.5)[:, None] * g.cell_m
    v = ((g.cols - 1) / 2 - torch.arange(g.cols, dtype=torch.float32))[None, :] * g.cell_m
    r2 = u ** 2 + v ** 2
    expect = ((r2 <= g.sight_m ** 2) & (torch.atan2(v, u).abs() <= math.radians(60))) | (r2 <= 25.0)
    assert torch.equal(valid > 0, expect)
    assert crop[8][~expect].abs().max() == 0


def test_keep_stance_maps_to_the_env_keep():
    disc = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 2, 1], [0, 0, 3]])
    out = to_env_disc(disc)
    assert out[:, 2].tolist() == [3, 3, 0, 2] and out[:, 0].tolist() == [1, 0, 0, 0]


@pytest.fixture(scope="module")
def task_env():
    """Half the agents MOVE_TO, half SURVIVE."""
    sf.load_unit_types(str(ROOT / "game" / "data" / "units"))
    cfg = sf.BodyEnvConfig()
    cfg.units = [("german_rifleman_v1", 40)]
    cfg.spawn_extent = 0.5
    cfg.tasks.p_move_to = 0.5
    e = sf.BodyEnv(cfg, seed=4)
    yield e
    sf.use_builtin_unit_types()


@pytest.mark.parametrize("arch,critic", [("ego", "own"), ("ego", "priv"), ("fusion", "own"), ("fusion", "priv")])
def test_replaying_a_rollout_reproduces_the_log_probs(task_env, arch, critic):
    env = task_env
    torch.manual_seed(0)
    env.reset(6)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    g = CropGeometry()
    pol = (EgoPolicy if arch == "ego" else FusionPolicy)(L["unit_types"], critic=critic)
    static = static_tensor(env, "cpu")
    h = pol.initial_state(R, "cpu")
    ro = Rollout(h0=h.clone())
    ro.statics.append(static)
    prev_v = torch.zeros(R, dtype=torch.bool)
    prev_d = torch.zeros(R, dtype=torch.bool)
    for t in range(6):
        ob = build(to_torch(env.obs, "cpu"))
        h = h * (prev_v & ~prev_d).float()[:, None]
        if t == 0:
            ro.h0 = h.clone()
        priv = (critic_maps(static, ob["pose"], ob["self"], ob["agent"], torch.arange(R), (L["world_w"], L["world_h"]))
                if critic == "priv" else None)
        cont, disc, lp, v, h = pol.act(ob, crop_maps(static, ob["pose"], (L["world_w"], L["world_h"]), g), h, priv=priv)
        env.step(np.ascontiguousarray(cont.clamp(-1, 1).numpy().reshape(2, S, 5)),
                 np.ascontiguousarray(to_env_disc(disc, ob["self"]).numpy().reshape(2, S, 3).astype(np.int32)))
        done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool))
        ro.add(ob, 0, cont, disc, lp, v, torch.zeros(R), done)
        prev_v, prev_d = ob["agent"], done
    d = ro.stacked()
    d["static_id"] = ro.static_id
    rows = d["valid"].any(0).nonzero().squeeze(-1)
    with torch.no_grad():
        lp, v, _, _ = evaluate_rows(pol, d, rows, ro.h0, ro.statics, (L["world_w"], L["world_h"]), g)
    m = d["valid"][:, rows]
    assert torch.allclose(lp[m], d["logp"][:, rows][m], atol=1e-4)
    assert torch.allclose(v[m], d["value"][:, rows][m], atol=1e-4)


def test_committed_heads_are_held_and_add_no_log_prob():
    from swarmfront_rl.ego.policy import free_masks
    f = torch.zeros(4, SELF_F)
    f[:, 22] = 1.0                      # weapon up
    f[1, 6] = 0.5                       # changing stance: move, speed, stance and trigger held; turn and aim free
    f[2, 10] = 0.9 / 2.0                # 0.9 s of reload left: trigger held
    f[3, 22] = 0.4                      # raising the weapon after running: trigger held
    fc, fd = free_masks(f)
    assert fc.tolist() == [[True] * 5, [False, False, True, True, True], [True] * 5, [True] * 5]
    assert fd.tolist() == [[True] * 3, [False, False, False], [False, True, True], [False, True, True]]
    torch.manual_seed(0)
    pol = EgoPolicy(3)
    mu, std, logits = torch.zeros(4, 5), torch.ones(4, 5), [torch.randn(4, n) for n in (2, 3, 4)]
    cont, disc = torch.randn(4, 5), torch.zeros(4, 3, dtype=torch.long)
    lp = pol.log_prob(mu, std, logits, cont, disc, (fc, fd))
    n = torch.distributions.Normal(mu, std).log_prob(cont)
    expect1 = n[1, 2:].sum()            # only turn and aim count for the row changing stance
    assert torch.allclose(lp[1], expect1)


def test_privileged_unit_map_sees_all_round():
    """An enemy 20 m behind the agent (outside its view) is on the critic's map; one aiming at it is marked."""
    g = CRITIC_GEO
    pose = torch.tensor([[100.0, 100.0, 0.0, 0.0],        # row 0: side 0, the agent, facing +x
                         [110.0, 100.0, 0.0, 0.0],        # row 1: side 0, friend 10 m ahead
                         [80.0, 100.0, 0.0, 0.0],         # row 2: side 1, enemy 20 m behind, facing +x (at the agent)
                         [100.0, 120.0, 0.0, 0.0]])       # row 3: side 1, enemy 20 m to the left, facing +x (away)
    feats = torch.zeros(4, SELF_F)
    feats[:, 0] = 1.0
    alive = torch.ones(4, dtype=torch.bool)
    m = unit_maps(pose, feats, alive, torch.tensor([0]), g)[0]
    assert m.shape == (UNIT_C, g.rows, g.cols)
    def cell(ahead, left):
        return int((g.far_m - ahead) // g.cell_m), int(round((g.cols - 1) / 2 - left / g.cell_m))
    assert m[0][cell(10, 0)] > 0 and m[0].sum() == m[0][cell(10, 0)]          # friend; the agent itself left out
    assert m[1][cell(-20, 0)] > 0 and m[1][cell(0, 20)] > 0 and m[1].gt(0).sum() == 2
    assert m[2][cell(-20, 0)] > 0.3 and m[2][cell(0, 20)] < 0.01            # only the enemy aiming at it
    assert m[3][cell(-20, 0)] == 1.0
    alive[2] = False
    assert unit_maps(pose, feats, alive, torch.tensor([0]), g)[0, 1].gt(0).sum() == 1


def test_task_anchor_is_projected_into_the_agent_frame(task_env):
    task_env.reset(3)
    raw = to_torch(task_env.obs, "cpu")
    ob = build(raw)
    a = ob["agent"]
    verb, tk = ob["task_verb"][a], ob["task"][a]
    assert set(verb.tolist()) == {0, 1}                                   # survive and move_to both present
    pose = ob["pose"][a]
    anchor = raw["task"].reshape(-1, raw["task"].shape[-1])[a][:, 1:3]
    d = anchor - pose[:, :2]
    c, s_ = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
    assert torch.allclose(tk[:, 0], d[:, 0] * c + d[:, 1] * s_, atol=1e-3)            # ahead
    assert torch.allclose(tk[:, 1], -d[:, 0] * s_ + d[:, 1] * c, atol=1e-3)           # left
    assert torch.allclose(tk[verb == 0, 5], torch.ones(int((verb == 0).sum())))     # SURVIVE starts inside its area
    assert torch.isfinite(ob["embod"]).all() and torch.isfinite(ob["self_rel"]).all()
    assert (ob["type"][a] > 0).all() and (ob["type"][~a] == 0).all()


def test_fusion_streams_meet_only_in_fusion(task_env):
    """Perception reads only what the agent perceives; the task and the embodiment do change the action."""
    task_env.reset(3)
    L = task_env.layout
    torch.manual_seed(0)
    pol = FusionPolicy(L["unit_types"])
    ob = build(to_torch(task_env.obs, "cpu"))
    static = static_tensor(task_env, "cpu")
    crops = crop_maps(static, ob["pose"], (L["world_w"], L["world_h"]), CropGeometry())
    other = dict(ob)
    other["task"] = ob["task"] + 5.0
    other["task_verb"] = 1 - ob["task_verb"]
    other["self"] = ob["self"] * 0.0
    other["embod"] = ob["embod"] * 2.0
    with torch.no_grad():
        p1, _ = pol.perceive(ob, crops)
        p2, _ = pol.perceive(other, crops)
        assert torch.equal(p1, p2)
        for key in ("task", "embod"):
            changed = dict(ob)
            changed[key] = other[key]
            if key == "task":
                changed["task_verb"] = other["task_verb"]
            assert not torch.allclose(pol.encode(ob, crops), pol.encode(changed, crops))
