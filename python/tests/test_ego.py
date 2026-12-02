"""Ego-centric observation, policy and recurrent PPO (docs/01_milestones/03_EMBODIED_AGENTS.md E3)."""
import math
import pathlib

import numpy as np
import pytest
import torch

import swarmfront as sf
from swarmfront_rl.ego.obs import (CRITIC_GEO, MAP_C, SELF_F, UNIT_C, CropGeometry, build, critic_maps, crop_maps,
                                   static_tensor, to_torch, unit_maps)
from swarmfront_rl.ego.fusion import BlindMlpPolicy, FusionPolicy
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


@pytest.fixture(scope="module")
def body_arm_env():
    """task_env with the body_arm action set (arm + body choices, no deadzone)."""
    sf.load_unit_types(str(ROOT / "game" / "data" / "units"))
    cfg = sf.BodyEnvConfig()
    cfg.units = [("german_rifleman_v1", 40)]
    cfg.spawn_extent = 0.5
    cfg.tasks.p_move_to = 0.5
    cfg.aim_rate = True
    cfg.body_arm = True
    e = sf.BodyEnv(cfg, seed=4)
    yield e
    sf.use_builtin_unit_types()


@pytest.mark.parametrize("arch,critic,actions", [
    ("ego", "own", "legacy"), ("ego", "priv", "legacy"), ("fusion", "own", "legacy"), ("fusion", "priv", "legacy"),
    ("blind_mlp", "priv", "legacy"), ("ego", "own", "body_arm"), ("fusion", "priv", "body_arm"),
    ("blind_mlp", "priv", "body_arm")])
def test_replaying_a_rollout_reproduces_the_log_probs(request, arch, critic, actions):
    env = request.getfixturevalue("task_env" if actions == "legacy" else "body_arm_env")
    torch.manual_seed(0)
    env.reset(6)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    g = CropGeometry()
    pol = {"ego": EgoPolicy, "fusion": FusionPolicy, "blind_mlp": BlindMlpPolicy}[arch](L["unit_types"], critic=critic,
                                                                                    actions=actions)
    static = static_tensor(env, "cpu")
    h = pol.initial_state(R, "cpu")
    ro = Rollout(h0=h.clone())
    ro.statics.append(static)
    prev_v = torch.zeros(R, dtype=torch.bool)
    prev_d = torch.zeros(R, dtype=torch.bool)
    for t in range(12 if actions == "body_arm" else 6):
        ob = build(to_torch(env.obs, "cpu"))
        h = h * (prev_v & ~prev_d).float()[:, None]
        if t == 0:
            ro.h0 = h.clone()
        priv = (critic_maps(static, ob["pose"], ob["self"], ob["agent"], torch.arange(R), (L["world_w"], L["world_h"]))
                if critic == "priv" else None)
        cont, disc, lp, v, h = pol.act(ob, crop_maps(static, ob["pose"], (L["world_w"], L["world_h"]), g), h, priv=priv)
        env.step(np.ascontiguousarray(cont.clamp(-1, 1).numpy().reshape(2, S, 5)),
                 np.ascontiguousarray(pol.actions.to_env(disc, ob).numpy().reshape(2, S, 3).astype(np.int32)))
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


@pytest.mark.parametrize("Policy", [FusionPolicy, EgoPolicy])
def test_initial_move_bias_sets_the_mean_forward_move(Policy):
    torch.manual_seed(0)
    h = torch.randn(64, 256)
    for init in (0.0, 0.6):
        mu, *_ = Policy(3, init_move=init).heads(h, None) if Policy is EgoPolicy else \
            Policy(3, init_move=init, critic="own").heads(h, None)
        assert mu[:, 0].mean().item() == pytest.approx(init, abs=0.02)   # move fwd
        assert mu[:, 1:].abs().mean().item() < 0.02                      # move left, turn, aim: still 0


def test_body_arm_choices_mask_the_heads_they_switch_off():
    """body_arm: no aim on the move, no trigger while the weapon can't fire, the body choice held during a stance
    change; turn counts only with arm = nothing, the move only in a moving mode, aim only with arm = aim. Replay masks
    (from the stored actions) give the same log-probability as sampling."""
    from swarmfront_rl.ego.actions import (ARM_AIM, ARM_NOTHING, MODE_CRAWL, MODE_PRONE, MODE_STAND, MODE_WALK,
                                           BodyArmActions)
    A = BodyArmActions()
    N = 4
    self_f = torch.zeros(N, SELF_F)
    self_f[:, 22] = 1.0                                   # weapon up, no cooldown: can fire
    self_f[2, 6] = 0.5                                    # row 2: a stance change under way (can't fire)
    modes = [MODE_STAND, MODE_WALK, MODE_STAND, MODE_CRAWL]
    mode = torch.nn.functional.one_hot(torch.tensor(modes), 6).float()
    ob = {"self": self_f, "mode": mode}
    arm_logits = torch.tensor([[0.0, 10.0, 5.0]]).expand(N, 3)      # prefers aim, then trigger
    body_logits = mode * 10.0                                       # each row prefers to stay in its mode...
    body_logits[2] = torch.nn.functional.one_hot(torch.tensor(MODE_PRONE), 6).float() * 10.0  # ...row 2 wants prone
    mu, std = torch.zeros(N, 5), torch.full((N, 5), 0.3)
    cont, disc, masks = A.sample(mu, std, (arm_logits, body_logits), ob, greedy=True)
    arm, body = disc[:, 0].tolist(), disc[:, 1].tolist()
    assert body == modes                                  # row 2: held at its current mode during the stance change
    assert arm == [ARM_AIM, 2, ARM_AIM, 2]                # walking / crawling: aim not allowed -> trigger
    fc, fd, _ = masks
    assert fc[0].tolist() == [0, 0, 0, 1, 1]              # standing, aiming: no move, no turn, aim counts
    assert fc[1].tolist() == [1, 1, 0, 0, 0]              # walking, firing: move counts, turn and aim don't
    assert fc[2].tolist() == [0, 0, 0, 1, 1] and fd[2].tolist() == [1, 0]   # stance change: body choice held
    # no trigger while it can't fire: row 2 with aim forbidden too (walking target) -> nothing
    ob2 = {"self": self_f.clone(), "mode": mode.clone()}
    ob2["mode"][2] = torch.nn.functional.one_hot(torch.tensor(MODE_WALK), 6).float()
    body2 = ob2["mode"] * 10.0
    _, disc2, _ = A.sample(mu, std, (arm_logits, body2), ob2, greedy=True)
    assert disc2[2, 0].item() == ARM_NOTHING
    # sampled actions: the replay masks give the same log-probability
    torch.manual_seed(0)
    lg = (torch.randn(N, 3), torch.randn(N, 7))
    cont, disc, masks = A.sample(mu, std, lg, ob)
    lp = A.log_prob(mu, std, lg, cont, disc, masks)
    assert torch.allclose(lp, A.log_prob(mu, std, lg, cont, disc, A.masks(ob, disc)))


def test_crosshair_turn_and_look_pitch_count_in_every_mode_aim_yaw_never():
    """crosshair (first-person view): turn and look pitch count whatever the arm choice (aiming included), the aim-yaw
    head never; the move only in a moving mode; no raising the sights on the move; every step is a decision; the
    body stream reads the mode and the sights state; replay masks give the sampling log-probability."""
    from swarmfront_rl.ego.actions import ARM_AIM, MODE_CRAWL, MODE_STAND, MODE_WALK, CrosshairActions
    A = CrosshairActions()
    N = 3
    self_f = torch.zeros(N, SELF_F)
    self_f[:, 22] = 1.0
    modes = [MODE_STAND, MODE_WALK, MODE_CRAWL]
    mode = torch.nn.functional.one_hot(torch.tensor(modes), 6).float()
    ob = {"self": self_f, "mode": mode, "arm": torch.zeros(N, 2)}
    arm_logits = torch.tensor([[0.0, 10.0, 5.0]]).expand(N, 3)
    mu, std = torch.zeros(N, 5), torch.full((N, 5), 0.3)
    cont, disc, masks = A.sample(mu, std, (arm_logits, mode * 10.0), ob, greedy=True)
    assert disc[:, 0].tolist() == [ARM_AIM, 2, 2]          # sights only standing still (else trigger)
    fc, _, _ = masks
    assert fc[0].tolist() == [0, 0, 1, 0, 1]               # standing, raising the sights: turn and pitch count
    assert fc[1].tolist() == [1, 1, 1, 0, 1]               # walking, firing: move, turn, pitch
    assert bool(A.decision(ob, disc).all())
    assert A.body_extra(ob).shape == (N, 8) and A.n_mode == 8
    torch.manual_seed(0)
    lg = (torch.randn(N, 3), torch.randn(N, 6))
    cont, disc, masks = A.sample(mu, std, lg, ob)
    assert torch.allclose(A.log_prob(mu, std, lg, cont, disc, masks), A.log_prob(mu, std, lg, cont, disc, A.masks(ob, disc)))


def test_crouch_walk_and_run_steer_masks():
    """User decisions 2026-11-29: crouch walk (7th body option) moves like walk / crawl (move counts, no sights, hip
    fire allowed); run_steer: move left doesn't count while running (forward only, steered by turning); a 7-wide
    obs["mode"] is read as 6 by an action set without crouch walk."""
    from swarmfront_rl.ego.actions import (ARM_AIM, ARM_TRIGGER, MODE_CROUCH_WALK, MODE_RUN, MODE_STAND, MODE_WALK,
                                           CrosshairActions)
    A = CrosshairActions(crouch_walk=True, run_steer=True)
    assert A.disc == (3, 7) and A.n_mode == 9 and len(A.init_bias[1]) == 7
    N = 4
    self_f = torch.zeros(N, SELF_F)
    self_f[:, 22] = 1.0
    modes = [MODE_CROUCH_WALK, MODE_RUN, MODE_WALK, MODE_STAND]
    mode = torch.nn.functional.one_hot(torch.tensor(modes), 7).float()
    ob = {"self": self_f, "mode": mode, "arm": torch.zeros(N, 2)}
    arm_logits = torch.tensor([[0.0, 10.0, 5.0]]).expand(N, 3)      # prefers aim, then trigger
    mu, std = torch.zeros(N, 5), torch.full((N, 5), 0.3)
    _, disc, (fc, _, _) = A.sample(mu, std, (arm_logits, mode * 10.0), ob, greedy=True)
    assert disc[:, 1].tolist() == modes
    assert disc[:, 0].tolist() == [ARM_TRIGGER, ARM_TRIGGER, ARM_TRIGGER, ARM_AIM]   # sights only standing still
    assert fc[0].tolist() == [1, 1, 1, 0, 1]               # crouch walk: move fwd / left, turn, pitch
    assert fc[1].tolist() == [1, 0, 1, 0, 1]               # run: forward and turn only
    assert fc[2].tolist() == [1, 1, 1, 0, 1]               # walk: strafing still counts
    assert A.body_extra(ob).shape == (N, 9)
    old = CrosshairActions()                               # no crouch walk: the first six of a 7-wide mode
    assert old.body_extra(ob).shape == (N, 8) and old.disc == (3, 6)


def test_init_from_widens_a_six_option_body_choice():
    """--init-from a 6-option checkpoint into a crouch-walk policy: the old options' logits are unchanged and the new
    one starts at its initial bias; the body stream ignores the new mode column at first."""
    from swarmfront_rl.ego.fusion import FusionPolicy
    from swarmfront_rl.ego.train import widen_body_choice
    torch.manual_seed(0)
    old = FusionPolicy(3, critic="own", actions="crosshair", mode_bonus=4.0)
    new = FusionPolicy(3, critic="own", actions="crosshair", mode_bonus=4.0, crouch_walk=True, run_steer=True)
    sd, widened = widen_body_choice(new, old.state_dict())
    assert widened
    new.load_state_dict(sd)
    assert torch.equal(new.logits.bias[:-1], old.logits.bias) and new.logits.bias[-1].item() == -3.0
    assert torch.equal(new.logits.weight[:-1], old.logits.weight) and not new.logits.weight[-1].any()
    w_old, w_new = old.body[0].weight, new.body[0].weight
    assert w_new.shape[1] == w_old.shape[1] + 1 and not w_new[:, w_old.shape[1] - 2].any()
    assert torch.equal(torch.cat([w_new[:, :w_old.shape[1] - 2], w_new[:, -2:]], 1), w_old)
    assert widen_body_choice(old, old.state_dict())[1] is False      # same shape: left alone


def test_entropy_floor_keeps_every_allowed_option_possible():
    """With floor f, each allowed option has probability >= f / (number allowed); disallowed ones stay at 0; the
    replayed log-probability matches sampling; greedy actions ignore the floor."""
    from swarmfront_rl.ego.actions import MODE_STAND, MODE_WALK, BodyArmActions
    f = 0.03
    A = BodyArmActions(floor=f)
    N = 2
    self_f = torch.zeros(N, SELF_F)
    self_f[:, 22] = 1.0
    mode = torch.nn.functional.one_hot(torch.tensor([MODE_STAND, MODE_WALK]), 6).float()
    ob = {"self": self_f, "mode": mode}
    arm_lg, body_lg = torch.tensor([[20.0, 0.0, 0.0]]).expand(N, 3), torch.tensor([[0, 20.0, 0, 0, 0, 0]]).expand(N, 6)
    p_body = torch.softmax(A.dist_logits(body_lg), -1)
    assert (p_body >= f / 6 - 1e-6).all()
    allowed = torch.tensor([[True, True, True], [True, False, True]])     # row 1 walks: no aim
    p_arm = torch.softmax(A.dist_logits(arm_lg, allowed), -1)
    assert (p_arm[allowed] >= f / 3 - 1e-6).all() and p_arm[1, 1] < 1e-9
    mu, std = torch.zeros(N, 5), torch.full((N, 5), 0.3)
    _, disc, _ = A.sample(mu, std, (arm_lg, body_lg), ob, greedy=True)
    assert disc.tolist() == [[0, 1], [0, 1]]                              # greedy: the argmax, floor or not
    torch.manual_seed(1)
    cont, disc, masks = A.sample(mu, std, (arm_lg, body_lg), ob)
    assert torch.allclose(A.log_prob(mu, std, (arm_lg, body_lg), cont, disc, masks),
                          A.log_prob(mu, std, (arm_lg, body_lg), cont, disc, A.masks(ob, disc)))


@pytest.fixture(scope="module")
def mixed_env():
    """The mixed-task world: one side of agents, passive dummies, all four verbs, body_arm actions."""
    sf.load_unit_types(str(ROOT / "game" / "data" / "units"))
    cfg = sf.BodyEnvConfig()
    cfg.units = [("german_rifleman_v1", 60)]
    cfg.spawn_extent = 0.4
    cfg.one_side = True
    cfg.dummies = 40
    cfg.aim_rate = True
    cfg.body_arm = True
    cfg.aim_command = True
    cfg.tasks.p_move_to, cfg.tasks.p_kill_at, cfg.tasks.p_engage_from = 0.3, 0.4, 0.2
    cfg.tasks.goal_min, cfg.tasks.goal_max, cfg.tasks.goal_log = 5.0, 120.0, True
    e = sf.BodyEnv(cfg, seed=5)
    yield e, cfg
    sf.use_builtin_unit_types()


def test_kill_at_target_pointer_flags_only_the_targets_token(mixed_env):
    env, cfg = mixed_env
    env.reset(5)
    assert cfg.rewards()["kill_at"]["target_kill"] == 1.0 and cfg.rewards()["engage_from"]["kill"] == 1.0
    ob = build(to_torch(env.obs, "cpu"))
    verbs = sf.task_verbs()
    kill = ob["agent"] & (ob["task_verb"] == verbs.index("kill_at"))
    assert kill.sum() > 10 and (ob["task_verb"][ob["agent"]] == verbs.index("engage_from")).sum() > 3
    raw = np.array(env.obs["task"]).reshape(ob["agent"].shape[0], -1)
    tgt = raw[:, sf.body_task_feature_names().index("target")]
    sight = np.array(env.obs["sight"]).reshape(ob["agent"].shape[0], -1)
    flags = ob["ent_target"].numpy()
    assert (flags.sum(1) <= 1).all() and flags[~kill.numpy()].sum() == 0
    seen = [(r, int(tgt[r])) for r in np.nonzero(kill.numpy())[0] if int(tgt[r]) in sight[r]]
    assert seen                                                     # some targets are in sight at the start
    for r, t in seen:
        assert flags[r, list(sight[r]).index(t)] == 1.0


def test_replay_with_mixed_tasks_and_the_target_pointer(mixed_env):
    env, _ = mixed_env
    torch.manual_seed(0)
    env.reset(7)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    g, wh = CropGeometry(), (L["world_w"], L["world_h"])
    pol = FusionPolicy(L["unit_types"], critic="priv", actions="body_arm", disc_floor=0.003, task_pointer=True,
                       mode_bonus=4.0, aim_command=True, state_std=True)
    static = static_tensor(env, "cpu")
    h = pol.initial_state(R, "cpu")
    ro = Rollout(h0=h.clone())
    ro.statics.append(static)
    prev_v = prev_d = torch.zeros(R, dtype=torch.bool)
    for t in range(10):
        ob = build(to_torch(env.obs, "cpu"))
        h = h * (prev_v & ~prev_d).float()[:, None]
        if t == 0:
            ro.h0 = h.clone()
        priv = critic_maps(static, ob["pose"], ob["self"], ob["agent"], torch.arange(R), wh)
        cont, disc, lp, v, h = pol.act(ob, crop_maps(static, ob["pose"], wh, g), h, priv=priv)
        env.step(np.ascontiguousarray(cont.clamp(-1, 1).numpy().reshape(2, S, 5)),
                 np.ascontiguousarray(pol.actions.to_env(disc, ob).numpy().reshape(2, S, 3).astype(np.int32)))
        done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool))
        ro.add(ob, 0, cont, disc, lp, v, torch.zeros(R), done, pol.actions.decision(ob, disc))
        prev_v, prev_d = ob["agent"], done
    d = ro.stacked()
    d["static_id"] = ro.static_id
    assert (~d["decision"] & d["valid"]).any()                     # some agents were in an aim commitment
    rows = d["valid"].any(0).nonzero().squeeze(-1)
    with torch.no_grad():
        lp, v, _, _ = evaluate_rows(pol, d, rows, ro.h0, ro.statics, wh, g)
    m = d["valid"][:, rows]
    assert torch.allclose(lp[m], d["logp"][:, rows][m], atol=1e-4)
    assert torch.allclose(v[m], d["value"][:, rows][m], atol=1e-4)


def test_current_mode_bonus_makes_the_mode_persist():
    """An untrained body_arm policy with the +4 current-mode bonus mostly stays in its mode (walk ~98%, stand ~96%
    per step); without it the choice ignores the mode. The bonus is a learnable parameter."""
    from swarmfront_rl.ego.actions import MODE_STAND, MODE_WALK
    torch.manual_seed(0)
    pol = FusionPolicy(3, critic="own", actions="body_arm", mode_bonus=4.0)
    assert isinstance(pol.mode_bonus, torch.nn.Parameter) and pol.mode_bonus.item() == 4.0
    bias = pol.logits.bias.detach()[3:]                              # body logits at init (weights ~0)
    for mode, at_least in ((MODE_WALK, 0.97), (MODE_STAND, 0.93)):
        ob = {"mode": torch.nn.functional.one_hot(torch.tensor([mode]), 6).float()}
        (_, body), = [pol.adjust_logits((None, bias[None]), ob)]
        p_stay = torch.softmax(body, -1)[0, mode].item()
        assert p_stay >= at_least, (mode, p_stay)
    assert FusionPolicy(3, critic="own", actions="body_arm").mode_bonus is None


def test_gae_credits_a_commitment_to_the_decision_that_started_it():
    """Across committed (non-decision) steps lambda is 1: the decision's advantage is the discounted return of the
    whole commitment plus the value after it, as one semi-MDP step."""
    from swarmfront_rl.ego.ppo import compute_gae
    g, lam = 0.9, 0.0
    reward = torch.tensor([[1.0], [1.0], [1.0], [1.0]])
    value = torch.tensor([[0.0], [0.0], [0.0], [5.0]])
    done = torch.zeros(4, 1, dtype=torch.bool)
    valid = torch.ones(4, 1, dtype=torch.bool)
    decision = torch.tensor([[True], [False], [False], [True]])
    adv, _ = compute_gae(reward, done, value, valid, torch.zeros(1), g, lam, decision)
    assert adv[0, 0].item() == pytest.approx(1 + g + g * g + g ** 3 * 5.0)
    adv0, _ = compute_gae(reward, done, value, valid, torch.zeros(1), g, lam)   # every step a decision
    assert adv0[0, 0].item() == pytest.approx(1.0)


def test_aim_commitment_holds_every_head_and_state_std_starts_at_the_old_noise():
    from swarmfront_rl.ego.actions import MODE_STAND, BodyArmActions
    from swarmfront_rl.ego.policy import INIT_STD
    A = BodyArmActions(aim_command=True)
    N = 2
    ob = {"self": torch.zeros(N, SELF_F), "mode": torch.nn.functional.one_hot(torch.tensor([MODE_STAND] * N), 6).float(),
          "arm": torch.tensor([[1.0, 1.0], [0.0, 0.0]])}             # row 0 committed, row 1 free
    ob["self"][:, 22] = 1.0
    mu, std = torch.zeros(N, 5), torch.full((N, 5), 0.3)
    cont, disc, (fc, fd, _) = A.sample(mu, std, (torch.zeros(N, 3), torch.zeros(N, 6)), ob)
    assert fc[0].sum() == 0 and fd[0].sum() == 0 and (cont[0] == 0).all() and disc[0, 1].item() == MODE_STAND
    assert A.decision(ob, disc).tolist() == [False, True] and A.n_mode == 8
    pol = FusionPolicy(3, critic="own", actions="body_arm", aim_command=True, state_std=True)
    h = torch.randn(4, 256)
    _, std, _, _ = pol.heads(h)
    assert torch.allclose(std, torch.tensor(INIT_STD).expand(4, 5), atol=1e-5)   # zero weights: the old noise
    with torch.no_grad():
        pol.std_head.weight.normal_(0, 0.1)
    _, std, _, _ = pol.heads(h)
    assert std.std(0).min() > 0                                        # now it depends on the state


def test_acting_on_live_rows_only_matches_acting_on_every_row(mixed_env):
    """act_live (policy on agent rows only) gives the agents exactly what act() on every row gives them."""
    env, _ = mixed_env
    env.reset(9)
    L = env.layout
    R, wh, g = 2 * L["slots"], (L["world_w"], L["world_h"]), CropGeometry()
    torch.manual_seed(0)
    pol = FusionPolicy(L["unit_types"], critic="priv", actions="body_arm", task_pointer=True, mode_bonus=4.0,
                       aim_command=True, state_std=True)
    ob = build(to_torch(env.obs, "cpu"))
    static = static_tensor(env, "cpu")
    h = torch.randn(R, pol.hidden)
    full = pol.act(ob, crop_maps(static, ob["pose"], wh, g), h, greedy=True,
                   priv=critic_maps(static, ob["pose"], ob["self"], ob["agent"], torch.arange(R), wh))
    live = pol.act_live(ob, static, h, wh, g, greedy=True)
    a = ob["agent"]
    assert a.sum() < R / 2                                              # most rows are not agents here
    for x, y in zip(full, live):
        assert torch.allclose(x[a].float(), y[a].float(), atol=1e-5)
    assert (live[0][~a] == 0).all() and torch.equal(live[4][~a], h[~a])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 autocast is for CUDA")
def test_bf16_encoders_keep_the_replay_close(mixed_env):
    env, _ = mixed_env
    env.reset(7)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    g, wh, dev = CropGeometry(), (L["world_w"], L["world_h"]), torch.device("cuda")
    torch.manual_seed(0)
    pol = FusionPolicy(L["unit_types"], critic="priv", actions="body_arm", task_pointer=True, mode_bonus=4.0,
                       aim_command=True, state_std=True).to(dev)
    pol.amp = True
    static = static_tensor(env, dev)
    h = pol.initial_state(R, dev)
    ro = Rollout(h0=h.clone())
    ro.statics.append(static)
    prev_v = prev_d = torch.zeros(R, dtype=torch.bool, device=dev)
    for t in range(8):
        ob = build(to_torch(env.obs, dev))
        h = h * (prev_v & ~prev_d).float()[:, None]
        if t == 0:
            ro.h0 = h.clone()
        cont, disc, lp, v, h = pol.act_live(ob, static, h, wh, g)
        env.step(np.ascontiguousarray(cont.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                 np.ascontiguousarray(pol.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3).astype(np.int32)))
        done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(dev)
        ro.add(ob, 0, cont, disc, lp, v, torch.zeros(R, device=dev), done, pol.actions.decision(ob, disc))
        prev_v, prev_d = ob["agent"], done
    d = ro.stacked()
    d["static_id"] = ro.static_id
    rows = d["valid"].any(0).nonzero().squeeze(-1)
    with torch.no_grad():
        lp, v, _, _ = evaluate_rows(pol, d, rows, ro.h0, ro.statics, wh, g)
    m = d["valid"][:, rows]
    err = (lp[m] - d["logp"][:, rows][m]).abs()
    print(f"bf16 replay: log-prob error mean {err.mean():.4f}, max {err.max():.4f}")
    assert err.mean() < 0.01 and err.max() < 0.1


def test_task_aim_potential_points_at_the_task_target():
    """KILL_AT: the angle to the target (its seen token, else the task place); ENGAGE_FROM: the nearest seen enemy,
    only inside the area; other verbs 0."""
    from swarmfront_rl.ego.obs import ENT_F, TASK_F, VERBS
    from swarmfront_rl.ego.shaping import task_aim_potential
    N, K = 4, 2
    ob = {"agent": torch.ones(N, dtype=torch.bool), "self": torch.zeros(N, SELF_F), "task": torch.zeros(N, TASK_F),
          "task_verb": torch.tensor([VERBS.index("kill_at")] * 2 + [VERBS.index("engage_from"), VERBS.index("move_to")]),
          "ent": torch.zeros(N, K, ENT_F), "ent_mask": torch.zeros(N, K, dtype=torch.bool),
          "ent_target": torch.zeros(N, K)}
    ob["self"][:, 0] = 1.0                                         # eye height 1.5 m
    b = math.radians(30)
    ob["task"][:2, 0], ob["task"][:2, 1] = 20 * math.cos(b), 20 * math.sin(b)   # target 20 m away at 30 deg left
    ob["self"][0, 7] = b / 1.0472                                  # row 0: weapon on the target's bearing
    phi = task_aim_potential(ob)
    assert phi[0] == pytest.approx(1.0, abs=1e-4)                  # unseen target: the place's bearing
    assert phi[1] == pytest.approx(math.exp(-b / 0.25), rel=1e-3)  # weapon straight ahead: 30 deg off
    assert phi[2] == 0 and phi[3] == 0                             # ENGAGE_FROM outside its area; MOVE_TO
    # row 1 sees its target straight ahead (token overrides the place); row 2 is inside with an enemy ahead
    for r in (1, 2):
        ob["ent"][r, 0, 0] = 0.5                                   # 20 m ahead (x / 40)
        ob["ent"][r, 0, 2] = 0.5
        ob["ent"][r, 0, 6] = 1.0                                   # standing
        ob["ent"][r, 0, 9] = 1.0                                   # enemy
        ob["ent_mask"][r, 0] = True
    ob["ent_target"][1, 0] = 1.0
    ob["task"][2, 5] = 1.0                                         # inside the area
    phi = task_aim_potential(ob)
    assert phi[1] > 0.9 and phi[2] > 0.9 and phi[3] == 0


def test_body_entropy_weight_scales_only_the_body_choice():
    """--ent-body: the discrete entropy bonus weighs the body choice on its own (arm head unchanged)."""
    from swarmfront_rl.ego.actions import CrosshairActions
    A = CrosshairActions()
    N = 3
    std, lg = torch.full((N, 5), 0.3), (torch.randn(N, 3), torch.randn(N, 6))
    masks = (torch.ones(N, 5), torch.ones(N, 2), [None, None])
    _, both = A.entropy(std, lg, masks)
    _, arm = A.entropy(std, lg, masks, (1.0, 0.0))
    _, tenth = A.entropy(std, lg, masks, (1.0, 0.1))
    assert torch.allclose(tenth, arm + 0.1 * (both - arm))


def test_simple_sights_mask_the_trigger_while_the_sights_rise():
    """simple_sights: no trigger while raising (0 < progress, not up); hip fire (down) and aimed fire (up) allowed."""
    from swarmfront_rl.ego.actions import ARM_TRIGGER, MODE_STAND, CrosshairActions
    A = CrosshairActions()
    A.simple_sights = True
    N = 3
    self_f = torch.zeros(N, SELF_F)
    self_f[:, 22] = 1.0                                   # weapon up, no cooldown
    ob = {"self": self_f, "mode": torch.nn.functional.one_hot(torch.full((N,), MODE_STAND), 6).float(),
          "arm": torch.tensor([[0.0, 0.0], [0.34, 0.0], [1.0, 1.0]])}   # down, rising, up
    lg = (torch.tensor([[0.0, 0.0, 10.0]]).expand(N, 3), ob["mode"] * 10.0)
    _, disc, (_, _, allowed) = A.sample(torch.zeros(N, 5), torch.full((N, 5), 0.3), lg, ob, greedy=True)
    assert allowed[0][:, ARM_TRIGGER].tolist() == [True, False, True]
    assert disc[:, 0].tolist()[0] == ARM_TRIGGER and disc[1, 0] != ARM_TRIGGER and disc[2, 0] == ARM_TRIGGER


def test_solid_bodies_flag_and_contact_readout():
    """User decision 2026-12-02: BodyEnvConfig.solid_bodies; each step's contacts per agent in outcome["bumps"]
    (1 terrain, 2 unit, 4 blocked)."""
    sf.load_unit_types(str(ROOT / "game" / "data" / "units"))
    try:
        cfg = sf.BodyEnvConfig()
        assert cfg.solid_bodies is False
        cfg.solid_bodies = True
        cfg.units = [("german_rifleman_v1", 20)]
        e = sf.BodyEnv(cfg, seed=4)
        S = e.layout["slots"]
        cont = np.zeros((2, S, 5), np.float32)
        cont[..., 0] = 1.0                                         # everyone walks forward
        disc = np.zeros((2, S, 3), np.int32)
        for _ in range(30):
            e.step(cont, disc)
        b = np.array(e.outcome["bumps"])
        assert b.shape == (2, S) and b.dtype == np.uint8 and (b & 4).any()   # someone got blocked
    finally:
        sf.use_builtin_unit_types()
