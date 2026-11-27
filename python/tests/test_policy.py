"""Policy heads and PPO pieces on real battle observations."""
import numpy as np
import pytest
import torch

import swarmfront as sf
from swarmfront_rl.model import ATTACK_UNIT, PolicyConfig, make_policy
from swarmfront_rl.ppo import PPOConfig, Rollout, compute_gae, obs_to_cpu, ppo_update
from swarmfront_rl.train import make_configs, static_tensor, step_env


@pytest.fixture(scope="module")
def setup():
    ec, oc = make_configs(per_side=40, max_ticks=600)
    ec.spawn = "blocks"
    ec.start_distance = 15.0  # in contact, so AttackUnit is available
    env = sf.BattleEnv(ec, oc, seed=2)
    S = env.layout["slots"]
    z = np.zeros((2, S), np.int32)
    for _ in range(3):
        env.step(z, z, z, z)
    torch.manual_seed(0)
    policy = make_policy(env.layout, oc, PolicyConfig()).eval()
    return env, policy


def test_actions_respect_masks(setup):
    env, policy = setup
    obs = obs_to_cpu(env.obs)
    act = policy.act(obs, static_tensor(env))
    a_type = act["type"].numpy()
    mask = env.obs["action_mask"]
    agent = env.obs["agent"].astype(bool)
    rows = np.argwhere(agent)
    assert np.all(mask[rows[:, 0], rows[:, 1], a_type[agent]] == 1)          # every chosen type is allowed
    assert np.all(a_type[~agent] == 0)                                          # non-agent slots: Keep
    att = agent & (a_type == ATTACK_UNIT)
    tgt = act["target"].numpy()
    picked = env.obs["enemy_idx"][att, tgt[att]] if att.any() else np.array([0])
    assert np.all(picked >= 0)                                                  # pointer only to listed enemies
    assert torch.isfinite(act["logprob"]).all() and torch.isfinite(act["value"]).all()


def test_evaluate_matches_act(setup):
    env, policy = setup
    obs = obs_to_cpu(env.obs)
    static = static_tensor(env)
    act = policy.act(obs, static)
    with torch.no_grad():
        ev = policy.evaluate(obs, static, act)
    lp = torch.gather(act["logprob"], 1, ev["idx"])
    assert torch.allclose(ev["logprob"][ev["valid"]], lp[ev["valid"]], atol=1e-4)
    assert (ev["entropy"][ev["valid"]] > 0).all()


def test_entropy_bonus_does_not_favour_types_with_big_sub_heads():
    # Type head's bonus gradient must equal that of H(type) alone, whatever the sub-heads look like.
    from swarmfront_rl.model import UnitPolicy
    lp_type = torch.log_softmax(torch.randn(5, 7), -1).requires_grad_(True)
    subs = [torch.log_softmax(torch.randn(5, n), -1) for n in (2048, 8, 4)]
    reg = UnitPolicy._entropy_reg(lp_type, *subs).sum()
    (g_reg,) = torch.autograd.grad(reg, lp_type)
    h = -(lp_type.exp() * lp_type).sum()
    (g_h,) = torch.autograd.grad(h, lp_type)
    assert torch.allclose(g_reg, g_h, atol=1e-6)
    exact = UnitPolicy._entropy(lp_type, *subs).sum()       # the coupled version does depend on them
    (g_exact,) = torch.autograd.grad(exact, lp_type)
    assert not torch.allclose(g_exact, g_h, atol=1e-3)


def test_gae_by_hand():
    # one slot, 3 steps, dies at t=1: no bootstrap across the death; t=2 is not an agent
    r = torch.tensor([1.0, 2.0, 5.0]).view(3, 1, 1)
    d = torch.tensor([False, True, False]).view(3, 1, 1)
    v = torch.tensor([0.5, 0.25, 9.0]).view(3, 1, 1)
    valid = torch.tensor([True, True, False]).view(3, 1, 1)
    adv, ret = compute_gae(r, d, v, valid, torch.tensor([[7.0]]), gamma=0.9, lam=0.5)
    a1 = 2.0 - 0.25                                    # terminal
    a0 = (1.0 + 0.9 * 0.25 - 0.5) + 0.9 * 0.5 * a1
    assert torch.allclose(adv.flatten(), torch.tensor([a0, a1, 0.0]))
    assert torch.allclose(ret.flatten()[:2], torch.tensor([a0 + 0.5, a1 + 0.25]))


def test_one_ppo_update_runs(setup):
    env, policy = setup
    ro = Rollout()
    static = static_tensor(env)
    for _ in range(6):
        obs = obs_to_cpu(env.obs)
        act = policy.act(obs, static)
        step_env(env, act)
        ro.add(obs, static, act, env.reward, env.done)
    last_value = policy.act(obs_to_cpu(env.obs), static)["value"]
    before = [p.detach().clone() for p in policy.parameters()]
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    policy.train()
    st = ppo_update(policy, opt, ro, last_value, PPOConfig(epochs=1, minibatch_steps=3), torch.device("cpu"))
    policy.eval()
    assert all(np.isfinite(v) for v in st.values())
    assert st["samples"] == int(torch.stack(ro.valid).sum())             # every live agent of both sides
    assert any(not torch.equal(b, p) for b, p in zip(before, policy.parameters()))
