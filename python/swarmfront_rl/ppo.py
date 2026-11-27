"""PPO for the self-play battle (docs/01_milestones/02_AI_AGENTS.md, VD3).

Every agent of both sides decides every env step (decision_interval = step_ticks), so each agent slot is an ordinary
per-step trajectory: obs_t → action_t → reward_t, done_t. Both sides use the same policy and both sides' samples train
it. Storage is in slot space [T, 2, S]; the update re-encodes minibatches of stored steps (batch item = one side of
one step).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import UnitPolicy, gather_slots

ACTION_KEYS = ("type", "move_cell", "target", "stance")


@dataclass
class PPOConfig:
    gamma: float = 0.99          # per env step (0.25 s): ~25 s horizon
    lam: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    lr: float = 3e-4
    epochs: int = 3
    minibatch_steps: int = 16    # env steps per minibatch (x2 sides as batch items)
    max_grad_norm: float = 0.5


def obs_to_cpu(obs_np: dict) -> dict:
    """Copy BattleEnv.obs views into CPU tensors (masks as bool)."""
    out = {k: torch.from_numpy(np.array(v)) for k, v in obs_np.items()}
    for k in ("agent", "needs_decision", "agent_reset", "action_mask"):
        out[k] = out[k].bool()
    return out


class Rollout:
    """T steps of one battle env, both sides. Per-slot arrays [T, 2, S]."""

    def __init__(self):
        self.obs: list[dict] = []
        self.static: list[torch.Tensor] = []
        self.actions: list[dict] = []
        self.logprob, self.value, self.reward, self.done, self.valid = [], [], [], [], []

    def add(self, obs_cpu: dict, static_cpu: torch.Tensor, act: dict, reward: np.ndarray, done: np.ndarray) -> None:
        self.obs.append(obs_cpu)
        self.static.append(static_cpu)
        self.actions.append({k: act[k].cpu() for k in ACTION_KEYS})
        self.logprob.append(act["logprob"].float().cpu())
        self.value.append(act["value"].float().cpu())
        self.reward.append(torch.from_numpy(np.array(reward, dtype=np.float32)))
        self.done.append(torch.from_numpy(np.array(done)).bool())
        self.valid.append(obs_cpu["agent"] & obs_cpu["needs_decision"])

    def __len__(self) -> int:
        return len(self.obs)


def compute_gae(reward: torch.Tensor, done: torch.Tensor, value: torch.Tensor, valid: torch.Tensor,
                last_value: torch.Tensor, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """All [T, 2, S] except last_value [2, S]. Advantages are zero on rows that are not agents."""
    T = reward.shape[0]
    adv = torch.zeros_like(reward)
    last = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        next_v = last_value if t == T - 1 else value[t + 1]
        nonterminal = (~done[t]).float()
        delta = reward[t] + gamma * next_v * nonterminal - value[t]
        last = (delta + gamma * lam * nonterminal * last) * valid[t].float()
        adv[t] = last
    return adv, adv + value


def stack_steps(steps: list[dict]) -> dict:
    """List of per-step obs dicts [2, S, ...] -> one batch [2*len, S, ...]."""
    return {k: torch.cat([s[k] for s in steps], dim=0) for k in steps[0]}


def ppo_update(policy: UnitPolicy, opt: torch.optim.Optimizer, ro: Rollout, last_value: torch.Tensor,
               cfg: PPOConfig, device: torch.device) -> dict:
    reward, done = torch.stack(ro.reward), torch.stack(ro.done)
    value, valid = torch.stack(ro.value), torch.stack(ro.valid)
    old_logp = torch.stack(ro.logprob)
    adv, ret = compute_gae(reward, done, value, valid, last_value, cfg.gamma, cfg.lam)

    T = len(ro)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "entropy_reg": 0.0, "approx_kl": 0.0,
             "clip_frac": 0.0}
    n_updates = 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(T)
        for start in range(0, T, cfg.minibatch_steps):
            steps = perm[start:start + cfg.minibatch_steps].tolist()
            obs = {k: v.to(device) for k, v in stack_steps([ro.obs[t] for t in steps]).items()}
            static = torch.cat([ro.static[t].unsqueeze(0).expand(2, -1, -1, -1) for t in steps]).to(device)
            acts = {k: torch.cat([ro.actions[t][k] for t in steps]).to(device) for k in ACTION_KEYS}
            flat = lambda x: torch.cat([x[t] for t in steps]).to(device)  # noqa: E731  [2*mb, S]
            out = policy.evaluate(obs, static, acts)
            idx = out["idx"]
            m = gather_slots(flat(valid).float(), idx) * out["valid"].float()
            n = m.sum().clamp(min=1.0)
            a = gather_slots(flat(adv), idx)
            r = gather_slots(flat(ret), idx)
            lp_old = gather_slots(flat(old_logp), idx)
            mean = (a * m).sum() / n
            std = (((a - mean) ** 2 * m).sum() / n).sqrt().clamp(min=1e-6)
            a = (a - mean) / std

            ratio = (out["logprob"] - lp_old).exp()
            pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
            policy_loss = (pg * m).sum() / n
            value_loss = (((out["value"] - r) ** 2) * m).sum() / n
            entropy = (out["entropy"] * m).sum() / n          # exact joint entropy (logged)
            entropy_reg = (out["entropy_reg"] * m).sum() / n  # decoupled bonus (model.py docstring)
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            opt.step()

            with torch.no_grad():
                log_ratio = out["logprob"] - lp_old
                stats["approx_kl"] += float((((ratio - 1) - log_ratio) * m).sum() / n)
                stats["clip_frac"] += float((((ratio - 1).abs() > cfg.clip).float() * m).sum() / n)
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy.item()
            stats["entropy_reg"] += entropy_reg.item()
            n_updates += 1
    out_stats = {k: v / max(1, n_updates) for k, v in stats.items()}
    vm = valid.float()
    out_stats["mean_adv_abs"] = float((adv.abs() * vm).sum() / vm.sum().clamp(min=1))
    out_stats["mean_return"] = float((ret * vm).sum() / vm.sum().clamp(min=1))
    out_stats["samples"] = int(vm.sum())
    return out_stats
