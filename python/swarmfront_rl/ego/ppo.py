"""Recurrent PPO for ego-centric body control (docs/01_milestones/03_EMBODIED_AGENTS.md E3).

A rollout is T control steps of one BodyEnv, both sides, stored per row (row = side * S + slot). Every row is an
ordinary per-agent trajectory with its own reward (ADR 0013). The GRU state of a row is kept while the row stays a
live agent and zeroed otherwise (death, episode reset), so a minibatch of rows replays the whole T-step sequence
from the stored start state h0 with the same resets.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .obs import MAP_C, UNIT_C, CRITIC_GEO, CropGeometry, critic_maps, crop_maps
from .policy import ActorCritic, free_masks

OB_KEYS = ("self", "ent", "ent_type", "ent_mask", "pose")
TASK_KEYS = ("task_verb", "task", "embod", "self_rel", "type")   # task / embodiment streams (FusionPolicy, ADR 0015)


def ob_keys(ob: dict) -> tuple:
    """The observation entries a rollout stores: the perception and body ones, plus task and embodiment if built."""
    return OB_KEYS + tuple(k for k in TASK_KEYS if k in ob)


@dataclass
class PPOConfig:
    gamma: float = 0.99          # per control step (0.1 s): ~10 s horizon
    lam: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    ent_coef_cont: float = 0.001
    ent_coef_disc: float = 0.01
    lr: float = 3e-4
    epochs: int = 3
    minibatch_rows: int = 96
    max_grad_norm: float = 0.5


@dataclass
class Rollout:
    h0: torch.Tensor                                   # [R, H] GRU state before step 0 (after resets)
    statics: list = field(default_factory=list)        # map tensors used in this rollout
    ob: dict = field(default_factory=dict)              # key -> [T] tensors (ob_keys of the first step)
    static_id: list = field(default_factory=list)      # [T] index into statics
    valid: list = field(default_factory=list)          # [T][R] bool: row is a live agent at step t
    cont: list = field(default_factory=list)
    disc: list = field(default_factory=list)
    logp: list = field(default_factory=list)
    value: list = field(default_factory=list)
    reward: list = field(default_factory=list)
    done: list = field(default_factory=list)

    def add(self, ob: dict, static_id: int, cont, disc, logp, value, reward, done) -> None:
        for k in ob_keys(ob):
            self.ob.setdefault(k, []).append(ob[k])
        self.static_id.append(static_id)
        self.valid.append(ob["agent"])
        self.cont.append(cont)
        self.disc.append(disc)
        self.logp.append(logp)
        self.value.append(value)
        self.reward.append(reward)
        self.done.append(done)

    def stacked(self) -> dict:
        out = {k: torch.stack(v) for k, v in self.ob.items()}
        for k in ("valid", "cont", "disc", "logp", "value", "reward", "done"):
            out[k] = torch.stack(getattr(self, k))
        return out


def compute_gae(reward, done, value, valid, last_value, gamma, lam):
    """[T, R] tensors (done/valid bool), last_value [R] -> advantages, returns. Zero where not an agent."""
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


def keep_mask(valid: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
    """[T, R] -> [T, R] float: keep the GRU state into step t (row was a live agent at t-1 and didn't end)."""
    keep = torch.zeros_like(valid, dtype=torch.float32)
    keep[1:] = (valid[:-1] & ~done[:-1]).float()
    keep[0] = 1.0  # h0 is stored after its resets
    return keep


def evaluate_rows(policy: ActorCritic, d: dict, rows: torch.Tensor, h0: torch.Tensor, statics: list,
                  world_wh, geo: CropGeometry):
    """Replay T steps for `rows`. Returns per [T, n] tensors: logp, value, entropy (cont, disc)."""
    T = d["valid"].shape[0]
    n = rows.numel()
    ob = {k: d[k][:, rows].reshape(T * n, *d[k].shape[2:]) for k in OB_KEYS + TASK_KEYS if k in d}
    crops = torch.empty(T * n, MAP_C, geo.rows, geo.cols, device=rows.device)
    sid = torch.tensor(d["static_id"], device=rows.device).repeat_interleave(n)
    for i, st in enumerate(statics):
        sel = (sid == i).nonzero().squeeze(-1)
        if sel.numel():
            crops[sel] = crop_maps(st, ob["pose"][sel], world_wh, geo)
    x = policy.encode(ob, crops).reshape(T, n, -1)
    keep = keep_mask(d["valid"][:, rows], d["done"][:, rows])
    h = h0[rows]
    outs = []
    for t in range(T):
        h = policy.gru(x[t], h * keep[t, :, None])
        outs.append(h)
    hs = torch.stack(outs).reshape(T * n, -1)
    priv = None
    if policy.critic == "priv":                                       # all-round map + all units, per step
        cg = CRITIC_GEO
        priv = torch.empty(T, n, MAP_C + UNIT_C, cg.rows, cg.cols, device=rows.device)
        for t in range(T):
            priv[t] = critic_maps(statics[d["static_id"][t]], d["pose"][t], d["self"][t], d["valid"][t], rows,
                                  world_wh, cg)
        priv = priv.reshape(T * n, *priv.shape[2:])
    mu, std, logits, v = policy.heads(hs, priv)
    cont = d["cont"][:, rows].reshape(T * n, -1)
    disc = d["disc"][:, rows].reshape(T * n, -1)
    free = free_masks(ob["self"])                                     # held heads, recomputed from the body state
    lp = policy.log_prob(mu, std, logits, cont, disc, free)
    ent_c, ent_d = policy.entropy(std, logits, free)
    shape = (T, n)
    return lp.reshape(shape), v.reshape(shape), ent_c.reshape(shape), ent_d.reshape(shape)


def ppo_update(policy: ActorCritic, opt, ro: Rollout, last_value: torch.Tensor, cfg: PPOConfig, world_wh,
               geo: CropGeometry) -> dict:
    d = ro.stacked()
    d["static_id"] = ro.static_id
    adv, ret = compute_gae(d["reward"], d["done"], d["value"], d["valid"], last_value, cfg.gamma, cfg.lam)
    vm = d["valid"].float()
    nv = vm.sum().clamp(min=1.0)
    mean = (adv * vm).sum() / nv
    std = (((adv - mean) ** 2 * vm).sum() / nv).sqrt().clamp(min=1e-6)
    adv_n = (adv - mean) / std
    rows_all = d["valid"].any(0).nonzero().squeeze(-1)          # rows that were agents at some step
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy_cont": 0.0, "entropy_disc": 0.0, "approx_kl": 0.0,
             "clip_frac": 0.0}
    n_up = 0
    for _ in range(cfg.epochs):
        perm = rows_all[torch.randperm(rows_all.numel(), device=rows_all.device)]
        for s in range(0, perm.numel(), cfg.minibatch_rows):
            rows = perm[s:s + cfg.minibatch_rows]
            lp, v, ec, ed = evaluate_rows(policy, d, rows, ro.h0, ro.statics, world_wh, geo)
            m = vm[:, rows]
            n = m.sum().clamp(min=1.0)
            a = adv_n[:, rows]
            ratio = (lp - d["logp"][:, rows]).exp()
            pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
            policy_loss = (pg * m).sum() / n
            value_loss = (((v - ret[:, rows]) ** 2) * m).sum() / n
            ent_c = (ec * m).sum() / n
            ent_d = (ed * m).sum() / n
            loss = policy_loss + cfg.value_coef * value_loss - cfg.ent_coef_cont * ent_c - cfg.ent_coef_disc * ent_d
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                lr_ = lp - d["logp"][:, rows]
                stats["approx_kl"] += float((((ratio - 1) - lr_) * m).sum() / n)
                stats["clip_frac"] += float((((ratio - 1).abs() > cfg.clip).float() * m).sum() / n)
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy_cont"] += ent_c.item()
            stats["entropy_disc"] += ent_d.item()
            n_up += 1
    out = {k: v / max(1, n_up) for k, v in stats.items()}
    out["mean_return"] = float((ret * vm).sum() / nv)
    # explained variance of the rollout values (1 = the critic predicts the returns, 0 = no better than their mean)
    rm = (ret * vm).sum() / nv
    var_r = (((ret - rm) ** 2) * vm).sum() / nv
    res = ret - d["value"]
    res_m = (res * vm).sum() / nv
    var_res = (((res - res_m) ** 2) * vm).sum() / nv
    out["explained_var"] = float(1.0 - var_res / var_r.clamp(min=1e-12))
    out["samples"] = int(vm.sum())
    return out
