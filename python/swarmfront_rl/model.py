"""Shared unit policy + value on top of the observation encoder (docs/01_milestones/02_AI_AGENTS.md, VD3).

Action of one agent (factorised; sub-heads only count when the type uses them):
    type      Categorical over 7 ActionTypes, masked by action_mask
    move_cell Categorical over 2048 crop cells        (used by Move, AttackMove)
    target    pointer over the agent's 8 enemy slots  (used by AttackUnit), masked by enemy_present
    stance    Categorical over 4 StanceModes          (used by SetStance)

log pi(a) = log p(type) + [type uses cell] log p(cell) + [AttackUnit] log p(target) + [SetStance] log p(stance)
entropy   = H(type) + sum_t p(t) H(sub-head of t)       (exact for this factorisation; logged)
entropy_reg = H(type) + sum_heads H(head) / log(size)   (the bonus in the loss)

The bonus is decoupled on purpose. With the exact entropy, choosing Move earns p(Move) * H(cell) (up to log 2048 =
7.6), so the entropy gradient alone pushes the type head towards Move / AttackMove, by about 35x the per-step reward
at coefficient 0.01. Seen in the first VD3 run (2026-11-17): Move + AttackMove went from 40% to 93% of choices while
the cell head stayed uniform, i.e. a random walk. In entropy_reg the type head only sees H(type), and each sub-head
is regularised on its own, normalised to [0, 1].

Value: V(agent) from its embedding and the mean embedding of its side (a decentralised critic; the privileged
critic of §4.2 comes later).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .encoder import EncoderConfig, Geometry, ObservationEncoder

# ActionType ids (core/include/sf/obs.h; swarmfront.ACTION_TYPES)
KEEP, MOVE, ATTACK_MOVE, ATTACK_UNIT, HOLD, STOP, SET_STANCE = range(7)
NEG = -1e9  # masked logit (finite, so fully-masked rows stay NaN-free)


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.masked_fill(~mask, NEG), dim=-1)


def entropy_from_logp(logp: torch.Tensor) -> torch.Tensor:
    p = logp.exp()
    return -(p * logp.clamp(min=-30.0)).sum(-1)


def scatter_rows(rows: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor, slots: int) -> torch.Tensor:
    """Packed per-agent values [B, A] -> per-slot [B, slots] (padding rows write 0 to non-agent slots)."""
    out = torch.zeros(idx.shape[0], slots, dtype=rows.dtype, device=rows.device)
    return out.scatter(1, idx, rows * valid.to(rows.dtype))


def gather_slots(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Per-slot [B, slots] -> packed [B, A]."""
    return torch.gather(x, 1, idx)


@dataclass
class PolicyConfig:
    encoder: EncoderConfig = None  # type: ignore[assignment]
    hidden: int = 256

    def __post_init__(self):
        if self.encoder is None:
            self.encoder = EncoderConfig()


class UnitPolicy(nn.Module):
    def __init__(self, layout: dict, geo: Geometry, cfg: PolicyConfig = PolicyConfig()):
        super().__init__()
        self.layout, self.cfg = layout, cfg
        d, h = cfg.encoder.d_model, cfg.hidden
        self.encoder = ObservationEncoder(layout, geo, cfg.encoder)
        self.type_head = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, layout["action_types"]))
        self.cell_head = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, layout["move_cells"]))
        self.target_q = nn.Linear(d, d)
        self.target_k = nn.Linear(d, d)
        self.stance_head = nn.Linear(d, layout["stance_choices"])
        self.value_head = nn.Sequential(nn.Linear(2 * d, h), nn.GELU(), nn.Linear(h, 1))
        # Start close to uniform over valid actions: small output layers.
        for head in (self.type_head[-1], self.cell_head[-1], self.stance_head):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def _heads(self, obs: dict, static: torch.Tensor):
        enc = self.encoder(obs, static)
        emb, idx, valid = enc["emb"], enc["idx"], enc["valid"]
        mask = torch.gather(obs["action_mask"], 1, idx.unsqueeze(-1).expand(-1, -1, obs["action_mask"].shape[-1]))
        lp_type = masked_log_softmax(self.type_head(emb), mask)
        lp_cell = torch.log_softmax(self.cell_head(emb), -1)
        q = self.target_q(emb).unsqueeze(2)                                      # [B, A, 1, D]
        k = self.target_k(enc["enemy_keys"])                                     # [B, A, K, D]
        t_logits = (q * k).sum(-1) / k.shape[-1] ** 0.5
        lp_target = masked_log_softmax(t_logits, enc["enemy_present"])
        lp_stance = torch.log_softmax(self.stance_head(emb), -1)
        n = valid.to(emb.dtype).sum(1, keepdim=True).clamp(min=1.0)
        side = (emb * valid.unsqueeze(-1)).sum(1, keepdim=True) / n.unsqueeze(-1)  # [B, 1, D]
        value = self.value_head(torch.cat([emb, side.expand_as(emb)], -1)).squeeze(-1)
        return enc, lp_type, lp_cell, lp_target, lp_stance, value

    @staticmethod
    def _logprob(lp_type, lp_cell, lp_target, lp_stance, a_type, a_cell, a_target, a_stance):
        def pick(lp, a):
            return torch.gather(lp, -1, a.long().unsqueeze(-1)).squeeze(-1)
        uses_cell = (a_type == MOVE) | (a_type == ATTACK_MOVE)
        lp = pick(lp_type, a_type)
        lp = lp + torch.where(uses_cell, pick(lp_cell, a_cell), torch.zeros_like(lp))
        lp = lp + torch.where(a_type == ATTACK_UNIT, pick(lp_target, a_target), torch.zeros_like(lp))
        lp = lp + torch.where(a_type == SET_STANCE, pick(lp_stance, a_stance), torch.zeros_like(lp))
        return lp

    @staticmethod
    def _entropy(lp_type, lp_cell, lp_target, lp_stance):
        p = lp_type.exp()
        return (entropy_from_logp(lp_type)
                + (p[..., MOVE] + p[..., ATTACK_MOVE]) * entropy_from_logp(lp_cell)
                + p[..., ATTACK_UNIT] * entropy_from_logp(lp_target)
                + p[..., SET_STANCE] * entropy_from_logp(lp_stance))

    @staticmethod
    def _entropy_reg(lp_type, lp_cell, lp_target, lp_stance):
        def norm(lp):
            return entropy_from_logp(lp) / max(1e-6, float(torch.log(torch.tensor(float(lp.shape[-1])))))
        return entropy_from_logp(lp_type) + norm(lp_cell) + norm(lp_target) + norm(lp_stance)

    @torch.no_grad()
    def act(self, obs: dict, static: torch.Tensor, deterministic: bool = False) -> dict:
        """Sample actions for every agent. Returns per-slot [B, S] int32 actions (ready for env.step after .cpu()),
        per-slot logprob / value, and the packed idx / valid."""
        enc, lp_type, lp_cell, lp_target, lp_stance, value = self._heads(obs, static)
        def draw(lp):
            if deterministic:
                return lp.argmax(-1)
            return torch.distributions.Categorical(logits=lp).sample()
        a_type, a_cell, a_target, a_stance = draw(lp_type), draw(lp_cell), draw(lp_target), draw(lp_stance)
        logp = self._logprob(lp_type, lp_cell, lp_target, lp_stance, a_type, a_cell, a_target, a_stance)
        idx, valid = enc["idx"], enc["valid"]
        S = obs["agent"].shape[1]
        out = {k: scatter_rows(v.to(torch.int32), idx, valid, S)
               for k, v in (("type", a_type), ("move_cell", a_cell), ("target", a_target), ("stance", a_stance))}
        out["logprob"] = scatter_rows(logp, idx, valid, S)
        out["value"] = scatter_rows(value, idx, valid, S)
        out["idx"], out["valid"] = idx, valid
        return out

    def evaluate(self, obs: dict, static: torch.Tensor, actions: dict) -> dict:
        """Log-prob, entropy and value of given per-slot actions [B, S] (PPO update). Packed [B, A] outputs."""
        enc, lp_type, lp_cell, lp_target, lp_stance, value = self._heads(obs, static)
        idx = enc["idx"]
        a = {k: gather_slots(actions[k], idx) for k in ("type", "move_cell", "target", "stance")}
        logp = self._logprob(lp_type, lp_cell, lp_target, lp_stance, a["type"], a["move_cell"], a["target"], a["stance"])
        ent = self._entropy(lp_type, lp_cell, lp_target, lp_stance)
        reg = self._entropy_reg(lp_type, lp_cell, lp_target, lp_stance)
        return {"logprob": logp, "entropy": ent, "entropy_reg": reg, "value": value, "idx": idx,
                "valid": enc["valid"]}


def make_policy(layout: dict, obs_config, cfg: PolicyConfig | None = None) -> UnitPolicy:
    return UnitPolicy(layout, Geometry.from_env(layout, obs_config), cfg or PolicyConfig())
