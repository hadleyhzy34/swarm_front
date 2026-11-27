"""Per-agent aim shaping for the body env (docs/01_milestones/03_EMBODIED_AGENTS.md E4, ADR 0013).

Potential-based shaping (Ng, Harada & Russell 1999): the agent gets  w * (gamma * phi(s') - phi(s))  each step, with

    phi(s) = exp(-err / scale),   err = angle between its weapon direction and the nearest-in-angle enemy it sees

(0 when it sees no enemy, and after death). Turning the weapon onto an enemy pays, turning away costs the same, so
the shaping adds a dense signal for aiming without changing which policy is optimal: kills, deaths and the survival
bonus still decide what is best. Computed from the agent's own observation only (its seen-unit tokens and body state).
"""
from __future__ import annotations

import torch

TORSO = (1.25, 0.75, 0.2)   # m above ground of the torso centre: stand, crouch, prone (rifleman)
MUZZLE_BELOW_EYE = 0.1      # m


def aim_error(ob: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: smallest angle (rad) between the weapon direction and a seen enemy unit, and whether one is seen."""
    e, m, me = ob["ent"], ob["ent_mask"], ob["self"]
    fx, fy, dist, dz = e[..., 0] * 40.0, e[..., 1] * 40.0, e[..., 2] * 40.0, e[..., 3] * 3.0
    torso = e[..., 6] * TORSO[0] + e[..., 7] * TORSO[1] + e[..., 8] * TORSO[2]
    muzzle = me[:, 0:1] * 1.5 - MUZZLE_BELOW_EYE                                  # above own ground
    tz = dz + torso - muzzle
    t = torch.stack([fx, fy, tz], -1)
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    yaw, pitch = me[:, 7] * 1.0472, me[:, 8] * 0.2618                              # weapon, body frame
    w = torch.stack([torch.cos(pitch) * torch.cos(yaw), torch.cos(pitch) * torch.sin(yaw), torch.sin(pitch)], -1)
    err = torch.acos((t * w[:, None]).sum(-1).clamp(-1.0, 1.0))
    enemy = m & (e[..., 9] > 0.5) & (e[..., 10] < 0.5) & (dist > 0.1)
    err = torch.where(enemy, err, torch.full_like(err, torch.pi))
    best = err.min(-1).values
    return best, enemy.any(-1)


def aim_potential(ob: dict, scale: float = 0.25) -> torch.Tensor:
    err, seen = aim_error(ob)
    return torch.where(seen & ob["agent"], torch.exp(-err / scale), torch.zeros_like(err))
