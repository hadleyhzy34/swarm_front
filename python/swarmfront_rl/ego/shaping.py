"""Per-agent aim shaping for the body env (docs/01_milestones/03_EMBODIED_AGENTS.md E4, ADR 0013).

Potential-based shaping (Ng, Harada & Russell 1999): the agent gets  w * (gamma * phi(s') - phi(s))  each step, with

    phi(s) = exp(-err / scale),   err = angle between its weapon direction and the nearest-in-angle enemy it sees

(0 when it sees no enemy, and after death). Turning the weapon onto an enemy pays, turning away costs the same, so
the shaping adds a dense signal for aiming without changing which policy is optimal: kills, deaths and the survival
bonus still decide what is best. Computed from the agent's own observation only (its seen-unit tokens and body state).

task_aim_potential (user decision 2026-11-28, mixed tasks): the angle is to the agent's *task* target instead: for
KILL_AT the flagged target (its seen token if in sight, else the bearing of the task's place, which follows the
target); for ENGAGE_FROM the nearest-in-angle seen enemy, only while inside the area; 0 for other verbs. When a task
ends (e.g. the target is killed and the agent switches to SURVIVE) the potential drops to 0, the usual terminal
convention: it costs at most w (0.1) against the task's +1.
"""
from __future__ import annotations

import torch

TORSO = (1.25, 0.75, 0.2)   # m above ground of the torso centre: stand, crouch, prone (rifleman)
MUZZLE_BELOW_EYE = 0.1      # m


def aim_error(ob: dict, sel: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: smallest angle (rad) between the weapon direction and a seen enemy unit, and whether one is seen.
    sel [N, K] bool (optional): consider only these seen units (e.g. the task's target token)."""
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
    if sel is not None:
        enemy = enemy & sel
    err = torch.where(enemy, err, torch.full_like(err, torch.pi))
    best = err.min(-1).values
    return best, enemy.any(-1)


def aim_potential(ob: dict, scale: float = 0.25) -> torch.Tensor:
    err, seen = aim_error(ob)
    return torch.where(seen & ob["agent"], torch.exp(-err / scale), torch.zeros_like(err))


def task_aim_error(ob: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per row: angle (rad) from the weapon to the task's target, whether there is one (KILL_AT always; ENGAGE_FROM
    inside the area with an enemy in sight), and whether a KILL_AT target is in sight."""
    from .obs import VERBS
    verb, task = ob["task_verb"], ob["task"]
    yaw = ob["self"][:, 7] * 1.0472
    kill = ob["agent"] & (verb == VERBS.index("kill_at"))
    engage = ob["agent"] & (verb == VERBS.index("engage_from")) & (task[:, 5] > 0.5)      # inside the area
    err_t, seen_t = aim_error(ob, ob["ent_target"] > 0.5)                                 # the target, if in sight
    bearing = torch.atan2(task[:, 1], task[:, 0])                                         # the task place (target)
    err_place = torch.remainder(bearing - yaw + torch.pi, 2 * torch.pi).sub(torch.pi).abs()
    err_kill = torch.where(seen_t, err_t, err_place)
    err_eng, seen_e = aim_error(ob)
    err = torch.where(kill, err_kill, err_eng)
    return err, kill | (engage & seen_e), kill & seen_t


def task_aim_potential(ob: dict, scale: float = 0.25) -> torch.Tensor:
    """phi = exp(-err / scale) with err the angle from the weapon to the agent's task target (see the module doc)."""
    err, has, _ = task_aim_error(ob)
    return torch.where(has, torch.exp(-err / scale), torch.zeros_like(err))
