"""Guided aim exploration for the first-person policy (M3 E6, run px2; user decision 2026-11-29: "A + B").

Training only. For an ATTACK_AREA agent, an engagement opportunity starts when a seen enemy inside its task area is in
the hip view and in weapon range. With probability eps (decayed by the trainer) a scripted controller then takes over
that agent until the opportunity ends (no area enemy seen any more) or `max_steps` pass. With `rearm` > 0 a continuing
opportunity gives another chance every `rearm` steps after a declined chance or a finished segment (px5). The script acts in the policy's
own action space (crosshair actions), from what the agent sees (its sight list), nothing privileged:
    body: stay in the current stationary mode (walk / run -> stand, crawl -> prone)
    turn / look pitch: onto the target's chest, inverting the a * |a| curve (a dead-beat step, at most the full rate)
    arm: aim (raise the sights) until settled, trigger once the crosshair is within the target's half-width and the
         weapon has been held still `settle_s` (dispersion settles with a 0.4 s time constant in World::fire_aimed;
         at 1.2 s 8.4% of the script's shots hit vs 5.9% at 0.4 s on px1 maps: the rifle's 1.8 deg spread limits it)

How the trainer learns from scripted steps (ppo.py):
    A (credit): no PPO policy loss on them (the script, not the policy, chose the action), but they stay in the value
      targets and GAE runs through them with lambda = 1, so the policy's steps before an engagement get its outcome.
    B (imitation): a copy loss on the steps of segments that ended in a hit or kill inside the area (a positive
      ATTACK_AREA reward): cross-entropy on the arm and body choices, squared error on the turn and pitch means.
At eval and in play the script is off; nothing fires for the agent there (exception to "nothing auto-fires" for
training only, M3 E6).
"""
from __future__ import annotations

import math

import torch

from .actions import ARM_AIM, ARM_NOTHING, ARM_TRIGGER, STATIONARY_OF_MODE, _timers, mode_moves
from .obs import VERBS

TURN_RATE = 9.0             # rad/s, infantry default (unit_loader.cpp)
LOOK_PITCH_RATE = 1.5       # rad/s (BodyEnvConfig.look_pitch_rate)
MAX_AIM_PITCH = 0.2618
STANCE_HEIGHT = (1.0, 0.62, 0.3)


def area_targets(ob: dict, unit_height: float = 1.7, area: bool = True):
    """Per row: (yaw err, pitch err [rad], distance [m], has an area enemy) to the seen enemy inside the task area
    nearest to the crosshair (area=False: any seen enemy). Agent frame: yaw + = left; pitch + = up."""
    e, m, t = ob["ent"], ob["ent_mask"], ob["task"]
    fx, fy = e[..., 0] * 40.0, e[..., 1] * 40.0
    inside = m & (e[..., 9] > 0.5) & (e[..., 10] < 0.5)
    if area:
        cx, cy, r = t[:, 0:1], t[:, 1:2], t[:, 3:4] * 10.0
        inside = inside & ((fx - cx) ** 2 + (fy - cy) ** 2 <= r ** 2)
    me = ob["self"]
    eye = me[:, 0:1] * 1.5 - 0.1                                    # muzzle camera over own ground (view.py)
    hgt = unit_height * torch.tensor(STANCE_HEIGHT, device=e.device)[e[..., 6:9].argmax(-1)]
    dist = torch.sqrt(fx ** 2 + fy ** 2).clamp_min(0.1)
    yaw = torch.atan2(fy, fx)
    pitch = torch.atan2(e[..., 3] * 3.0 + 0.6 * hgt - eye, dist) - me[:, 8:9] * MAX_AIM_PITCH
    tot = torch.sqrt(yaw ** 2 + pitch ** 2).masked_fill(~inside, 1e9)
    j = tot.argmin(-1, keepdim=True)
    return yaw.gather(1, j)[:, 0], pitch.gather(1, j)[:, 0], dist.gather(1, j)[:, 0], inside.any(-1)


HIP_HALF = (math.radians(60), math.radians(30))     # view half-angles (render.ViewConfig): hip, sights up
ADS_HALF = (math.radians(20), math.radians(10))
AIM_SCALE = math.radians(10)                        # aim_labels: offsets in units of 10 deg, clamped at +-6


def aim_labels(ob: dict) -> torch.Tensor:
    """Point-at-target side task (user decision 2026-11-29, px6; training only): per row [4] = (yaw offset, pitch
    offset of the seen enemy nearest the crosshair, in units of 10 deg and clamped at +-60 deg; that enemy is inside
    the current view (hip 120 x 60 deg, sights up 40 x 20); the crosshair is on it (within its half-width)). Labels
    come from the sight list, i.e. the units the view draws; the actor never reads them."""
    ye, pe, dist, has = area_targets(ob, area=False)
    up = ob["arm"][:, 1] > 0.5
    hh = torch.where(up, ADS_HALF[0], HIP_HALF[0])
    hv = torch.where(up, ADS_HALF[1], HIP_HALF[1])
    vis = has & (ye.abs() < hh) & (pe.abs() < hv)
    half = torch.atan(0.3 / dist).clamp(math.radians(0.3), math.radians(1.0))
    on = vis & (torch.sqrt(ye ** 2 + pe ** 2) < half)
    lim = 6.0
    return torch.stack([(ye / AIM_SCALE).clamp(-lim, lim) * vis, (pe / AIM_SCALE).clamp(-lim, lim) * vis,
                        vis.float(), on.float()], -1)


def aim_aux_loss(pred: torch.Tensor, lbl: torch.Tensor) -> torch.Tensor:
    """[N, 4] head output vs aim_labels -> per-row loss [N]: smooth L1 on the offsets (rows with a target in view),
    binary cross-entropy on "in view" and on "lined up" (the latter where in view)."""
    vis = lbl[:, 2]
    reg = torch.nn.functional.smooth_l1_loss(pred[:, :2], lbl[:, :2], reduction="none", beta=0.1).sum(-1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    return (vis * reg + bce(pred[:, 2], vis, reduction="none")
            + vis * bce(pred[:, 3], lbl[:, 3], reduction="none"))


def _rate(err: torch.Tensor, max_step, deadband: float = 0.0) -> torch.Tensor:
    """Action value a whose a * |a| * max_step turns by err (clipped to the full rate); 0 inside the deadband."""
    a = torch.sign(err) * torch.sqrt((err.abs() / max_step).clamp(max=1.0))
    return torch.where(err.abs() < deadband, torch.zeros_like(a), a)


class AimGuide:
    def __init__(self, rows: int, device, dt: float = 0.1, max_steps: int = 40, weapon_range: float = 34.0,
                 settle_s: float = 1.2, verbs: tuple = ("attack_area",), seed: int = 0, rearm: int = 0,
                 ads_turn_scale: float = 1.0):
        self.on = torch.zeros(rows, dtype=torch.bool, device=device)     # scripted this step
        self.opp_prev = torch.zeros_like(self.on)
        self.steps = torch.zeros(rows, dtype=torch.long, device=device)
        self.since = torch.zeros(rows, dtype=torch.long, device=device)  # steps since the last chance or segment end
        self.rearm = rearm      # > 0: a continuing opportunity gives a new chance every `rearm` steps (px5 measurement:
                                # px4's policy keeps area enemies in view ~100 steps, so new opportunities were 15x rarer)
        self.verbs = [VERBS.index(v) for v in verbs]
        self.dt, self.max_steps, self.range, self.settle = dt, max_steps, weapon_range, settle_s
        self.ads_turn_scale = ads_turn_scale    # the env's turn / pitch rate factor with the sights up (px6)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def reset_rows(self, rows: torch.Tensor) -> None:
        """Rows that ended (death, episode end): no segment carries over."""
        self.on &= ~rows
        self.opp_prev &= ~rows
        self.steps.masked_fill_(rows, 0)
        self.since.masked_fill_(rows, 0)

    def __call__(self, ob: dict, cont: torch.Tensor, disc: torch.Tensor, eps: float):
        """Policy actions -> (actions with the scripted rows replaced, scripted mask [R])."""
        task_ok = ob["agent"] & torch.isin(ob["task_verb"], torch.tensor(self.verbs, device=disc.device))
        ye, pe, dist, has = area_targets(ob)
        opp = task_ok & has & (ye.abs() < math.radians(60)) & (pe.abs() < math.radians(30)) & (dist <= self.range)
        chance = opp & ~self.on & (~self.opp_prev | ((self.since >= self.rearm) if self.rearm > 0 else False))
        if eps > 0:
            start = chance & (torch.rand(chance.shape, generator=self.gen, device=chance.device) < eps)
        else:
            start = chance & False
        self.on = (self.on & task_ok & has & (self.steps < self.max_steps)) | start
        self.since = torch.where(chance | self.on | ~opp, torch.zeros_like(self.since), self.since + 1)
        self.steps = torch.where(self.on, self.steps + 1, torch.zeros_like(self.steps))
        self.opp_prev = opp
        on = self.on
        if not bool(on.any()):
            return cont, disc, on
        mode = ob["mode"].argmax(-1)
        changing, can_fire = _timers(ob["self"])
        body = torch.tensor(STATIONARY_OF_MODE, device=mode.device)[mode]   # crouch walk -> crouch
        body = torch.where(changing, mode, body)                    # held while changing stance (actions.sample)
        sights = ob["arm"][:, 1] > 0.5
        still_s = ob["self"][:, 9] * 2.0
        half = torch.atan(0.3 / dist).clamp(math.radians(0.3), math.radians(1.0))
        err = torch.sqrt(ye ** 2 + pe ** 2)
        fire = sights & can_fire & (still_s >= self.settle) & (err < half)
        arm = torch.where(fire, torch.full_like(mode, ARM_TRIGGER), torch.full_like(mode, ARM_AIM))
        arm = torch.where(mode_moves(body), torch.full_like(mode, ARM_NOTHING), arm)   # still changing out of a move
        c = cont.clone()
        c[:, 0:2] = 0.0
        fine = torch.where(sights, self.ads_turn_scale, 1.0)
        c[:, 2] = _rate(ye, TURN_RATE * self.dt * fine)
        c[:, 4] = _rate(pe, LOOK_PITCH_RATE * self.dt * fine, math.radians(0.2))
        d = disc.clone()
        d[:, 0], d[:, 1] = arm.to(d.dtype), body.to(d.dtype)
        return torch.where(on[:, None], c, cont), torch.where(on[:, None], d, disc), on


def imitate_mask(scripted: torch.Tensor, reward: torch.Tensor, valid: torch.Tensor, hit: float = 0.05) -> torch.Tensor:
    """[T, R] scripted steps -> the ones to imitate (B): steps of a scripted segment (a contiguous run of scripted
    steps of a row within the rollout) that contains a step with reward >= hit (a hit or kill inside the area)."""
    T = scripted.shape[0]
    seg = torch.zeros_like(scripted, dtype=torch.long)
    sid = torch.zeros(scripted.shape[1], dtype=torch.long, device=scripted.device)
    for t in range(T):                                              # segment ids: a new id at each segment start
        prev = scripted[t - 1] & valid[t - 1] if t > 0 else torch.zeros_like(scripted[0])
        sid = sid + (scripted[t] & ~prev).long()
        seg[t] = torch.where(scripted[t], sid, torch.zeros_like(sid))
    good = scripted & (reward >= hit)
    R = scripted.shape[1]
    K = int(seg.max()) + 1
    flag = torch.zeros(R, K, dtype=torch.bool, device=scripted.device)
    cols = torch.arange(R, device=scripted.device)[None, :].expand(T, R)
    flag[cols[good], seg[good]] = True
    return scripted & flag[cols, seg]
