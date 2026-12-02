"""Does the turn / pitch output follow the target's offset from the crosshair? (M3 E6, px5 / px6)

Per |error| bin, sights up vs down, on ATTACK_AREA agents with an area enemy in view, actions sampled as in training:
sign agreement of the mean action with the error, gain (the mean action's crosshair step / error; 1 = lands on it),
and the step jitter from the action noise (std of the sampled step), at the env's rates (incl. --ads-turn-scale).

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.diag_track runs/px5/ckpt_0200.pt
"""
from __future__ import annotations

import math
import sys

import numpy as np
import torch

from .eval_tasks import load
from .fusion import FusionPolicy
from .guide import LOOK_PITCH_RATE, TURN_RATE, area_targets
from .obs import VERBS, CropGeometry, build, static_tensor, to_torch
from .train import make_env, pick_device

DEG = 180.0 / math.pi
BINS = ((0, 1), (1, 2), (2, 5), (5, 10), (10, 30), (30, 60))


def step(a: torch.Tensor, full: float) -> torch.Tensor:
    """Action value -> crosshair step (deg) at `full` deg per step for |a| = 1 (the a * |a| curve)."""
    return a * a.abs() * full


def run(ckpt: str, dev, steps: int = 500) -> torch.Tensor:
    """[N, 7] per in-view ATTACK_AREA step: yaw err, pitch err (deg), turn mean, turn std, pitch mean, pitch std,
    sights up."""
    ck, a, pkw = load(ckpt, 256, "attack_area", dev)
    env, _ = make_env(a, 10_000)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    from .belief_policy import BeliefPolicy
    pol = (BeliefPolicy if a.arch == "belief" else FusionPolicy)(L["unit_types"], **pkw).to(dev)
    pol.load_state_dict(ck["policy"])
    pol.eval()
    env.reset(10_000)
    st = static_tensor(env, dev)
    h = pol.initial_state(R, dev)
    done = torch.zeros(R, dtype=torch.bool, device=dev)
    rec = []
    for _ in range(steps):
        ob = build(to_torch(env.obs, dev))
        h = h * (~done).float()[:, None]
        with torch.no_grad():
            cont, disc, _, _, h = pol.act_live(ob, st, h, (L["world_w"], L["world_h"]), CropGeometry(), greedy=False)
            idx = pol.last_idx
            mu = torch.zeros(R, 5, device=dev)
            sd = torch.zeros(R, 5, device=dev)
            mu[idx], sd[idx] = pol.last_dist[0].float(), pol.last_dist[1].float()
        ye, pe, _, has = area_targets(ob)
        k = (ob["agent"] & (ob["task_verb"] == VERBS.index("attack_area")) & has
             & (ye.abs() < math.radians(60)) & (pe.abs() < math.radians(30)))
        rec.append(torch.stack([ye[k] * DEG, pe[k] * DEG, mu[k, 2], sd[k, 2], mu[k, 4], sd[k, 4],
                                (ob["arm"][k, 1] > 0.5).float()], -1).cpu())
        env.step(np.ascontiguousarray(cont.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                 np.ascontiguousarray(pol.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3).astype(np.int32)))
        done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(dev)
    return torch.cat(rec), getattr(a, "ads_turn_scale", 1.0)


def main() -> None:
    dev = pick_device("auto")
    dt = 0.1
    for ckpt in sys.argv[1:]:
        x, fine = run(ckpt, dev)
        print(f"== {ckpt}: {len(x)} in-view samples, sights-up rate factor {fine:.3f}")
        for name, e, m, s, full in (("yaw", x[:, 0], x[:, 2], x[:, 3], TURN_RATE * dt * DEG),
                                    ("pitch", x[:, 1], x[:, 4], x[:, 5], LOOK_PITCH_RATE * dt * DEG)):
            for up in (0, 1):
                f = full * (fine if up else 1.0)
                print(f"  {name} sights {'up  ' if up else 'down'} (full {f:.1f} deg/step) |err| bin: n, "
                      f"sign agrees, gain median, jitter deg/step")
                for lo, hi in BINS:
                    k = (x[:, 6] == up) & (e.abs() >= lo) & (e.abs() < hi)
                    if k.sum() < 30:
                        continue
                    ek, mk, sk = e[k], m[k], s[k]
                    agree = (torch.sign(mk) == torch.sign(ek)).float().mean().item()
                    gain = (step(mk, f) / ek).median().item()
                    draws = (mk[:, None] + sk[:, None] * torch.randn(len(mk), 64)).clamp(-1, 1)
                    jit = step(draws, f).std(-1).median().item()
                    print(f"    {lo:2d}-{hi:2d} deg: {int(k.sum()):6d}  {agree:.2f}  {gain:+.2f}  {jit:.2f}", flush=True)


if __name__ == "__main__":
    main()
