"""Where ATTACK_AREA breaks down for a first-person (crosshair) checkpoint: looking, aiming or firing (M3 E6, px1).

Per ATTACK_AREA agent step, against the seen enemies inside the task area (the sight list, so what the view draws):
- look: an area enemy is seen; one is inside the hip view (|yaw| < 60 deg, |pitch| < 30 deg)
- aim: crosshair error (deg) to the nearest such enemy (yaw, pitch, total); share under 1 / 2 / 5 deg
- fire: trigger share overall, with the crosshair within 1 / 2 deg, and with the sights up; sights / stand-still shares

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.diag_attack --ckpt runs/px1/ckpt_0100.pt runs/px1/latest.pt
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from .actions import ARM_AIM, ARM_TRIGGER, mode_moves
from .eval_tasks import load
from .fusion import FusionPolicy
from .obs import VERBS, CropGeometry, build, static_tensor, to_torch
from .train import episode_outcome, make_env, pick_device

DEG = 180.0 / math.pi


def area_target(ob: dict, unit_height: float = 1.7):
    """Crosshair error to the nearest seen enemy inside the agent's task area -> (yaw err, pitch err, has) [rad]."""
    e, m, t = ob["ent"], ob["ent_mask"], ob["task"]
    fx, fy = e[..., 0] * 40.0, e[..., 1] * 40.0
    cx, cy, r = t[:, 0:1], t[:, 1:2], t[:, 3:4] * 10.0
    inside = m & (e[..., 9] > 0.5) & ((fx - cx) ** 2 + (fy - cy) ** 2 <= r ** 2) & (e[..., 10] < 0.5)
    me = ob["self"]
    eye = me[:, 0:1] * 1.5 - 0.1                                    # camera height over own ground
    st = e[..., 6:9].argmax(-1)
    hgt = unit_height * torch.tensor((1.0, 0.62, 0.3), device=e.device)[st]
    dz = e[..., 3] * 3.0 + 0.6 * hgt - eye                          # to the target's chest
    dist = torch.sqrt(fx ** 2 + fy ** 2).clamp_min(0.1)
    yaw = torch.atan2(fy, fx)
    pitch = torch.atan2(dz, dist) - me[:, 8:9] * 0.2618
    tot = torch.sqrt(yaw ** 2 + pitch ** 2).masked_fill(~inside, 1e9)
    j = tot.argmin(-1, keepdim=True)
    return yaw.gather(1, j)[:, 0], pitch.gather(1, j)[:, 0], inside.any(-1)


def run(ckpt: str, args, device) -> dict:
    ck, a, pkw = load(ckpt, args.per_side, "attack_area", device)
    env, _ = make_env(a, args.seed)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    wh, geo = (L["world_w"], L["world_h"]), CropGeometry()
    from .belief_policy import BeliefPolicy
    policy = (BeliefPolicy if a.arch == "belief" else FusionPolicy)(L["unit_types"], **pkw).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    acc = {k: [] for k in ("has", "inview", "yaw", "pitch", "err", "trig", "sights", "still", "aimcmd")}
    succ = []
    for ep in range(args.episodes):
        env.reset(args.seed + ep)
        static = static_tensor(env, device)
        ep_agents = np.array(env.obs["agent"]).reshape(-1).astype(bool)
        h = policy.initial_state(R, device)
        done = torch.zeros(R, dtype=torch.bool, device=device)
        while True:
            ob = build(to_torch(env.obs, device))
            h = h * (~done).float()[:, None]
            cont, disc, _, _, h = policy.act_live(ob, static, h, wh, geo, greedy=args.greedy)
            sel = ob["agent"] & (ob["task_verb"] == VERBS.index("attack_area"))
            ye, pe, has = area_target(ob)
            err = torch.sqrt(ye ** 2 + pe ** 2)
            inview = has & (ye.abs() < math.radians(60)) & (pe.abs() < math.radians(30))
            arm, body = disc[:, 0], disc[:, 1]
            for k, v in (("has", has), ("inview", inview), ("yaw", ye.abs() * DEG), ("pitch", pe.abs() * DEG),
                         ("err", err * DEG), ("trig", arm == ARM_TRIGGER), ("sights", ob["arm"][:, 1] > 0.5),
                         ("still", ~mode_moves(body)), ("aimcmd", arm == ARM_AIM)):
                acc[k].append(v[sel].float().cpu())
            info = env.step(np.ascontiguousarray(cont.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                     np.ascontiguousarray(policy.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3).astype(np.int32)))
            done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(device)
            if info["episode_over"]:
                break
        succ.append(episode_outcome(env, ep_agents).get("attack_area_success", float("nan")))
    c = {k: torch.cat(v) for k, v in acc.items()}
    vis = c["inview"] > 0.5
    out = {"iter": ck["iter"], "success": float(np.nanmean(succ)), "samples": int(c["has"].numel()),
           "area_enemy_seen": c["has"].mean().item(), "area_enemy_in_view": c["inview"].mean().item()}
    if vis.any():
        e = c["err"][vis]
        out.update(err_median=e.median().item(), yaw_median=c["yaw"][vis].median().item(),
                   pitch_median=c["pitch"][vis].median().item(),
                   **{f"err_lt_{d}": (e < d).float().mean().item() for d in (1, 2, 5)})
    out.update(trigger=c["trig"].mean().item(), sights_up=c["sights"].mean().item(), still=c["still"].mean().item(),
               aim_cmd=c["aimcmd"].mean().item())
    tr = c["trig"] > 0.5
    out["trigger_in_view"] = c["trig"][vis].mean().item() if vis.any() else float("nan")
    for d in (1, 2):
        on = vis & (c["err"] < d)
        out[f"trigger_when_lt_{d}"] = c["trig"][on].mean().item() if on.any() else float("nan")
    out["shots_on_target_lt_2"] = (vis & tr & (c["err"] < 2)).float().sum().item() / max(1, int(tr.sum()))
    out["shots_with_sights"] = c["sights"][tr].mean().item() if tr.any() else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--per-side", type=int, default=256)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--greedy", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    for ck in args.ckpt:
        o = run(ck, args, device)
        print(f"{ck}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in o.items()),
              flush=True)


if __name__ == "__main__":
    main()
