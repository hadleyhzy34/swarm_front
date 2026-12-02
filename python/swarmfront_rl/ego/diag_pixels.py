"""E6 check (2026-11-28): can a CNN read a target's direction from the first-person data view (render.py, terrain
included) to under ~1 deg? The mix3 checkpoint drives KILL_AT agents on new maps; every few steps the rows whose
target is in sight are kept (camera, seen units, the target), and frames are rendered on the fly while a CNN is fitted
(supervised) to the target's direction from the crosshair; tested on the last map. The target is marked the way
ATTACK_AREA marks units: a task-area circle on it (0.6 m).

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.diag_pixels --ckpt runs/mix3/latest.pt
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from .diag_aim import DEG
from .diag_vision import SmallCnn, show, write_png
from .eval_tasks import load
from .fusion import BlindMlpPolicy, FusionPolicy
from .obs import EN, VERBS, CropGeometry, build, static_tensor, to_torch
from .policy import EgoPolicy
from .render import CH, N_CH, ViewConfig, geometry_from_env, inputs_from_obs, preview, render
from .shaping import TORSO
from .train import make_env, pick_device


def collect(policy, env, args, device):
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    wh, geo_c = (L["world_w"], L["world_h"]), CropGeometry()
    keep, geos = [], []
    for ep in range(args.episodes):
        env.reset(args.seed + ep)
        static = static_tensor(env, device)
        geos.append(geometry_from_env(env, device))
        h = policy.initial_state(R, device)
        done = torch.zeros(R, dtype=torch.bool, device=device)
        step = 0
        while True:
            raw = to_torch(env.obs, device)
            ob = build(raw)
            h = h * (~done).float()[:, None]
            if step % args.every == 0:
                tsel = (ob["ent_target"] > 0.5) & ob["ent_mask"]
                rows = (ob["agent"] & (ob["task_verb"] == VERBS.index("kill_at")) & tsel.any(-1)).nonzero().squeeze(-1)
                if rows.numel():
                    cam, units, _ = inputs_from_obs(raw, rows)
                    sight = raw["sight"].reshape(R, -1)[rows]
                    ti = sight.gather(1, tsel[rows].float().argmax(1, keepdim=True)).squeeze(1).long()
                    e = raw["entities"][ti]
                    st = e[:, EN["stance"]].round().long().clamp(0, 2)
                    tz = e[:, EN["z"]] + torch.tensor(TORSO, device=device)[st]
                    dx, dy = e[:, EN["x"]] - cam["x"], e[:, EN["y"]] - cam["y"]
                    yaw = torch.remainder(torch.atan2(dy, dx) - cam["yaw"] + math.pi, 2 * math.pi) - math.pi
                    pitch = torch.atan2(tz - cam["z"], torch.hypot(dx, dy)) - cam["pitch"]
                    ok = (yaw.abs() < math.radians(58)) & (pitch.abs() < math.radians(28))
                    if ok.any():
                        task = {"x": e[ok, EN["x"]], "y": e[ok, EN["y"]], "radius": torch.full_like(yaw[ok], 0.6)}
                        keep.append({"cam": {k: v[ok].cpu() for k, v in cam.items()},
                                     "units": {k: v[ok].cpu() for k, v in units.items()},
                                     "task": {k: v.cpu() for k, v in task.items()},
                                     "y": torch.stack([yaw[ok], pitch[ok]], -1).cpu(),
                                     "ep": torch.full((int(ok.sum()),), ep)})
            cont, disc, _, _, h = policy.act_live(ob, static, h, wh, geo_c, greedy=False)
            info = env.step(np.ascontiguousarray(cont.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                            np.ascontiguousarray(policy.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3)
                                                 .astype(np.int32)))
            done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(device)
            step += 1
            if info["episode_over"]:
                break
    cat = lambda key: {k: torch.cat([b[key][k] for b in keep]) for k in keep[0][key]}  # noqa: E731
    return cat("cam"), cat("units"), cat("task"), torch.cat([b["y"] for b in keep]), torch.cat([b["ep"] for b in keep]), geos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=3, help="the last one is the test map")
    ap.add_argument("--per-side", type=int, default=256)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--examples", default="runs/diag_pixels.png")
    ap.add_argument("--seed", type=int, default=20_000)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    ck, a, pkw = load(args.ckpt, args.per_side, "kill_at", device)
    env, _ = make_env(a, args.seed)
    Policy = {"fusion": FusionPolicy, "ego": EgoPolicy, "blind_mlp": BlindMlpPolicy}[a.arch]
    policy = Policy(env.layout["unit_types"], **pkw).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    cam, units, task, Y, ep, geos = collect(policy, env, args, device)
    cfg = ViewConfig()
    tr, te = (ep != ep.max()).nonzero().squeeze(-1), (ep == ep.max()).nonzero().squeeze(-1)
    print(f"{args.ckpt} (iteration {ck['iter']}) | {len(tr)} fit rows, {len(te)} test rows (an unseen map) | "
          f"view {cfg.width} x {cfg.height}, {N_CH} channels", flush=True)

    def frames(idx):
        out = torch.empty(len(idx), N_CH, cfg.height, cfg.width, device=device)
        for e in ep[idx].unique().tolist():
            m = (ep[idx] == e).nonzero().squeeze(-1)
            sel = idx[m]
            sub = lambda d: {k: v[sel].to(device) for k, v in d.items()}  # noqa: E731
            out[m.to(device)] = render(geos[e], sub(cam), sub(units), sub(task), cfg)
        return out

    f0 = frames(te[:2000])
    tgt_px = (f0[:, CH["task_area"]] > 0).flatten(1).sum(1)
    print(f"test frames: target marked in {float((tgt_px > 0).float().mean()):.1%} (median {float(tgt_px.float().median()):.0f}"
          f" task-area pixels)", flush=True)
    for j in range(4):
        big = torch.nn.functional.interpolate(preview(f0[j * 311 % len(f0)])[None], scale_factor=4, mode="nearest")[0]
        write_png(Path(args.examples).with_name(f"{Path(args.examples).stem}_{j}.png"), big)

    cnn = SmallCnn(cfg.height, cfg.width, in_ch=N_CH).to(device)
    opt = torch.optim.AdamW(cnn.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    scale = torch.tensor([math.radians(60), math.radians(30)], device=device)
    Yd = Y.to(device)
    for step in range(args.steps):
        b = tr[torch.randint(len(tr), (args.batch,))]
        loss = ((cnn(frames(b)) - Yd[b.to(device)] / scale) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % (args.steps // 4) == 0:
            print(f"   ... step {step + 1}/{args.steps}, loss {loss.item():.2e}", flush=True)
    P = []
    with torch.no_grad():
        for c in te.split(256):
            P.append(cnn(frames(c)) * scale)
    P = torch.cat(P)
    Yt = Yd[te.to(device)]
    e_yaw = (P[:, 0] - Yt[:, 0]).abs().cpu()
    e_full = torch.hypot(P[:, 0] - Yt[:, 0], P[:, 1] - Yt[:, 1]).cpu()
    show("CNN from scratch on the data view (hip)", e_yaw, e_full)
    print(f"   (angles from the crosshair; full = yaw and pitch combined); mean {float(e_full.mean()) * DEG:.2f} deg")


if __name__ == "__main__":
    main()
