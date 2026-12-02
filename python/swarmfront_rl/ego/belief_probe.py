"""What does a checkpoint's GRU state remember of the map? (M3 E6, Stage 0 of px7; user decision 2026-12-01)

Runs the checkpoint's policy in its training task mix (actions sampled as in training), tracks what each agent has seen
(belief.BeliefTracker), and trains a fresh map decoder (fusion.BeliefDecoder) on the frozen GRU state for --train
episodes (a replay of recent steps, two updates per step). Then on --eval fresh episodes: terrain accuracy per age bin
(cells in view now / seen 0.1-1 s / 1-5 s / 5-12.6 s ago) next to the majority-class baseline (always "open"), obstacle
recall, and remembered-enemy recall / precision. --own: score the checkpoint's own trained decoder instead (px7).
--control minimap: a positive control of the probe itself: the same decoder on the current field-of-view map crop
(obs.crop_maps, through a linear layer) instead of the GRU state; it has to get the cells in view now right.

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.belief_probe runs/px6/ckpt_0600.pt
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .belief import AGE_BINS, BeliefTracker, belief_counts, belief_loss, readout_of, terrain_targets
from .eval_tasks import load
from .fusion import BeliefDecoder, FusionPolicy
from .obs import MAP_C, CropGeometry, build, crop_maps, static_tensor, to_torch
from .train import make_env, pick_device


def run(ckpt: str, args, dev) -> dict:
    ck, a, pkw = load(ckpt, args.per_side, "mix", dev)
    env, _ = make_env(a, args.seed)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    wh, geo = (L["world_w"], L["world_h"]), CropGeometry()
    pol = FusionPolicy(L["unit_types"], **pkw).to(dev)
    pol.load_state_dict(ck["policy"])
    pol.eval()
    pol.amp = True
    own = args.own and getattr(pol, "belief_dec", None) is not None
    dec = pol.belief_dec if own else BeliefDecoder(pol.hidden).to(dev)
    feat = pol.hidden
    if args.control == "minimap":                           # probe input: the field-of-view map crop, not the state
        feat = MAP_C * geo.rows * geo.cols
        dec = torch.nn.Sequential(torch.nn.Linear(feat, pol.hidden), torch.nn.ReLU(), dec).to(dev)
    opt = torch.optim.Adam(dec.parameters(), lr=args.lr)
    cap = args.buffer
    buf_h = torch.zeros(cap, feat, device=dev, dtype=torch.bfloat16 if feat > pol.hidden else torch.float32)
    buf_t = torch.zeros(cap, 40, 40, dtype=torch.uint8, device=dev)
    buf_p = torch.zeros(cap, 40, 40, dtype=torch.uint8, device=dev)
    n_buf, ptr = 0, 0
    counts: dict = {}
    losses = []
    for ep in range(args.train * (not own) + args.eval):
        training = ep < args.train and not own
        env.reset(args.seed + ep)
        static = static_tensor(env, dev)
        tr = BeliefTracker(R, tuple(static.shape[-2:]), wh, dev)
        h = pol.initial_state(R, dev)
        done = torch.zeros(R, dtype=torch.bool, device=dev)
        while True:
            ob = build(to_torch(env.obs, dev))
            h = h * (~done).float()[:, None]
            with torch.no_grad():
                cont, disc, _, _, h = pol.act_live(ob, static, h, wh, geo, greedy=False)
            idx, view = pol.last_view
            tr.update(idx, ob, view)
            packed = tr.targets(idx, ob["pose"][idx])
            terr = terrain_targets(static, ob["pose"][idx], wh).to(torch.uint8)
            hk = h[idx]
            if args.control == "minimap":
                hk = crop_maps(static, ob["pose"][idx], wh, geo).flatten(1)
            if training:
                k = idx.numel()
                pos = (torch.arange(k, device=dev) + ptr) % cap
                buf_h[pos], buf_t[pos], buf_p[pos] = hk.to(buf_h.dtype), terr, packed
                ptr, n_buf = (ptr + k) % cap, min(cap, n_buf + k)
                for _ in range(args.updates):
                    j = torch.randint(0, n_buf, (args.batch,), device=dev)
                    lc, le = belief_loss(dec(buf_h[j].float()), buf_t[j].long(), buf_p[j])
                    loss = (lc + le).mean() / 1600.0
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
            else:
                with torch.no_grad():
                    c = belief_counts(dec(hk), terr.long(), packed, torch.ones(idx.numel(), dtype=torch.bool, device=dev))
                for key, v in c.items():
                    counts[key] = counts.get(key, 0.0) + v
            info = env.step(np.ascontiguousarray(cont.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                            np.ascontiguousarray(pol.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3)
                                                 .astype(np.int32)))
            done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(dev)
            tr.reset_rows(done)
            if info["episode_over"]:
                break
        if training:
            print(f"  train episode {ep + 1}: loss {np.mean(losses[-200:]):.4f}", flush=True)
    return readout_of(counts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--per-side", type=int, default=256)
    ap.add_argument("--train", type=int, default=4, help="episodes to train the probe decoder on")
    ap.add_argument("--eval", type=int, default=1, help="fresh episodes to score it on")
    ap.add_argument("--updates", type=int, default=2, help="probe updates per env step")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--buffer", type=int, default=60_000, help="replay of recent (state, target) samples")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--own", action="store_true", help="score the checkpoint's own belief decoder (no probe)")
    ap.add_argument("--control", choices=("none", "minimap"), default="none",
                    help="minimap: probe the field-of-view map crop instead of the GRU state (checks the probe)")
    ap.add_argument("--seed", type=int, default=20_000)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = pick_device(args.device)
    for ck in args.ckpt:
        r = run(ck, args, dev)
        print(f"== {ck}{' (own decoder)' if args.own else ' (probe)'}"
              + (" CONTROL: decoding the field-of-view map crop, not the state" if args.control == "minimap" else ""))
        print("  terrain, by time since the cell was last in view: accuracy (always-open baseline), obstacle recall, "
              "cells")
        for lo, hi in AGE_BINS:
            tag = f"{lo}_{hi - 1}"
            span = "in view now" if lo == 0 else f"{lo / 10:.1f}-{(hi - 1) / 10:.1f} s ago"
            print(f"    {span:16s} {r['acc_' + tag]:.3f} ({r['base_' + tag]:.3f})  {r['obst_recall_' + tag]:.3f}  "
                  f"{int(r['cells_' + tag])}")
        print(f"  remembered enemies: recall {r['enemy_recall']:.3f}, precision {r['enemy_precision']:.3f}, "
              f"{int(r['enemy_cells'])} cells", flush=True)


if __name__ == "__main__":
    main()
