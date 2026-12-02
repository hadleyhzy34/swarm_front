"""How well a belief-token checkpoint's belief holds the moving units early in an episode (M3 E6, px8).

The policy plays its training task mix from an episode start (actions sampled as in training); every `--every` steps
from `--start` the fine grid is decoded for every agent and compared with the targets (belief_map): per kind
(teammates, enemies) the decoded probability on occupied cells and on empty cells (balanced outputs: 0.5 is
neutral), enemies by look age (in view now / <= 5 s / longer / never), the position error inside occupied cells vs the
cell centre, the velocity error vs standing still; plus the unit counts, speeds and how many teammates are in view.
Units scored as the checkpoint was trained (--unit-targets: all live units, or those seen this episode).

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.diag_belief runs/px8pre3/ckpt_0060.pt
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from .belief import BeliefTracker
from .belief_map import COARSE, FINE, MapTargets, unit_counts, unit_readout, unpack
from .belief_policy import BeliefPolicy, load_compat
from .eval_tasks import load
from .obs import EN, CropGeometry, build, static_tensor, to_torch
from .train import make_env, pick_device


@torch.no_grad()
def run(ckpt: str, args, dev) -> dict:
    ck, a, pkw = load(ckpt, args.per_side, "mix", dev)
    from . import belief_map
    belief_map.UNIT_TARGETS = getattr(a, "unit_targets", "all")             # the labels the checkpoint trained on
    env, _ = make_env(a, args.seed)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    wh = (L["world_w"], L["world_h"])
    pol = BeliefPolicy(L["unit_types"], **pkw).to(dev)
    load_compat(pol, ck["policy"])
    pol.eval()
    pol.amp = True
    env.reset(args.seed)
    st = static_tensor(env, dev)
    h = pol.initial_state(R, dev)
    tr = BeliefTracker(R, tuple(st.shape[-2:]), wh, dev)
    mt = None
    done = torch.zeros(R, dtype=torch.bool, device=dev)
    counts: dict = {}
    extra = {k: [] for k in ("mate_cells", "enemy_cells", "mate_speed", "enemy_speed", "mates_in_sight")}
    for t in range(args.start + args.steps):
        raw = to_torch(env.obs, dev)
        ob = build(raw)
        if mt is None:
            mt = MapTargets(R, raw["entities"].shape[0], dev)
        h = h * (~done).float()[:, None]
        cont, disc, _, _, h = pol.act_live(ob, st, h, wh, CropGeometry())
        idx, view = pol.last_view
        tr.update(idx, ob, view)
        mt.see(idx, raw["sight"].reshape(R, -1), tr.t - 1)
        if t >= args.start and (t - args.start) % args.every == 0:
            tail = h[idx, -11:]
            p = ob["pose"][idx]
            tg = mt.build(idx, tail[:, 0:3], {FINE: tail[:, 6:8].round().long(), COARSE: tail[:, 8:10].round().long()},
                          tr, tr.t - 1, st, wh, raw["entities"], idx >= R // 2, p[:, :2], ob["task_verb"][idx],
                          p[:, :2], torch.zeros(idx.numel(), device=dev))
            pred = pol.bel.decode(pol.tokens_of(h[idx]))["fine"].float()
            for k, v in unit_counts(pred, tg["fine_a"], tg["fine_b"], tg["fine_v"], tg["fine_o"]).items():
                counts[k] = counts.get(k, 0.0) + v
            u = unpack(tg["fine_a"], tg["fine_b"])
            ent = raw["entities"]
            alive = ent[:, EN["alive"]] > 0.5
            sp = torch.sqrt(ent[:, EN["vel_x"]] ** 2 + ent[:, EN["vel_y"]] ** 2)
            sight = raw["sight"].reshape(R, -1)[idx]
            extra["mate_cells"].append(u["mate"].sum((1, 2)).float().mean().item())
            extra["enemy_cells"].append(u["enemy"].sum((1, 2)).float().mean().item())
            extra["mate_speed"].append(sp[alive & (ent[:, EN["team"]] == 0)].mean().item())
            extra["enemy_speed"].append(sp[alive & (ent[:, EN["team"]] == 1)].mean().item())
            extra["mates_in_sight"].append(((sight >= 0) & (ent[sight.clamp(min=0).long(), EN["team"]] == 0))
                                           .sum(1).float().mean().item())
        env.step(np.ascontiguousarray(cont.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                 np.ascontiguousarray(pol.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3).astype(np.int32)))
        done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(dev)
    r = unit_readout(counts)
    r.update({k: float(np.nanmean(v)) for k, v in extra.items()})
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--per-side", type=int, default=1024)
    ap.add_argument("--start", type=int, default=40, help="first decoded step (0.1 s each)")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = pick_device(args.device)
    for ck in args.ckpt:
        r = run(ck, args, dev)
        print(f"== {ck} (steps {args.start}..{args.start + args.steps}, every {args.every})")
        for name in ("mate", "enemy"):
            print(f"  {name:5s} p occupied {r[f'{name}_p_occ']:.3f} empty {r[f'{name}_p_empty']:.3f} | position error "
                  f"{r.get(f'{name}_oerr', float('nan')):.2f} m (cell centre {r.get(f'{name}_ocen', float('nan')):.2f}) | "
                  f"velocity error {r[f'{name}_verr']:.2f} (still {r[f'{name}_still']:.2f}) m/s, sigma {r[f'{name}_sig']:.2f}")
        print("  enemy p by look age: " + ", ".join(f"{t} {r[f'enemy_age{i}_p']:.3f}" for i, t in
                                                    enumerate(("now", "<=5s", "older", "never"))))
        print(f"  per agent: teammate cells {r['mate_cells']:.1f}, enemy cells {r['enemy_cells']:.1f}, teammates in "
              f"sight {r['mates_in_sight']:.1f}; mean speed teammates {r['mate_speed']:.2f}, enemies "
              f"{r['enemy_speed']:.2f} m/s", flush=True)


if __name__ == "__main__":
    main()
