"""Evaluate a trained policy against frozen checkpoints of the same run (docs/01_milestones/02_AI_AGENTS.md, VD3).

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.eval --run runs/vd3_m1 --against 0 30 60 90 --episodes 6

Opponent "0" is the untrained policy, rebuilt from the run's seed exactly as train.py built it (torch.manual_seed,
then make_policy). Each opponent plays --episodes games, alternating sides. Results are printed and appended to
<run>/final_eval.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import swarmfront as sf
from .model import PolicyConfig, make_policy
from .train import evaluate, make_configs, pick_device


def load(run: Path, it: int, layout, oc, device, seed: int):
    if it == 0:
        torch.manual_seed(seed)
        p = make_policy(layout, oc, PolicyConfig())
    else:
        p = make_policy(layout, oc, PolicyConfig())
        p.load_state_dict(torch.load(run / f"ckpt_{it:04d}.pt", map_location="cpu")["model"])
    return p.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/vd3_m1")
    ap.add_argument("--policy", type=int, default=None, help="checkpoint iteration to evaluate (default: latest)")
    ap.add_argument("--against", type=int, nargs="+", default=[0])
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    run = Path(args.run)
    meta = torch.load(run / "latest.pt", map_location="cpu")
    targs = meta["args"]
    it = args.policy or meta["iter"]
    device = pick_device(args.device)
    ec, oc = make_configs(targs["per_side"], targs["max_ticks"], targs.get("start_distance"),
                          targs.get("spawn", "blocks"), targs.get("spawn_extent", 1.0))  # runs before uniform: blocks
    layout = sf.BattleEnv(ec, oc, seed=0).layout
    policy = load(run, it, layout, oc, device, targs["seed"])
    out = open(run / "final_eval.jsonl", "a")
    for opp_it in args.against:
        opp = load(run, opp_it, layout, oc, device, targs["seed"])
        t0 = time.perf_counter()
        ev = evaluate(policy, opp, ec, oc, device, args.episodes, seed=50_000 + 100 * opp_it)
        rec = {"policy_iter": it, "opponent_iter": opp_it, "eval_s": round(time.perf_counter() - t0, 1), **ev}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(f"iter {it} vs iter {opp_it:3d}: K/L {ev['kill_loss_ratio']:.2f} (kills {ev['kills']}, losses "
              f"{ev['losses']}), survival {ev['survival_s']:.1f} s, wins {ev['wins']} draws {ev['draws']} "
              f"of {ev['episodes']}  [{rec['eval_s']} s]")


if __name__ == "__main__":
    main()
