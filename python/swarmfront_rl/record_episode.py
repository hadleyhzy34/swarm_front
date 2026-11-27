"""Record one evaluation game as compact JSON for a top-down replay (M2 evaluation report).

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.record_episode --run runs/vd3_m1 --opponent 0 --out ep.json

Side 0 = the policy (latest checkpoint), side 1 = the opponent checkpoint (0 = untrained). Every --every env steps it
stores, per unit slot: x, y (0.1 m), heading (0.01 rad), alive, and the action type chosen at that step. It also
stores the terrain class per 2 m cell and per-step kills.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import swarmfront as sf
from .eval import load
from .ppo import obs_to_cpu
from .train import make_configs, pick_device, static_tensor, step_env, to_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/vd3_m1")
    ap.add_argument("--opponent", type=int, default=0)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--every", type=int, default=2, help="record every N env steps (1 step = 0.25 s)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    run = Path(args.run)
    meta = torch.load(run / "latest.pt", map_location="cpu")
    targs = meta["args"]
    device = pick_device(args.device)
    ec, oc = make_configs(targs["per_side"], targs["max_ticks"], targs.get("start_distance"),
                          targs.get("spawn", "blocks"), targs.get("spawn_extent", 1.0))  # runs before uniform: blocks
    env = sf.BattleEnv(ec, oc, seed=args.seed)
    L = env.layout
    me = load(run, meta["iter"], L, oc, device, targs["seed"])
    opp = load(run, args.opponent, L, oc, device, targs["seed"])
    static = static_tensor(env).to(device)

    terrain = np.argmax(np.array(env.static_map)[:7], axis=0).astype(int)   # [H, W] Terrain class per cell
    o0 = env.obs
    slots = sorted(set(np.flatnonzero(o0["agent"][0]).tolist()) | set(np.flatnonzero(o0["agent"][1]).tolist()))
    team = {s: (0 if o0["agent"][0, s] else 1) for s in slots}
    frames, kills, step = [], [], 0
    k_acc = [0, 0]
    with torch.no_grad():
        while not env.episode_over:
            obs_cpu = obs_to_cpu(env.obs)
            obs = to_device(obs_cpu, device)
            a0 = me.act({k: v[0:1] for k, v in obs.items()}, static)
            a1 = opp.act({k: v[1:2] for k, v in obs.items()}, static)
            act = {k: torch.cat([a0[k], a1[k]]) for k in ("type", "move_cell", "target", "stance")}
            if step % args.every == 0:
                pose = np.array(env.obs["pose"])
                alive = np.array(env.obs["agent"])
                types = act["type"].cpu().numpy()
                fr = []
                for s in slots:
                    t = team[s]
                    if alive[t, s]:
                        fr.append([round(float(pose[t, s, 0]), 1), round(float(pose[t, s, 1]), 1),
                                   round(float(pose[t, s, 2]), 2), int(types[t, s])])
                    else:
                        fr.append(0)
                frames.append(fr)
                kills.append(list(k_acc))
            info = step_env(env, act)
            k_acc[0] += info["kills"][0]
            k_acc[1] += info["kills"][1]
            step += 1
    out = {
        "policy_iter": meta["iter"], "opponent_iter": args.opponent, "seed": args.seed,
        "dt": 0.25 * args.every, "cell": L["cell_size"], "w": L["static_w"], "h": L["static_h"],
        "terrain_names": sf.static_channel_names()[:7], "terrain": terrain.flatten().tolist(),
        "teams": [team[s] for s in slots], "actions": sf.ACTION_TYPES,
        "frames": frames, "kills": kills, "final_kills": k_acc, "winner": info["winner"],
    }
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"recorded {len(frames)} frames, {len(slots)} units, kills {k_acc} -> {args.out} "
          f"({Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
