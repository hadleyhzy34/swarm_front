"""Evaluate a MOVE_TO checkpoint against the P1a gate (M3 §6): share of agents that arrive within 1.5x the reference
time (walking distance at issue, less the arrival tolerance, at the unit's top speed; a straight-line driver scores
~1.0). Fresh random maps (seeds the training run did not use by default), one side, every agent a MOVE_TO.

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.eval_nav --ckpt runs/nav_gpu1_best/latest.pt
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import torch

from .belief_policy import BeliefPolicy
from .fusion import BlindMlpPolicy, FusionPolicy
from .eval_tasks import policy_kwargs
from .obs import VERBS, CropGeometry, build, static_tensor, to_torch
from .policy import EgoPolicy
from .train import episode_outcome, make_env, pick_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--per-side", type=int, default=256)
    ap.add_argument("--goal-min", type=float, default=None, help="default: the checkpoint's training range")
    ap.add_argument("--goal-max", type=float, default=None)
    ap.add_argument("--max-ticks", type=int, default=None)
    ap.add_argument("--seed", type=int, default=10_000, help="first map seed (training starts at --seed 1)")
    ap.add_argument("--greedy", action=argparse.BooleanOptionalAction, default=True,
                    help="mean actions (default) or sampled, as in training")
    ap.add_argument("--solid-bodies", action=argparse.BooleanOptionalAction, default=None,
                    help="soldiers can't walk into other units (default: as the checkpoint was trained)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    ck = torch.load(args.ckpt, map_location=device)
    targs = SimpleNamespace(**ck["args"])
    # same density of dummies as in training (they scale with the agent count)
    targs.dummies = int(round(getattr(targs, "dummies", 0) * args.per_side / max(1, targs.per_side)))
    targs.per_side = args.per_side
    targs.one_side, targs.p_move_to, targs.random_map = True, 1.0, True
    targs.p_kill_at = targs.p_engage_from = targs.p_attack_area = 0.0   # the MOVE_TO gate only (dummies: scenery)
    targs.actions = getattr(targs, "actions", "legacy")          # checkpoints before 2026-11-28
    if args.solid_bodies is not None:
        targs.solid_bodies = args.solid_bodies
    for k in ("goal_min", "goal_max", "max_ticks"):
        if getattr(args, k) is not None:
            setattr(targs, k, getattr(args, k))
    env, cfg = make_env(targs, args.seed)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    wh = (L["world_w"], L["world_h"])
    Policy = {"fusion": FusionPolicy, "ego": EgoPolicy, "blind_mlp": BlindMlpPolicy, "belief": BeliefPolicy}[targs.arch]
    policy = Policy(L["unit_types"], **policy_kwargs(targs)).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    tol = cfg.tasks.move_tolerance
    print(f"{args.ckpt} (iteration {ck['iter']}) | {args.per_side} agents | goals {targs.goal_min:g}-{targs.goal_max:g} m"
          f" | {targs.max_ticks / 20:g} s episodes | {'greedy' if args.greedy else 'sampled'}", flush=True)
    res = []
    bumps = np.zeros(4)                                          # MOVE_TO agent-steps: n, into terrain, unit, blocked
    for ep in range(args.episodes):
        env.reset(args.seed + ep)
        static = static_tensor(env, device)
        ep_agents = np.array(env.obs["agent"]).reshape(-1).astype(bool)
        h = policy.initial_state(R, device)
        done = torch.zeros(R, dtype=torch.bool, device=device)
        while True:
            ob = build(to_torch(env.obs, device))
            h = h * (~done).float()[:, None]
            cont, disc, _, _, h = policy.act_live(ob, static, h, wh, CropGeometry(), greedy=args.greedy)
            info = env.step(np.ascontiguousarray(cont.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                            np.ascontiguousarray(policy.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3)
                                                 .astype(np.int32)))
            done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(device)
            mt = (ob["agent"] & (ob["task_verb"] == VERBS.index("move_to"))).cpu().numpy()
            bm = np.array(env.outcome["bumps"]).reshape(R)[mt]
            bumps += [mt.sum(), ((bm & 1) > 0).sum(), ((bm & 2) > 0).sum(), ((bm & 4) > 0).sum()]
            if info["episode_over"]:
                break
        out = episode_outcome(env, ep_agents, tol)
        res.append(out)
        print(f"  episode {ep + 1}: arrived {out['move_to_success']:.3f}, within 1.5x {out['move_to_within_1_5x']:.3f}, "
              f"median time ratio {out['move_to_time_ratio_median']:.2f}", flush=True)
    keys = ("move_to_success", "move_to_within_1_5x", "move_to_time_ratio_median")
    mean = {k: float(np.mean([r[k] for r in res])) for k in keys}
    gate = mean["move_to_within_1_5x"] >= 0.95
    print(f"mean over {len(res)} episodes: arrived {mean['move_to_success']:.3f}, within 1.5x "
          f"{mean['move_to_within_1_5x']:.3f}, median time ratio {mean['move_to_time_ratio_median']:.2f} | "
          f"P1a gate (>= 0.95 within 1.5x): {'PASS' if gate else 'not yet'} | MOVE_TO steps into terrain "
          f"{bumps[1] / max(bumps[0], 1):.3f}, into a unit {bumps[2] / max(bumps[0], 1):.3f}, blocked "
          f"{bumps[3] / max(bumps[0], 1):.3f} (solid bodies {getattr(targs, 'solid_bodies', False)})")


if __name__ == "__main__":
    main()
