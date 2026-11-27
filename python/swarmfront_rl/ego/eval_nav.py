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

from .fusion import BlindMlpPolicy, FusionPolicy
from .obs import CropGeometry, build, critic_maps, crop_maps, static_tensor, to_torch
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
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    ck = torch.load(args.ckpt, map_location=device)
    targs = SimpleNamespace(**ck["args"])
    # same density of dummies as in training (they scale with the agent count)
    targs.dummies = int(round(getattr(targs, "dummies", 0) * args.per_side / max(1, targs.per_side)))
    targs.per_side = args.per_side
    targs.one_side, targs.p_move_to, targs.random_map = True, 1.0, True
    targs.p_kill_at = targs.p_engage_from = 0.0                 # the MOVE_TO gate only (dummies stay as scenery)
    targs.actions = getattr(targs, "actions", "legacy")          # checkpoints before 2026-11-28
    for k in ("goal_min", "goal_max", "max_ticks"):
        if getattr(args, k) is not None:
            setattr(targs, k, getattr(args, k))
    env, cfg = make_env(targs, args.seed)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    wh = (L["world_w"], L["world_h"])
    Policy = {"fusion": FusionPolicy, "ego": EgoPolicy, "blind_mlp": BlindMlpPolicy}[targs.arch]
    pkw = {"critic": targs.critic, "actions": targs.actions, "disc_floor": getattr(targs, "disc_floor", 0.0),
           "mode_bonus": getattr(targs, "mode_bonus", 0.0) if targs.actions == "body_arm" else 0.0,
           "aim_command": targs.actions == "body_arm" and getattr(targs, "aim_command", False),
           "state_std": getattr(targs, "state_std", False)}
    if targs.arch == "fusion":
        pkw["task_pointer"] = getattr(targs, "task_pointer", False)
    policy = Policy(L["unit_types"], **pkw).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    rows = torch.arange(R, device=device)
    tol = cfg.tasks.move_tolerance
    print(f"{args.ckpt} (iteration {ck['iter']}) | {args.per_side} agents | goals {targs.goal_min:g}-{targs.goal_max:g} m"
          f" | {targs.max_ticks / 20:g} s episodes | {'greedy' if args.greedy else 'sampled'}", flush=True)
    res = []
    for ep in range(args.episodes):
        env.reset(args.seed + ep)
        static = static_tensor(env, device)
        ep_agents = np.array(env.obs["agent"]).reshape(-1).astype(bool)
        h = policy.initial_state(R, device)
        done = torch.zeros(R, dtype=torch.bool, device=device)
        while True:
            ob = build(to_torch(env.obs, device))
            h = h * (~done).float()[:, None]
            priv = critic_maps(static, ob["pose"], ob["self"], ob["agent"], rows, wh) if targs.critic == "priv" else None
            cont, disc, _, _, h = policy.act(ob, crop_maps(static, ob["pose"], wh, CropGeometry()), h,
                                             greedy=args.greedy, priv=priv)
            info = env.step(np.ascontiguousarray(cont.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                            np.ascontiguousarray(policy.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3)
                                                 .astype(np.int32)))
            done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(device)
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
          f"P1a gate (>= 0.95 within 1.5x): {'PASS' if gate else 'not yet'}")


if __name__ == "__main__":
    main()
