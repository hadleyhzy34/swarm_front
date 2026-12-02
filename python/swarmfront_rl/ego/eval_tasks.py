"""Evaluate a mixed-task checkpoint on one task verb (or the training mix) on new maps: success, time to success, and
for KILL_AT the shooting readout (hits on the target, accuracy on it, aim error to it, time spent aiming).
Dummies keep the training run's density (scaled with the number of agents).

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.eval_tasks --ckpt runs/mix3/latest.pt --verb kill_at
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import torch

from .belief_policy import BeliefPolicy
from .fusion import BlindMlpPolicy, FusionPolicy
from .obs import VERBS, CropGeometry, build, static_tensor, to_torch
from .policy import EgoPolicy
from .shaping import task_aim_error
from .train import episode_outcome, make_env, pick_device

SHARE = {"move_to": "p_move_to", "kill_at": "p_kill_at", "engage_from": "p_engage_from", "attack_area": "p_attack_area"}


def load(ckpt: str, per_side: int, verb: str, device):
    ck = torch.load(ckpt, map_location=device)
    a = SimpleNamespace(**ck["args"])
    a.dummies = int(round(getattr(a, "dummies", 0) * per_side / max(1, a.per_side)))
    a.per_side = per_side
    a.one_side, a.random_map = True, True
    a.actions = getattr(a, "actions", "legacy")
    if verb != "mix":                                             # only this verb (no valid target: SURVIVE)
        for k in SHARE.values():
            setattr(a, k, 0.0)
        if verb in SHARE:
            setattr(a, SHARE[verb], 1.0)
    return ck, a, policy_kwargs(a)


def policy_kwargs(a) -> dict:
    """Policy constructor arguments of a checkpoint's training args (older checkpoints lack the newer ones)."""
    pkw = {"critic": a.critic, "actions": a.actions, "disc_floor": getattr(a, "disc_floor", 0.0)}
    if a.actions in ("body_arm", "crosshair"):
        pkw.update(mode_bonus=getattr(a, "mode_bonus", 0.0),
                   aim_command=a.actions == "body_arm" and getattr(a, "aim_command", False))
    pkw["state_std"] = getattr(a, "state_std", False)
    if a.arch in ("fusion", "belief"):
        pkw["view"] = getattr(a, "view", False)
        pkw["simple_sights"] = getattr(a, "simple_sights", False)
        pkw["aim_aux"] = getattr(a, "aim_aux", 0.0) > 0
        pkw["crouch_walk"] = getattr(a, "crouch_walk", False)
        pkw["run_steer"] = getattr(a, "run_steer", False)
        pkw["ads_std"] = getattr(a, "ads_std", False)
        pkw["task_pointer"] = getattr(a, "task_pointer", False) and not pkw["view"]
        pkw.update(d=getattr(a, "d", 128), hidden=getattr(a, "hidden", 256), layers=getattr(a, "layers", 2),
                   heads=getattr(a, "heads", 4), minimap=getattr(a, "minimap", True),
                   task_channel=getattr(a, "task_channel", True), summary=getattr(a, "summary_tokens", 1),
                   belief=getattr(a, "belief_aux", 0.0) > 0)
    if a.arch == "belief":
        pkw.update(queries=a.queries, policy_layers=a.policy_layers, feat=a.feat, slots=getattr(a, "slots", 0))
    return pkw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--verb", choices=("kill_at", "attack_area", "engage_from", "move_to", "survive", "mix"),
                    default="kill_at")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--per-side", type=int, default=256)
    ap.add_argument("--seed", type=int, default=10_000, help="first map seed (training starts at --seed 1)")
    ap.add_argument("--greedy", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    ck, a, pkw = load(args.ckpt, args.per_side, args.verb, device)
    env, _ = make_env(a, args.seed)
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    wh, geo = (L["world_w"], L["world_h"]), CropGeometry()
    Policy = {"fusion": FusionPolicy, "ego": EgoPolicy, "blind_mlp": BlindMlpPolicy, "belief": BeliefPolicy}[a.arch]
    policy = Policy(L["unit_types"], **pkw).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    print(f"{args.ckpt} (iteration {ck['iter']}) | {args.verb} | {args.per_side} agents, {a.dummies} dummies | "
          f"{a.max_ticks / 20:g} s episodes | {'greedy' if args.greedy else 'sampled'}", flush=True)
    keys = [f"{args.verb}_success", f"{args.verb}_time_s_median", "kill_at_target_hits_per_agent", "kill_at_accuracy",
            "kills_per_agent", "accuracy"]
    res = []
    for ep in range(args.episodes):
        env.reset(args.seed + ep)
        static = static_tensor(env, device)
        ep_agents = np.array(env.obs["agent"]).reshape(-1).astype(bool)
        h = policy.initial_state(R, device)
        done = torch.zeros(R, dtype=torch.bool, device=device)
        n = err = seen = aiming = 0.0
        while True:
            ob = build(to_torch(env.obs, device))
            h = h * (~done).float()[:, None]
            if args.verb == "kill_at":
                terr, _, tseen = task_aim_error(ob)
                ka = ob["agent"] & (ob["task_verb"] == VERBS.index("kill_at"))
                n += float(ka.sum())
                err += float(terr[ka].sum()) * 57.2958
                seen += float(tseen[ka].sum())
                aiming += float(ob["arm"][ka, 0].sum())
            cont, disc, _, _, h = policy.act_live(ob, static, h, wh, geo, greedy=args.greedy)
            info = env.step(np.ascontiguousarray(cont.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                            np.ascontiguousarray(policy.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3)
                                                 .astype(np.int32)))
            done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(device)
            if info["episode_over"]:
                break
        out = episode_outcome(env, ep_agents)
        if args.verb == "kill_at" and n > 0:
            out.update(kill_at_aim_err_deg=err / n, kill_at_target_seen=seen / n, kill_at_aiming=aiming / n)
        res.append(out)
        shown = {k: out[k] for k in keys + ["kill_at_aim_err_deg", "kill_at_target_seen", "kill_at_aiming"] if k in out}
        print(f"  episode {ep + 1}: {out.get(args.verb + '_agents', 0)} agents with the task | " +
              ", ".join(f"{k} {v:.3f}" for k, v in shown.items()), flush=True)
    allk = sorted({k for r in res for k in r if k.startswith(args.verb) or k.startswith("kill_at_")})
    mean = {k: float(np.nanmean([r[k] for r in res if k in r])) for k in allk}
    print(f"mean over {len(res)} episodes: " + ", ".join(f"{k} {v:.3f}" for k, v in mean.items()))


if __name__ == "__main__":
    main()
