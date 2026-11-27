"""Self-play PPO on the battle env (docs/01_milestones/02_AI_AGENTS.md, VD3).

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.train --iters 60 --run runs/vd3

Both sides are driven by the same policy during training. In symmetric self-play total kills equal total deaths, so
training-side numbers can't show improvement by themselves. Every --eval-every iterations the current policy plays
frozen snapshots of itself (iteration 0 and the latest saved snapshot), once on each side. Its kill/loss ratio and
survival time against those snapshots are the progress measure.

Outputs in --run: metrics.jsonl (one JSON object per iteration / episode / eval), ckpt_XXXX.pt, latest.pt,
replay_XXXX.json (the last finished training episode, for watching in Godot).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

import swarmfront as sf
from .model import PolicyConfig, UnitPolicy, make_policy
from .ppo import PPOConfig, Rollout, obs_to_cpu, ppo_update


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_configs(per_side: int, max_ticks: int, start_distance: float | None = None, spawn: str = "uniform",
                 spawn_extent: float = 1.0) -> tuple:
    """Env + observation configs. spawn: "uniform" (sides interleaved over the whole map) or "blocks" (M2 runs)."""
    ec = sf.EnvConfig()
    ec.spawn = spawn
    ec.spawn_extent = spawn_extent
    if start_distance is not None:
        ec.start_distance = start_distance
    mg = per_side // 5
    ec.units = [("rifleman", per_side - mg), ("machine_gunner", mg)]
    ec.max_ticks = max_ticks
    oc = sf.ObsConfig()
    oc.decision_interval = ec.step_ticks  # every agent decides every env step (see ppo.py)
    return ec, oc


def static_tensor(env) -> torch.Tensor:
    return torch.from_numpy(np.array(env.static_map))


def to_device(obs_cpu: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in obs_cpu.items()}


def step_env(env, act: dict) -> dict:
    return env.step(*(act[k].cpu().contiguous() for k in ("type", "move_cell", "target", "stance")))


class EpisodeStats:
    """Per-episode kills, losses and mean survival time per agent, for both sides."""

    def __init__(self, step_seconds: float):
        self.dt = step_seconds
        self.reset(None)

    def reset(self, obs_cpu) -> None:
        self.kills = np.zeros(2, int)
        self.losses = np.zeros(2, int)
        self.agent_steps = np.zeros(2)
        self.start = obs_cpu["agent"].sum(1).numpy().astype(float) if obs_cpu is not None else np.ones(2)
        self.steps = 0

    def add(self, info: dict, obs_cpu_before: dict) -> None:
        self.kills += np.array(info["kills"])
        self.losses += np.array(info["losses"])
        self.agent_steps += obs_cpu_before["agent"].sum(1).numpy()
        self.steps += 1

    def summary(self, info: dict) -> dict:
        return {"length_s": self.steps * self.dt, "kills": self.kills.tolist(), "losses": self.losses.tolist(),
                "survival_s": (self.agent_steps / np.maximum(self.start, 1) * self.dt).round(2).tolist(),
                "winner": info["winner"]}


@torch.no_grad()
def evaluate(policy: UnitPolicy, opponent: UnitPolicy, ec, oc, device, episodes: int, seed: int) -> dict:
    """Current policy vs a frozen opponent; the current policy plays side (episode % 2)."""
    env = sf.BattleEnv(ec, oc, seed=seed)
    dt = ec.step_ticks / 20.0
    res = {"kills": 0, "losses": 0, "survival_s": 0.0, "wins": 0, "draws": 0, "episodes": episodes}
    for ep in range(episodes):
        env.reset(seed + ep)
        me = ep % 2
        static = static_tensor(env).to(device)
        stats = EpisodeStats(dt)
        stats.reset(obs_to_cpu(env.obs))
        info = {"winner": -1}
        while not env.episode_over:
            obs_cpu = obs_to_cpu(env.obs)
            obs = to_device(obs_cpu, device)
            a_me = policy.act({k: v[me:me + 1] for k, v in obs.items()}, static)
            a_op = opponent.act({k: v[1 - me:2 - me] for k, v in obs.items()}, static)
            act = {k: torch.cat([a_me[k], a_op[k]] if me == 0 else [a_op[k], a_me[k]]) for k in
                   ("type", "move_cell", "target", "stance")}
            info = step_env(env, act)
            stats.add(info, obs_cpu)
        s = stats.summary(info)
        res["kills"] += s["kills"][me]
        res["losses"] += s["losses"][me]
        res["survival_s"] += s["survival_s"][me] / episodes
        res["wins"] += int(info["winner"] == me)
        res["draws"] += int(info["winner"] == 2)
    res["kill_loss_ratio"] = res["kills"] / max(1, res["losses"])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--steps", type=int, default=128, help="env steps per rollout")
    ap.add_argument("--per-side", type=int, default=200)
    ap.add_argument("--max-ticks", type=int, default=3600)
    ap.add_argument("--spawn", choices=["uniform", "blocks"], default="uniform",
                    help="uniform: all units spread evenly over the map, sides interleaved; blocks: one block per side")
    ap.add_argument("--spawn-extent", type=float, default=1.0, help="uniform: share of the map side used (density knob)")
    ap.add_argument("--start-distance", type=float, default=None, help="blocks: m from map centre to each front row (90)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run", default="runs/vd3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch-steps", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "metrics.jsonl", "a")

    def emit(kind: str, **kw) -> None:
        rec = {"kind": kind, "time": round(time.time(), 1), **kw}
        log.write(json.dumps(rec) + "\n")
        log.flush()

    ec, oc = make_configs(args.per_side, args.max_ticks, args.start_distance, args.spawn, args.spawn_extent)
    env = sf.BattleEnv(ec, oc, seed=args.seed)
    layout = env.layout
    policy = make_policy(layout, oc, PolicyConfig()).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    ppo = PPOConfig(lr=args.lr, epochs=args.epochs, minibatch_steps=args.minibatch_steps)
    snapshot0 = copy.deepcopy(policy).eval()
    latest_snapshot, latest_snapshot_iter = snapshot0, 0
    print(f"device {device} | {args.per_side} v {args.per_side} | slots {layout['slots']} | "
          f"params {sum(p.numel() for p in policy.parameters()):,} | run {run}")
    emit("config", args=vars(args), params=sum(p.numel() for p in policy.parameters()))

    dt = ec.step_ticks / 20.0
    episode_seed = args.seed
    static_cpu = static_tensor(env)
    stats = EpisodeStats(dt)
    stats.reset(obs_to_cpu(env.obs))
    episodes_done = 0

    for it in range(1, args.iters + 1):
        policy.eval()
        ro = Rollout()
        t0 = time.perf_counter()
        static_dev = static_cpu.to(device)
        for _ in range(args.steps):
            obs_cpu = obs_to_cpu(env.obs)
            act = policy.act(to_device(obs_cpu, device), static_dev)
            info = step_env(env, act)
            ro.add(obs_cpu, static_cpu, act, env.reward, env.done)
            stats.add(info, obs_cpu)
            if info["episode_over"]:
                summary = stats.summary(info)
                episodes_done += 1
                emit("episode", iter=it, episode=episodes_done, **summary)
                print(f"  episode {episodes_done}: {summary['length_s']:.0f} s, kills {summary['kills']}, "
                      f"survival {summary['survival_s']} s, winner {summary['winner']}")
                (run / "replay_last.json").write_text(env.replay_json())
                episode_seed += 1
                env.reset(episode_seed)
                static_cpu = static_tensor(env)
                static_dev = static_cpu.to(device)
                stats.reset(obs_to_cpu(env.obs))
        last_value = policy.act(to_device(obs_to_cpu(env.obs), device), static_dev)["value"].float().cpu()
        t_roll = time.perf_counter() - t0

        policy.train()
        t1 = time.perf_counter()
        st = ppo_update(policy, opt, ro, last_value, ppo, device)
        t_upd = time.perf_counter() - t1
        rew = torch.stack(ro.reward)
        val = torch.stack(ro.valid).float()
        mean_r = float((rew * val).sum() / val.sum().clamp(min=1))
        type_hist = np.bincount(torch.stack([a["type"] for a in ro.actions])[torch.stack(ro.valid)].numpy(),
                                minlength=7)
        type_frac = (type_hist / max(1, type_hist.sum())).round(3).tolist()
        emit("iter", iter=it, rollout_s=round(t_roll, 2), update_s=round(t_upd, 2), mean_step_reward=mean_r,
             action_frac=dict(zip(sf.ACTION_TYPES, type_frac)), **st)
        print(f"iter {it:4d} | rollout {t_roll:5.1f}s update {t_upd:5.1f}s | {st['samples'] / (t_roll + t_upd):6.0f} "
              f"samples/s | r/step {mean_r:+.4f} ent {st['entropy']:.2f}/{st['entropy_reg']:.2f} kl {st['approx_kl']:.4f} "
              f"clip {st['clip_frac']:.2f} vloss {st['value_loss']:.3f} | types {type_frac}")

        if it % args.eval_every == 0 or it == args.iters:
            policy.eval()
            torch.save({"iter": it, "model": policy.state_dict(), "layout": layout, "args": vars(args)},
                       run / f"ckpt_{it:04d}.pt")
            torch.save({"iter": it, "model": policy.state_dict(), "layout": layout, "args": vars(args)},
                       run / "latest.pt")
            for name, opp, opp_iter in (("vs_iter0", snapshot0, 0), ("vs_prev", latest_snapshot, latest_snapshot_iter)):
                if name == "vs_prev" and opp_iter == 0:
                    continue
                t2 = time.perf_counter()
                ev = evaluate(policy, opp, ec, oc, device, args.eval_episodes, seed=10_000 + it)
                emit("eval", iter=it, opponent=name, opponent_iter=opp_iter, eval_s=round(time.perf_counter() - t2, 1), **ev)
                print(f"  eval {name} (iter {opp_iter}): K/L {ev['kill_loss_ratio']:.2f} "
                      f"(kills {ev['kills']}, losses {ev['losses']}), survival {ev['survival_s']:.1f} s, "
                      f"wins {ev['wins']}/{ev['episodes']}")
            latest_snapshot, latest_snapshot_iter = copy.deepcopy(policy).eval(), it
    log.close()


if __name__ == "__main__":
    main()
