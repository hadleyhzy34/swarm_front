"""Ego-centric, task-conditioned RL on the body env (docs/01_milestones/03_EMBODIED_AGENTS.md §6, ADR 0013, 0015).

    # P1a navigation, no enemies: every agent gets a MOVE_TO
    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.train --one-side --p-move-to 1 --random-map --run runs/nav1
    # E4-style self-play (every agent SURVIVEs where it stands)
    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.train --random-map --run runs/sp1

Every soldier is driven by the same recurrent policy from its own perception (its eye-height sight, a field-of-view
map crop in its frame), its body state, its embodiment (unit-type descriptor) and its task (--arch fusion, ADR 0015;
--arch ego = the E4 policy without task or embodiment input). Each agent's reward comes from its own task's row of
reward weights (BodyEnvConfig task rewards; override with --reward VERB.TERM=VALUE), plus optional --w-aim
potential-based aim shaping (shaping.py). The value function reads a privileged all-round map by default (--critic
priv; training only, the actions never depend on it). Aim actions are swing rates with a deadzone by default
(--aim-rate, --deadzone). No scripted opponents.

Outputs in --run: metrics.jsonl (iterations and finished episodes), ckpt_XXXX.pt, latest.pt.
Behaviour metrics per iteration: shots / hits / kills per agent-minute, accuracy, friendly kills, how much agents
move and run, stance shares, trigger rate, share of agents that see an enemy.
Per finished episode, the per-agent outcome distribution: kills per agent, survival, share with >= 1 kill, and per
task verb (the task each agent started with) the share that succeeded (MOVE_TO: arrived; SURVIVE: alive at the end).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import swarmfront as sf
from .fusion import FusionPolicy
from .obs import VERBS, CropGeometry, build, critic_maps, crop_maps, static_tensor, to_torch
from .policy import EgoPolicy, free_masks, to_env_disc
from .ppo import PPOConfig, Rollout, ppo_update
from .shaping import aim_error, aim_potential

ROOT = Path(__file__).resolve().parents[3]


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_env(args, seed: int):
    sf.load_unit_types(str(ROOT / "game" / "data" / "units"))
    cfg = sf.BodyEnvConfig()
    cfg.units = [(args.unit, args.per_side)]
    cfg.spawn_extent = args.spawn_extent
    cfg.max_ticks = args.max_ticks
    cfg.random_map = args.random_map
    cfg.one_side = args.one_side
    cfg.aim_rate = args.aim_rate
    cfg.deadzone = args.deadzone
    cfg.tasks.p_move_to = args.p_move_to
    cfg.tasks.goal_min, cfg.tasks.goal_max = args.goal_min, args.goal_max
    cfg.tasks.survive_radius = args.survive_radius
    for spec in args.reward:
        key, value = spec.split("=")
        verb, term = key.split(".")
        cfg.set_reward(verb, term, float(value))
    return sf.BodyEnv(cfg, seed=seed), cfg


def episode_outcome(env, ep_agents: np.ndarray) -> dict:
    """Per-agent outcome of the finished episode, over the agents it started with (ADR 0013)."""
    o = {k: np.array(v).reshape(-1)[ep_agents] for k, v in env.outcome.items()}
    shots = o["shots"].sum()
    return {
        "agents": int(ep_agents.sum()),
        "kills_per_agent": float(o["kills"].mean()),
        "survived": float(1.0 - o["died"].mean()),
        "share_with_kill": float((o["kills"] > 0).mean()),
        "share_kill_and_survived": float(((o["kills"] > 0) & (o["died"] == 0)).mean()),
        "friendly_kills_per_agent": float(o["friendly_kills"].mean()),
        "accuracy": float(o["hits"].sum() / max(1, shots)),
        "shots_per_agent": float(o["shots"].mean()),
        "steps_alive_mean": float(o["steps_alive"].mean()),
        **task_outcome(o),
    }


def task_outcome(o: dict) -> dict:
    """Per task verb (the task each agent started with): agents, success (MOVE_TO arrived; SURVIVE alive at the end)."""
    out = {}
    for v, name in enumerate(VERBS):
        sel = o["first_verb"] == v
        if not sel.any():
            continue
        ok = o["tasks_done"][sel] > 0 if name == "move_to" else o["died"][sel] == 0
        out[f"{name}_agents"] = int(sel.sum())
        out[f"{name}_success"] = float(ok.mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--steps", type=int, default=128, help="control steps per rollout (0.1 s each); also the BPTT length")
    ap.add_argument("--arch", choices=("fusion", "ego"), default="fusion",
                    help="fusion = task + embodiment + body + perception streams (ADR 0015); ego = the E4 policy")
    ap.add_argument("--one-side", action="store_true", help="spawn side 0 only (no enemies), e.g. P1a navigation")
    ap.add_argument("--p-move-to", type=float, default=0.0, help="share of agents given a MOVE_TO; the rest SURVIVE")
    ap.add_argument("--goal-min", type=float, default=20.0, help="MOVE_TO goal distance (m), straight line")
    ap.add_argument("--goal-max", type=float, default=120.0)
    ap.add_argument("--survive-radius", type=float, default=10.0, help="SURVIVE area radius (m)")
    ap.add_argument("--reward", action="append", default=[], metavar="VERB.TERM=VALUE",
                    help="override a task reward weight, e.g. move_to.time=0.003 (terms: " + ", ".join(sf.reward_terms()) + ")")
    ap.add_argument("--type-dropout", type=float, default=0.3,
                    help="share of agents per episode whose unit-type id is hidden (the descriptor has to carry it)")
    ap.add_argument("--per-side", type=int, default=200)
    ap.add_argument("--unit", default="german_rifleman_v1", help="unit type key (needs crouch/prone for hiding)")
    ap.add_argument("--spawn-extent", type=float, default=1.0)
    ap.add_argument("--max-ticks", type=int, default=1200, help="episode length in sim ticks (20/s)")
    ap.add_argument("--random-map", action="store_true", help="a new random map every episode")
    ap.add_argument("--w-aim", type=float, default=0.0, help="potential-based aim shaping weight (0 = off)")
    ap.add_argument("--aim-anneal", type=int, default=0, help="iterations to anneal --w-aim to 0 (0 = constant)")
    ap.add_argument("--aim-rate", action=argparse.BooleanOptionalAction, default=True,
                    help="aim actions are swing rates (hold = 0) instead of absolute angles")
    ap.add_argument("--deadzone", type=float, default=0.25, help="move/turn/aim-rate deadzone")
    ap.add_argument("--init-std", type=float, nargs=5, default=None, help="initial action std: fwd left turn yaw pitch")
    ap.add_argument("--critic", choices=("own", "priv"), default="priv",
                    help="value input: own = the agent's GRU state; priv = + an all-round privileged map (training only)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch-rows", type=int, default=96)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run", default="runs/ego")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=20)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    log = (run / "metrics.jsonl").open("a")

    def emit(kind: str, **kw):
        log.write(json.dumps({"kind": kind, "time": time.time(), **kw}) + "\n")
        log.flush()

    env, env_cfg = make_env(args, args.seed)
    L = env.layout
    S = L["slots"]
    R = 2 * S
    world_wh = (L["world_w"], L["world_h"])
    geo = CropGeometry()
    pkw = {"critic": args.critic}
    if args.init_std:
        pkw["init_std"] = tuple(args.init_std)
    Policy = FusionPolicy if args.arch == "fusion" else EgoPolicy
    policy = Policy(L["unit_types"], **pkw).to(device)
    all_rows = torch.arange(R, device=device)

    def priv_of(ob, static):
        if args.critic != "priv":
            return None
        return critic_maps(static, ob["pose"], ob["self"], ob["agent"], all_rows, world_wh)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    cfg = PPOConfig(lr=args.lr, epochs=args.epochs, minibatch_rows=args.minibatch_rows)
    emit("config", args=vars(args), params=sum(p.numel() for p in policy.parameters()), layout=L,
         rewards=env_cfg.rewards())
    print(f"device {device} | {args.per_side} v {0 if args.one_side else args.per_side} {args.unit} | {args.arch} | rows {R} | "
          f"params {sum(p.numel() for p in policy.parameters()) / 1e6:.2f} M", flush=True)

    static = static_tensor(env, device)
    h = policy.initial_state(R, device)
    prev_valid = torch.zeros(R, dtype=torch.bool, device=device)
    prev_done = torch.zeros(R, dtype=torch.bool, device=device)
    ep_agents = np.array(env.obs["agent"]).reshape(-1).astype(bool)
    episode, ep_seed = 0, args.seed
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def new_type_keep():  # per agent and episode: keep its unit-type id (else the descriptor has to carry it)
        return (torch.rand(R, generator=gen) >= args.type_dropout).to(device)

    type_keep = new_type_keep()

    def observe():
        o = build(to_torch(env.obs, device))
        o["type"] = o["type"] * type_keep.long()
        return o

    ob = observe()
    for it in range(1, args.iters + 1):
        t0 = time.time()
        w_aim = args.w_aim * (max(0.0, 1.0 - (it - 1) / args.aim_anneal) if args.aim_anneal > 0 else 1.0)
        shaped_sum = 0.0
        ro = Rollout(h0=torch.empty(0))
        ro.statics.append(static)
        sid = 0
        tot = {k: 0 for k in ("shots", "hits", "kills", "friendly_kills", "deaths")}
        act_stats = {"trigger": 0.0, "stance_change": 0.0, "run": 0.0, "crawl": 0.0, "stand": 0.0, "crouch": 0.0, "prone": 0.0,
                     "speed": 0.0, "sees_enemy": 0.0, "aim_err_deg": 0.0, "aim_still": 0.0, "can_fire": 0.0,
                     "changing_stance": 0.0, "n": 0.0, **{f"task_{v}": 0.0 for v in VERBS}}
        done0 = int(np.array(env.outcome["tasks_done"]).sum())
        arrivals = 0
        n_err = 0.0
        for t in range(args.steps):
            keep = (prev_valid & ~prev_done).float()[:, None]
            h = h * keep
            if t == 0:
                ro.h0 = h.clone()
            crops = crop_maps(static, ob["pose"], world_wh, geo)
            cont, disc, logp, value, h = policy.act(ob, crops, h, priv=priv_of(ob, static))
            cont_np = cont.clamp(-1, 1).float().cpu().numpy().reshape(2, S, 5)
            disc_np = to_env_disc(disc, ob["self"]).cpu().numpy().reshape(2, S, 3).astype(np.int32)
            info = env.step(np.ascontiguousarray(cont_np), np.ascontiguousarray(disc_np))
            reward = torch.from_numpy(np.array(env.reward).reshape(R)).to(device)
            done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(device)
            over = info["episode_over"]
            if over:
                out = episode_outcome(env, ep_agents)
                episode += 1
                emit("episode", iter=it, episode=episode, seed=ep_seed, ticks=info["tick"], **out)
                tasks = ", ".join(f"{v} {out[v + '_success']:.2f} of {out[v + '_agents']}" for v in VERBS
                                  if v + "_agents" in out)
                print(f"  episode {episode}: kills/agent {out['kills_per_agent']:.2f}, survived "
                      f"{out['survived']:.2f}, with a kill {out['share_with_kill']:.2f}, accuracy "
                      f"{out['accuracy']:.3f} | task success: {tasks}", flush=True)
                arrivals += int(np.array(env.outcome["tasks_done"]).sum()) - done0
                done0 = 0
                ep_seed += 1
                env.reset(ep_seed)
                type_keep = new_type_keep()
            ob_next = observe()
            if w_aim > 0:
                phi = aim_potential(ob)
                phi_next = aim_potential(ob_next) * (~done).float()
                shaped = w_aim * (cfg.gamma * phi_next - phi) * ob["agent"].float()
                reward = reward + shaped
                shaped_sum += float(shaped.sum())
            ro.add(ob, sid, cont, disc, logp, value, reward, done)
            for k in tot:
                tot[k] += sum(info[k])
            # behaviour statistics over live agents
            a = ob["agent"]
            n = a.float().sum()
            if n > 0:
                act_stats["n"] += float(n)
                act_stats["trigger"] += float((disc[:, 0] == 1)[a].sum())
                act_stats["stance_change"] += float((disc[:, 2] != 0)[a].sum())
                act_stats["run"] += float((disc[:, 1] == 1)[a].sum())
                act_stats["crawl"] += float((disc[:, 1] == 2)[a].sum())
                st = ob["self"][a]
                act_stats["stand"] += float(st[:, 3].sum())
                act_stats["crouch"] += float(st[:, 4].sum())
                act_stats["prone"] += float(st[:, 5].sum())
                act_stats["speed"] += float((st[:, 1:3] * 5.0).norm(dim=-1).sum())
                enemy_seen = ((ob["ent"][..., 9] > 0.5) & ob["ent_mask"]).any(-1)
                act_stats["sees_enemy"] += float(enemy_seen[a].sum())
                act_stats["aim_still"] += float(st[:, 9].sum() * 2.0)
                _, fd = free_masks(st)
                act_stats["can_fire"] += float(fd[:, 0].sum())        # trigger not held (reload, stance, weapon up)
                act_stats["changing_stance"] += float((~fd[:, 2]).sum())
                for v, name in enumerate(VERBS):
                    act_stats[f"task_{name}"] += float((ob["task_verb"][a] == v).sum())
                err, seen = aim_error(ob)
                sel = seen & a
                act_stats["aim_err_deg"] += float(err[sel].sum()) * 57.2958
                n_err += float(sel.sum())
            prev_valid, prev_done = a, done
            ob = ob_next
            if over:
                static = static_tensor(env, device)
                ro.statics.append(static)
                sid += 1
                ep_agents = np.array(env.obs["agent"]).reshape(-1).astype(bool)
        # bootstrap value of the state after the rollout (GRU stepped once more, its new state discarded)
        hk = h * (prev_valid & ~prev_done).float()[:, None]
        _, _, _, last_value, _ = policy.act(ob, crop_maps(static, ob["pose"], world_wh, geo), hk,
                                            priv=priv_of(ob, static))
        t_roll = time.time() - t0
        stats = ppo_update(policy, opt, ro, last_value, cfg, world_wh, geo)
        h = h.detach()
        n = max(1.0, act_stats.pop("n"))
        err_sum = act_stats.pop("aim_err_deg")
        beh = {k: v / n for k, v in act_stats.items()}
        beh["aim_err_deg"] = err_sum / max(1.0, n_err)
        beh["w_aim"] = w_aim
        beh["shaped_per_sample"] = shaped_sum / n
        minutes = n / 600.0  # agent-steps -> agent-minutes (10 steps/s)
        rate = {f"{k}_per_agent_min": v / max(minutes, 1e-6) for k, v in tot.items()}
        rate["accuracy"] = tot["hits"] / max(1, tot["shots"])
        arrivals += int(np.array(env.outcome["tasks_done"]).sum()) - done0
        rate["arrivals_per_agent_min"] = arrivals / max(minutes, 1e-6)
        dt = time.time() - t0
        emit("iter", iter=it, rollout_s=t_roll, total_s=dt, **stats, **beh, **rate)
        print(f"it {it:4d} | {stats['samples']:6d} samples {stats['samples'] / dt:6.0f}/s | ret {stats['mean_return']:+.3f} "
              f"| kl {stats['approx_kl']:.4f} ev {stats['explained_var']:+.2f} | shots/min {rate['shots_per_agent_min']:.1f} acc {rate['accuracy']:.3f} "
              f"kills/min {rate['kills_per_agent_min']:.3f} | trig {beh['trigger']:.2f} run {beh['run']:.2f} "
              f"prone {beh['prone']:.2f} speed {beh['speed']:.2f} sees {beh['sees_enemy']:.2f} "
              f"aim_err {beh['aim_err_deg']:.0f}deg still {beh['aim_still']:.2f}s can_fire {beh['can_fire']:.2f} "
              f"changing {beh['changing_stance']:.2f} | move_to {beh['task_move_to']:.2f} "
              f"arrivals/min {rate['arrivals_per_agent_min']:.2f}", flush=True)
        if it % args.save_every == 0 or it == args.iters:
            ck = {"iter": it, "policy": policy.state_dict(), "args": vars(args), "layout": L}
            torch.save(ck, run / f"ckpt_{it:04d}.pt")
            torch.save(ck, run / "latest.pt")


if __name__ == "__main__":
    main()
