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
from .fusion import BlindMlpPolicy, FusionPolicy, grow_state
from .obs import EM, VERBS, CropGeometry, build, critic_maps, crop_maps, static_tensor, to_torch
from .policy import EgoPolicy, free_masks, to_env_disc
from .ppo import PPOConfig, Rollout, ppo_update
from .shaping import aim_error, aim_potential, task_aim_error, task_aim_potential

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
    actions = getattr(args, "actions", "legacy")                       # checkpoints before 2026-11-28: legacy
    cfg.body_arm = actions in ("body_arm", "crosshair")
    cfg.crosshair = actions == "crosshair"                             # first-person view (M3 §3.1, §7)
    cfg.aim_command = actions == "body_arm" and getattr(args, "aim_command", False)
    cfg.tasks.p_move_to = args.p_move_to
    cfg.tasks.goal_min, cfg.tasks.goal_max = args.goal_min, args.goal_max
    # checkpoints before 2026-11-28 have none of these (MOVE_TO / SURVIVE only, no dummies)
    cfg.tasks.p_kill_at = getattr(args, "p_kill_at", 0.0)
    cfg.tasks.p_engage_from = getattr(args, "p_engage_from", 0.0)
    cfg.tasks.p_attack_area = getattr(args, "p_attack_area", 0.0)
    cfg.tasks.attack_min, cfg.tasks.attack_max = getattr(args, "attack_min", 10.0), getattr(args, "attack_max", 40.0)
    cfg.tasks.attack_radius_min = getattr(args, "attack_radius_min", 5.0)
    cfg.tasks.attack_radius_max = getattr(args, "attack_radius_max", 15.0)
    cfg.tasks.attack_budget_s = getattr(args, "attack_budget", 0.0)          # ATTACK_AREA v2 (user, 2026-11-29)
    cfg.tasks.attack_end_cleared = getattr(args, "attack_end_cleared", False)
    cfg.ads_spread = getattr(args, "ads_spread", 1.0)
    cfg.simple_sights = getattr(args, "simple_sights", False)
    cfg.ads_turn_scale = getattr(args, "ads_turn_scale", 1.0)
    cfg.crouch_walk = getattr(args, "crouch_walk", False)                    # user decisions 2026-11-29 (M3 §3.1)
    cfg.run_steer = getattr(args, "run_steer", False)
    cfg.strafe_speed = getattr(args, "strafe_speed", 1.0)
    cfg.solid_bodies = getattr(args, "solid_bodies", False)                  # user decision 2026-12-02
    cfg.tasks.goal_log = getattr(args, "goal_log", False)
    cfg.tasks.kill_min, cfg.tasks.kill_max = getattr(args, "kill_min", 10.0), getattr(args, "kill_max", 40.0)
    cfg.tasks.engage_min, cfg.tasks.engage_max = getattr(args, "engage_min", 10.0), getattr(args, "engage_max", 60.0)
    cfg.dummies = getattr(args, "dummies", 0)
    cfg.tasks.survive_radius = args.survive_radius
    for spec in args.reward:
        key, value = spec.split("=")
        verb, term = key.split(".")
        cfg.set_reward(verb, term, float(value))
    return sf.BodyEnv(cfg, seed=seed), cfg


def widen_body_choice(policy, sd: dict) -> tuple[dict, bool]:
    """A 6-option body-choice checkpoint (before crouch walk) for a policy with 7: the crouch-walk logit gets its
    initial bias (zero weights), and the body stream's new mode column (crouch walk, after the six) zero weights, so
    the widened policy acts as the checkpoint did except for the rare new option. -> (state dict, widened?)"""
    acts = policy.actions
    if not getattr(acts, "crouch_walk", False) or sd["logits.bias"].shape[0] != sum(acts.disc) - 1:
        return sd, False
    sd = dict(sd)
    w, b = sd["logits.weight"], sd["logits.bias"]                    # the body choice is the last head
    sd["logits.weight"] = torch.cat([w, torch.zeros_like(w[:1])], 0)
    sd["logits.bias"] = torch.cat([b, b.new_tensor([acts.init_bias[1][-1]])], 0)
    k = "body.0.weight"
    if k in sd:                                    # body input: features, 6 modes | (new) crouch walk | arm state
        wb = sd[k]
        at = wb.shape[1] - (acts.n_mode - acts.n_body)
        sd[k] = torch.cat([wb[:, :at], torch.zeros_like(wb[:, :1]), wb[:, at:]], 1)
    return sd, True


def load_encoders(policy, old: dict) -> list:
    """A FusionPolicy checkpoint into a BeliefPolicy: every same-named, same-shaped tensor (instruction, unit-type and
    body encoders, stream embeddings, the privileged critic's CNN, the mode bonus); the view CNN (both the policy's and
    the belief's) from its view CNN without the task-area channel. The rest keeps its initial weights."""
    sd = policy.state_dict()
    notes, n = [], 0
    for k, v in old.items():
        if k in sd and sd[k].shape == v.shape:
            sd[k] = v.clone()
            n += 1
    for dst in ("view_cnn.", "bel.view."):
        for k, v in old.items():
            if k.startswith("view_cnn."):
                kk = dst + k[len("view_cnn."):]
                sd[kk] = v[:, :sd[kk].shape[1]].clone() if k == "view_cnn.conv.0.weight" else v.clone()
        notes.append(f"{dst}* from view_cnn.* (task-area channel dropped)")
    policy.load_state_dict(sd)
    notes.insert(0, f"{n} tensors copied as they are")
    return notes


def episode_outcome(env, ep_agents: np.ndarray, tolerance: float = 3.0) -> dict:
    """Per-agent outcome of the finished episode, over the agents it started with (ADR 0013)."""
    o = {k: np.array(v).reshape(-1)[ep_agents] for k, v in env.outcome.items()}
    speed = np.array(env.obs["embodiment"])[..., EM["speed"]].reshape(-1)[ep_agents]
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
        **task_outcome(o, speed, tolerance),
    }


def task_outcome(o: dict, speed: np.ndarray | None = None, tolerance: float = 3.0) -> dict:
    """Per task verb (the task each agent started with): agents, success (MOVE_TO arrived; SURVIVE alive at the end).
    MOVE_TO also: arrival time / reference time, the reference being the walking distance at issue (less the arrival
    tolerance) at the unit's top speed (a straight-line driver scores ~1.0), and the P1a gate share: arrived within
    1.5x the reference."""
    out = {}
    for v, name in enumerate(VERBS):
        sel = o["first_verb"] == v
        if not sel.any():
            continue
        ok = o["died"][sel] == 0 if name == "survive" else o["tasks_done"][sel] > 0
        out[f"{name}_agents"] = int(sel.sum())
        out[f"{name}_success"] = float(ok.mean())
        if name == "move_to" and speed is not None and "first_arrive_s" in o:
            t, d0 = o["first_arrive_s"][sel], o["first_d0"][sel]
            ref = np.maximum(d0 - tolerance, 0.5) / np.maximum(speed[sel], 0.1)
            arrived = t >= 0
            ratio = t[arrived] / ref[arrived]
            out["move_to_time_ratio_median"] = float(np.median(ratio)) if arrived.any() else float("nan")
            out["move_to_within_1_5x"] = float((arrived & (t <= 1.5 * ref)).mean())
        if name == "attack_area" and "area_kills" in o:                     # v2 readouts (kills per task, cleared)
            out["attack_area_kills_per_agent"] = float(o["area_kills"][sel].mean())
            out["attack_area_cleared_share"] = float(o["area_kills"][sel].sum() / max(1, o["area_enemies"][sel].sum()))
            t = o["first_arrive_s"][sel]
            out["attack_area_first_kill_s_median"] = float(np.median(t[t >= 0])) if (t >= 0).any() else float("nan")
        if name in ("kill_at", "engage_from") and "first_arrive_s" in o:
            t = o["first_arrive_s"][sel]
            out[f"{name}_time_s_median"] = float(np.median(t[t >= 0])) if (t >= 0).any() else float("nan")
        if name == "kill_at" and "target_hits" in o:
            out["kill_at_target_hits_per_agent"] = float(o["target_hits"][sel].mean())
            out["kill_at_accuracy"] = float(o["target_hits"][sel].sum() / max(1, o["shots"][sel].sum()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--steps", type=int, default=128, help="control steps per rollout (0.1 s each); also the BPTT length")
    ap.add_argument("--arch", choices=("fusion", "ego", "blind_mlp", "belief"), default="fusion",
                    help="fusion = task + embodiment + body + perception streams (ADR 0015); ego = the E4 policy; "
                         "blind_mlp = ablation: task + embodiment + body through an MLP, no perception")
    ap.add_argument("--one-side", action="store_true", help="spawn side 0 only (no enemies), e.g. P1a navigation")
    ap.add_argument("--p-move-to", type=float, default=0.0, help="share of agents given a MOVE_TO")
    ap.add_argument("--p-kill-at", type=float, default=0.0, help="share given a KILL_AT (a dummy 10-40 m away)")
    ap.add_argument("--p-engage-from", type=float, default=0.0,
                    help="share given an ENGAGE_FROM (a place 10-60 m away with a dummy 15-40 m from it); the rest SURVIVE")
    ap.add_argument("--p-attack-area", type=float, default=0.0,
                    help="share given an ATTACK_AREA (kill enemies inside a 5-15 m area 10-40 m away, centred on a "
                         "dummy; replaces KILL_AT with the first-person view)")
    ap.add_argument("--attack-min", type=float, default=10.0)
    ap.add_argument("--attack-max", type=float, default=40.0)
    ap.add_argument("--attack-radius-min", type=float, default=5.0)
    ap.add_argument("--attack-radius-max", type=float, default=15.0)
    ap.add_argument("--goal-log", action="store_true", help="MOVE_TO distance log-uniform (more short goals)")
    ap.add_argument("--kill-min", type=float, default=10.0)
    ap.add_argument("--kill-max", type=float, default=40.0)
    ap.add_argument("--engage-min", type=float, default=10.0)
    ap.add_argument("--engage-max", type=float, default=60.0)
    ap.add_argument("--dummies", type=int, default=0, help="passive enemy dummies (side 1; use with --one-side)")
    ap.add_argument("--task-pointer", action=argparse.BooleanOptionalAction, default=True,
                    help="fusion: flag the KILL_AT target's seen-unit token (the unit argument)")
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
    ap.add_argument("--aim-target", choices=("task", "nearest"), default="task",
                    help="aim shaping towards the task's target (KILL_AT target; ENGAGE_FROM: nearest seen enemy from "
                         "inside the area) or, as in E4, the nearest-in-angle seen enemy")
    ap.add_argument("--aim-rate", action=argparse.BooleanOptionalAction, default=True,
                    help="aim actions are swing rates (hold = 0) instead of absolute angles")
    ap.add_argument("--actions", choices=("body_arm", "crosshair", "legacy"), default="body_arm",
                    help="body_arm: arm (nothing/aim/trigger) + body (walk/run/crawl/stand/crouch/prone) choices "
                         "that decide which continuous actions count (M3 §3.1); crosshair: the same choices for the "
                         "first-person view (turn and look pitch are rates in every mode, aim = raise the sights "
                         "standing still, no aim offset or commitment); legacy: trigger/speed/stance + deadzone")
    ap.add_argument("--view", action=argparse.BooleanOptionalAction, default=False,
                    help="fusion: first-person view (96 x 48, 23 channels, CNN) instead of the seen-unit tokens, and a "
                         "minimap with teammates and the enemies in view (M3 §7); use with --actions crosshair")
    ap.add_argument("--deadzone", type=float, default=None,
                    help="move/turn/aim-rate deadzone (default: 0 with body_arm, 0.25 with legacy)")
    ap.add_argument("--init-std", type=float, nargs=5, default=None, help="initial action std: fwd left turn yaw pitch")
    ap.add_argument("--init-move", type=float, default=0.6,
                    help="initial mean of move fwd (0 = none); makes an untrained agent walk instead of jitter")
    ap.add_argument("--critic", choices=("own", "priv"), default="priv",
                    help="value input: own = the agent's GRU state; priv = + an all-round privileged map (training only)")
    ap.add_argument("--live-rows", action=argparse.BooleanOptionalAction, default=True,
                    help="run the policy only on live agent rows during rollouts (same results, much cheaper)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                    help="bf16 autocast for the encoders on CUDA (heads and log-probs stay fp32)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-warmup", type=int, default=0,
                    help="iterations of linear learning-rate warm-up from 1/N (a fresh Adam after --init-from into a "
                         "grown policy moves every new zero weight by ~lr at once: px7 smoke, KL 1.5 at it 1)")
    ap.add_argument("--lr-final", type=float, default=1.0,
                    help="learning rate at the last iteration, as a share of --lr (linear decay; 1 = constant)")
    ap.add_argument("--aim-command", action=argparse.BooleanOptionalAction, default=True,
                    help="body_arm: arm = aim is a committed aim command (direction), precision only while aimed (§3.1)")
    ap.add_argument("--ads-std", action="store_true",
                    help="its own action-noise head with the sights up (px9; user decision 2026-12-02)")
    ap.add_argument("--state-std", action=argparse.BooleanOptionalAction, default=True,
                    help="action noise from a head on the GRU state (off: one global noise level per action)")
    ap.add_argument("--mode-bonus", type=float, default=4.0,
                    help="body_arm: initial learnable bonus on the logit of the current body mode, so it persists (0 = off)")
    ap.add_argument("--disc-floor", type=float, default=0.0,
                    help="entropy floor: each discrete choice samples (1-f)*softmax + f*uniform over allowed options")
    ap.add_argument("--guide-eps", type=float, default=0.0,
                    help="guided aim exploration (ego/guide.py; crosshair): chance that a scripted aim takes over an "
                         "ATTACK_AREA agent's engagement opportunity, decayed linearly to --guide-eps-final over "
                         "--guide-iters, then held there")
    ap.add_argument("--guide-iters", type=int, default=200)
    ap.add_argument("--guide-eps-final", type=float, default=0.0,
                    help="guide chance kept after --guide-iters (px5: 0.05; px2-px4 decayed to 0)")
    ap.add_argument("--guide-bc", type=float, default=1.0,
                    help="copy-loss weight on guided segments that led to a hit, per step relative to a PPO step "
                         "(decays with the guide's chance)")
    ap.add_argument("--guide-steps", type=int, default=40, help="longest guided segment (control steps)")
    ap.add_argument("--guide-rearm", type=int, default=0,
                    help="> 0: a continuing engagement opportunity gives the guide another chance every N control "
                         "steps after a declined chance or a finished segment (0: one chance per opportunity, px2-px4)")
    ap.add_argument("--guide-imitate", choices=("hits", "all"), default="hits",
                    help="copy loss on guided segments that hit (default) or on every guided segment")
    ap.add_argument("--guide-trigger-w", type=float, default=1.0,
                    help="weight of the guide's trigger steps in the copy loss (they are ~5%% of its arm choices)")
    ap.add_argument("--attack-budget", type=float, default=0.0,
                    help="ATTACK_AREA v2: the task ends (to SURVIVE) after this many seconds (0 = with the episode)")
    ap.add_argument("--attack-end-cleared", action=argparse.BooleanOptionalAction, default=False,
                    help="ATTACK_AREA v2: the task ends when no live enemy is left inside the area")
    ap.add_argument("--simple-sights", action=argparse.BooleanOptionalAction, default=False,
                    help="crosshair: raise 0.3 s (no trigger meanwhile), then a fixed spread (no settle timer); a shot "
                         "drops the sights, raised again only once reloaded (user decision 2026-11-29)")
    ap.add_argument("--crouch-walk", action=argparse.BooleanOptionalAction, default=False,
                    help="body_arm / crosshair: a 7th body option, crouch walk (move crouched; user decision 2026-11-29)")
    ap.add_argument("--run-steer", action=argparse.BooleanOptionalAction, default=False,
                    help="body_arm / crosshair: running is forward only, steered by turning (two-wheeled robot); "
                         "move left doesn't count while running (user decision 2026-11-29)")
    ap.add_argument("--solid-bodies", action="store_true",
                    help="controlled soldiers can't walk into other units (as at walls); off: bodies shove apart")
    ap.add_argument("--strafe-speed", type=float, default=1.0,
                    help="speed share moving straight sideways or backwards (walk / crawl / crouch walk; 1 = no "
                         "penalty; user decision 2026-11-29: 0.6)")
    ap.add_argument("--ads-spread", type=float, default=1.0,
                    help="weapon spread multiplier with the sights up (crosshair; user decision 2026-11-29: 0.5)")
    ap.add_argument("--ads-turn-scale", type=float, default=1.0,
                    help="crosshair: turn and look-pitch rate factor once the sights are up (user decision 2026-11-29, "
                         "px6: 1/6, turn 9 -> 1.5 rad/s, look pitch 1.5 -> 0.25 rad/s; 1 = off)")
    ap.add_argument("--aim-aux", type=float, default=0.0,
                    help="weight of the point-at-target side task (training only; user decision 2026-11-29, px6): "
                         "from the GRU state, predict the nearest seen enemy's offset from the crosshair, whether it is "
                         "in view and whether the crosshair is on it (guide.aim_labels); 0 = off")
    ap.add_argument("--minimap", action=argparse.BooleanOptionalAction, default=True,
                    help="--view: the minimap as an input (px7, user decision 2026-12-01: --no-minimap, view only)")
    ap.add_argument("--task-channel", action=argparse.BooleanOptionalAction, default=True,
                    help="--view: the view's task-area channel (px7: --no-task-channel)")
    ap.add_argument("--d", type=int, default=128, help="fusion: token width")
    ap.add_argument("--hidden", type=int, default=256, help="fusion: GRU (belief) size, also the heads' input")
    ap.add_argument("--layers", type=int, default=2, help="fusion: transformer layers")
    ap.add_argument("--heads", type=int, default=4, help="fusion: attention heads")
    ap.add_argument("--summary-tokens", type=int, default=1,
                    help="fusion: tokens read out of the transformer into the GRU ([CLS] + n - 1 more)")
    ap.add_argument("--belief-aux", type=float, default=0.0,
                    help="weight of the decodable-belief loss (training only; user decision 2026-12-01, px7): from "
                         "the GRU state, decode the 80 x 80 m map around the agent (terrain where it has looked this "
                         "episode, remembered enemies; ego/belief.py); needs --view; 0 = off")
    ap.add_argument("--queries", type=int, default=3, help="belief: learned action queries")
    ap.add_argument("--slots", type=int, default=0,
                    help="belief: unit-slot tokens (px9; user decision 2026-12-02; 0 = none)")
    ap.add_argument("--policy-layers", type=int, default=2, help="belief: the action queries' attention layers")
    ap.add_argument("--feat", type=int, default=512, help="belief: policy feature size (the heads' input)")
    ap.add_argument("--teacher", default=None, metavar="CKPT",
                    help="a FusionPolicy checkpoint that labels every step with its action distribution (px8: px6); "
                         "with --pretrain it also acts")
    ap.add_argument("--distill", type=float, default=0.0, help="weight of the KL to the teacher's actions")
    ap.add_argument("--distill-iters", type=int, default=200,
                    help="RL iterations over which --distill decays linearly to 0 (constant during --pretrain)")
    ap.add_argument("--distill-sights", type=float, default=0.0,
                    help="a permanent KL to the teacher on the steps with the sights up (fine aim), added to the "
                         "decaying --distill (px8b: px8's fine aim fell once the KL ended; M3 E6)")
    ap.add_argument("--pretrain", type=int, default=0,
                    help="belief: first iterations with the teacher acting: no policy gradient, only the belief's map "
                         "loss, the KL to the teacher and the value (user decision 2026-12-01)")
    ap.add_argument("--belief-lr", type=float, default=3e-4, help="belief: its own optimiser's learning rate")
    ap.add_argument("--unit-targets", choices=("all", "seen"), default="all",
                    help="belief: moving units in the map targets: every live unit, or only units the agent has had in "
                         "its sight list this episode (by the sim's unit id; a label only, never an input; user decision "
                         "2026-12-01: seen), each at its true position now")
    ap.add_argument("--belief-frac", type=float, default=1.0, help="belief: share of the rows replayed per update")
    ap.add_argument("--ent-body", type=float, default=None,
                    help="entropy-bonus coefficient of the body choice (body_arm / crosshair; default: the discrete "
                         "one, 0.01). Lower keeps the body choice from drifting to uniform where no reward shapes it "
                         "(px1: 65%% of ATTACK_AREA time in stance changes); the entropy floor still applies")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch-rows", type=int, default=96,
                    help="rows per PPO minibatch; at --steps 128 the fusion policy + privileged critic peak at "
                         "~11 GiB with 64 rows (1024 agents, RTX 4060 Ti)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--run", default="runs/ego")
    ap.add_argument("--init-from", default=None, metavar="CKPT",
                    help="start from this checkpoint's policy (and optimiser, if saved), e.g. the previous goal stage")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=20)
    args = ap.parse_args()
    if args.deadzone is None:
        args.deadzone = 0.0 if args.actions in ("body_arm", "crosshair") else 0.25
    if args.view and (args.arch not in ("fusion", "belief") or not args.live_rows):
        ap.error("--view needs --arch fusion or belief and --live-rows")
    if args.guide_eps > 0 and not (args.actions == "crosshair" and args.arch in ("fusion", "belief")):
        ap.error("--guide-eps needs --actions crosshair and --arch fusion (task features)")
    if (args.crouch_walk or args.run_steer) and not (args.actions in ("body_arm", "crosshair") and args.arch in ("fusion", "belief")):
        ap.error("--crouch-walk / --run-steer need --actions body_arm or crosshair and --arch fusion")
    if args.arch == "belief" and not (args.view and args.actions == "crosshair" and args.live_rows):
        ap.error("--arch belief needs --view --actions crosshair --live-rows")
    if (args.pretrain > 0 or args.distill > 0 or args.distill_sights > 0) and not args.teacher:
        ap.error("--pretrain / --distill / --distill-sights need --teacher")
    if args.belief_aux > 0 and not args.view:
        ap.error("--belief-aux needs --view (the seen cells come from the rendered view)")
    if args.actions == "body_arm" and not args.aim_rate:
        ap.error("--actions body_arm needs --aim-rate (aim = swing rates; arm 'nothing' holds the weapon)")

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
    pkw = {"critic": args.critic, "init_move": args.init_move, "actions": args.actions, "disc_floor": args.disc_floor,
           "mode_bonus": args.mode_bonus if args.actions in ("body_arm", "crosshair") else 0.0,
           "aim_command": args.actions == "body_arm" and args.aim_command, "state_std": args.state_std}
    if args.arch in ("fusion", "belief"):
        pkw["task_pointer"] = args.task_pointer and not args.view
        pkw["view"] = args.view
        pkw["simple_sights"] = args.simple_sights
        pkw["aim_aux"] = args.aim_aux > 0
        pkw["crouch_walk"] = args.crouch_walk
        pkw["run_steer"] = args.run_steer
        pkw["ads_std"] = args.ads_std
        pkw.update(d=args.d, hidden=args.hidden, layers=args.layers, heads=args.heads, minimap=args.minimap,
                   task_channel=args.task_channel, summary=args.summary_tokens, belief=args.belief_aux > 0)
    if args.arch == "belief":
        pkw.update(queries=args.queries, policy_layers=args.policy_layers, feat=args.feat, slots=args.slots)
    if args.init_std:
        pkw["init_std"] = tuple(args.init_std)
    from .belief_policy import BeliefPolicy
    Policy = {"fusion": FusionPolicy, "ego": EgoPolicy, "blind_mlp": BlindMlpPolicy, "belief": BeliefPolicy}[args.arch]
    policy = Policy(L["unit_types"], **pkw).to(device)
    policy.amp = args.amp
    all_rows = torch.arange(R, device=device)

    def priv_of(ob, static):
        if args.critic != "priv":
            return None
        return critic_maps(static, ob["pose"], ob["self"], ob["agent"], all_rows, world_wh)
    is_belief = args.arch == "belief"
    if is_belief:
        from . import belief_map
        belief_map.UNIT_TARGETS = args.unit_targets
    opt = torch.optim.Adam([p for k, p in policy.named_parameters() if not k.startswith("bel.")], lr=args.lr, eps=1e-5)
    opt_b = torch.optim.Adam(policy.bel.parameters(), lr=args.belief_lr, eps=1e-5) if is_belief else None
    if args.init_from and is_belief:
        ck = torch.load(args.init_from, map_location=device)
        if "bel.gate.weight" in ck["policy"]:                 # a belief checkpoint: resume
            from .belief_policy import load_compat
            redone = load_compat(policy, ck["policy"])        # new layers start fresh; decoders keep old channels
            if "opt" in ck and not any(not k.startswith("bel.") for k in redone):
                opt.load_state_dict(ck["opt"])                # (new policy parameters: a fresh Adam, --lr-warmup)
            if "opt_b" in ck and not redone:
                opt_b.load_state_dict(ck["opt_b"])
            if redone:
                print(f"init: new (changed shape): {', '.join(redone)}; belief optimiser state not loaded", flush=True)
        else:                                                 # a FusionPolicy (px6): its encoders
            notes = load_encoders(policy, ck["policy"])
            print("init: encoders from the checkpoint:\n  " + "\n  ".join(notes), flush=True)
        print(f"init from {args.init_from} (iteration {ck['iter']})", flush=True)
    elif args.init_from:
        ck = torch.load(args.init_from, map_location=device)
        sd, widened = widen_body_choice(policy, ck["policy"])
        fresh = []
        if args.arch == "fusion":                             # new heads, wider / view-only policy (grow_state)
            sd, fresh = grow_state(policy, sd)
        policy.load_state_dict(sd)
        if fresh:
            print("init: grown from the checkpoint; optimiser state not loaded:\n  " + "\n  ".join(fresh), flush=True)
        if "opt" in ck and not widened and not fresh:
            opt.load_state_dict(ck["opt"])
        if widened:
            print("init: widened the 6-option body choice to 7 (crouch walk); optimiser state not loaded", flush=True)
        print(f"init from {args.init_from} (iteration {ck['iter']})", flush=True)
    cfg = PPOConfig(lr=args.lr, epochs=args.epochs, minibatch_rows=args.minibatch_rows, ent_coef_body=args.ent_body)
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

    raw_obs = {}

    def observe():
        raw = to_torch(env.obs, device)
        raw_obs.update(raw)
        o = build(raw)
        o["type"] = o["type"] * type_keep.long()
        return o

    guide = None
    if args.guide_eps > 0:
        from .guide import AimGuide
        guide = AimGuide(R, device, dt=0.1 * env_cfg.control_ticks / 2, max_steps=args.guide_steps, seed=args.seed, rearm=args.guide_rearm,
                         settle_s=0.0 if args.simple_sights else 1.2,
                         ads_turn_scale=args.ads_turn_scale)
    teacher, h_t = None, None
    if args.teacher:
        from types import SimpleNamespace
        from .eval_tasks import policy_kwargs
        tck = torch.load(args.teacher, map_location=device)
        teacher = FusionPolicy(L["unit_types"], **policy_kwargs(SimpleNamespace(**tck["args"]))).to(device)
        teacher.load_state_dict(tck["policy"])
        teacher.eval()
        teacher.amp = args.amp
        h_t = teacher.initial_state(R, device)
        print(f"teacher {args.teacher} (iteration {tck['iter']})", flush=True)
    maps = None
    tracker = None
    if args.belief_aux > 0:
        from .belief import BeliefTracker
        tracker = BeliefTracker(R, tuple(static.shape[-2:]), world_wh, device)
    if is_belief:                                             # (the trackers need the entity count)
        observe()
        from .belief import BeliefTracker
        from .belief_map import MapTargets
        b_tracker = BeliefTracker(R, tuple(static.shape[-2:]), world_wh, device)
        maps = MapTargets(R, int(raw_obs["entities"].shape[0]), device, slots=args.slots)
    ob = observe()
    for it in range(1, args.iters + 1):
        t0 = time.time()
        frac = (it - 1) / max(1, args.iters - 1)
        for g in opt.param_groups:                       # linear learning-rate decay to lr * lr_final
            g["lr"] = args.lr * (1.0 - (1.0 - args.lr_final) * frac) * (min(1.0, it / args.lr_warmup)
                                                                         if args.lr_warmup > 0 else 1.0)
        w_aim = args.w_aim * (max(0.0, 1.0 - (it - 1) / args.aim_anneal) if args.aim_anneal > 0 else 1.0)
        pretraining = it <= args.pretrain
        rl_it = it - args.pretrain
        d_coef = (args.distill if pretraining else
                  args.distill * max(0.0, 1.0 - (rl_it - 1) / max(1, args.distill_iters)))
        g_eps = (args.guide_eps_final + (args.guide_eps - args.guide_eps_final)
                 * max(0.0, 1.0 - (it - 1) / max(1, args.guide_iters))) if guide is not None else 0.0
        g_hits = 0.0
        shaped_sum = 0.0
        ro = Rollout(h0=torch.empty(0))
        ro.statics.append(static)
        sid = 0
        tot = {k: 0 for k in ("shots", "hits", "kills", "friendly_kills", "deaths")}
        act_stats = {"trigger": 0.0, "stance_change": 0.0, "run": 0.0, "crawl": 0.0, "stand": 0.0, "crouch": 0.0, "prone": 0.0,
                     "speed": 0.0, "sees_enemy": 0.0, "aim_err_deg": 0.0, "aim_still": 0.0, "can_fire": 0.0,
                     "changing_stance": 0.0, "n": 0.0, **{f"task_{v}": 0.0 for v in VERBS},
                     "mt_speed": 0.0, "mt_prone": 0.0, "mt_run": 0.0, "mt_changing_stance": 0.0, "mt_n": 0.0,
                     "mt_bump_terrain": 0.0, "mt_bump_unit": 0.0, "mt_bump_blocked": 0.0,
                     "aiming": 0.0, "aimed": 0.0, "kill_at_n": 0.0, "kill_at_aim_err_deg": 0.0,
                     "kill_at_target_seen": 0.0, "kill_at_aiming": 0.0}
        done0 = int(np.array(env.outcome["tasks_done"]).sum())
        arrivals = 0
        n_err = 0.0
        for t in range(args.steps):
            keep = (prev_valid & ~prev_done).float()[:, None]
            h = h * keep
            if t == 0:
                ro.h0 = h.clone()
                if maps is not None and args.slots:           # unit-slot label state at the rollout start (px9)
                    ro.slot0 = {"last_ent": maps.last_ent.clone(), "last_xy": maps.last_xy.clone(),
                                "assign": maps.assign.clone()}
            if teacher is not None:                           # the teacher labels (and in pre-training acts)
                h_t = h_t * keep
                c_t, d_t, _, _, h_t = teacher.act_live(ob, static, h_t, world_wh, geo)
                tm, ts, tl = teacher.last_dist
                ti = teacher.last_idx
                for k, v in (("t_mu", tm), ("t_std", ts), ("t_logits", torch.cat(tl, -1))):
                    full = torch.ones(R, v.shape[1], device=device) if k == "t_std" else \
                        torch.zeros(R, v.shape[1], device=device)
                    full[ti] = v.float()
                    ro.extra.setdefault(k, []).append(full)
                ro.extra.setdefault("t_sights", []).append((ob["arm"][:, 1] > 0.5).float())
            if args.live_rows:
                cont, disc, logp, value, h = policy.act_live(ob, static, h, world_wh, geo)
                if maps is not None:                          # belief-token targets of this step (training only)
                    vidx, view = policy.last_view
                    b_tracker.update(vidx, ob, view)
                    tnow = b_tracker.t - 1
                    maps.see(vidx, raw_obs["sight"].reshape(R, -1), tnow, raw_obs["entities"])
                    tail = h[vidx, -11:]
                    tsk = ob["task"][vidx]
                    p = ob["pose"][vidx]
                    c_, s_ = torch.cos(p[:, 2]), torch.sin(p[:, 2])
                    anchor = torch.stack([p[:, 0] + tsk[:, 0] * c_ - tsk[:, 1] * s_,
                                          p[:, 1] + tsk[:, 0] * s_ + tsk[:, 1] * c_], -1)
                    from .belief_map import COARSE, FINE
                    tg = maps.build(vidx, tail[:, 0:3], {FINE: tail[:, 6:8].round().long(),
                                                         COARSE: tail[:, 8:10].round().long()},
                                    b_tracker, tnow, static, world_wh, raw_obs["entities"], vidx >= R // 2,
                                    p[:, :2], ob["task_verb"][vidx], anchor, tsk[:, 3] * 10.0)
                    if args.slots:                            # unit slots (px9): the labels are made in the replay
                        maps.slot_targets(vidx, tail[:, 0:3], policy.slots_of(h[vidx])[1], raw_obs["entities"],
                                          vidx >= R // 2, p[:, :2], tnow)     # (keeps the label state going)
                        ro.slot_steps.append((raw_obs["entities"].clone(), raw_obs["sight"].reshape(R, -1).clone(),
                                              tnow))
                    for k, v in tg.items():
                        full = torch.zeros(R, *v.shape[1:], dtype=v.dtype, device=device)
                        full[vidx] = v
                        ro.extra.setdefault(k, []).append(full)
                if pretraining:                               # the teacher acts; its actions are stored
                    cont, disc, logp = c_t, d_t, torch.zeros_like(logp)
                if tracker is not None:                       # belief targets of this step (training only)
                    vidx, view = policy.last_view
                    tracker.update(vidx, ob, view)
                    packed = torch.full((R, 40, 40), 127, dtype=torch.uint8, device=device)
                    packed[vidx] = tracker.targets(vidx, ob["pose"][vidx])
                    ro.belief.append(packed)
            else:
                crops = crop_maps(static, ob["pose"], world_wh, geo)
                cont, disc, logp, value, h = policy.act(ob, crops, h, priv=priv_of(ob, static))
            scripted = None
            if guide is not None:
                cont, disc, scripted = guide(ob, cont, disc, g_eps)
            cont_np = cont.clamp(-1, 1).float().cpu().numpy().reshape(2, S, 5)
            disc_np = policy.actions.to_env(disc, ob).cpu().numpy().reshape(2, S, 3).astype(np.int32)
            info = env.step(np.ascontiguousarray(cont_np), np.ascontiguousarray(disc_np))
            reward = torch.from_numpy(np.array(env.reward).reshape(R)).to(device)
            done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(device)
            over = info["episode_over"]
            if guide is not None:
                g_hits += float((reward[scripted] >= 0.05).sum())
                guide.reset_rows(done | torch.full_like(done, bool(over)))
            if tracker is not None:
                tracker.reset_rows(done)
                if over:
                    tracker.new_episode()
            if maps is not None:
                b_tracker.reset_rows(done)
                maps.reset_rows(done)
                if over:
                    b_tracker.new_episode()
            if over:
                out = episode_outcome(env, ep_agents)
                episode += 1
                emit("episode", iter=it, episode=episode, seed=ep_seed, ticks=info["tick"], **out)
                tasks = ", ".join(f"{v} {out[v + '_success']:.2f} of {out[v + '_agents']}" for v in VERBS
                                  if v + "_agents" in out)
                if "move_to_within_1_5x" in out:
                    tasks += (f" (within 1.5x the reference time {out['move_to_within_1_5x']:.2f}, "
                              f"median time ratio {out['move_to_time_ratio_median']:.2f})")
                print(f"  episode {episode}: kills/agent {out['kills_per_agent']:.2f}, survived "
                      f"{out['survived']:.2f}, with a kill {out['share_with_kill']:.2f}, accuracy "
                      f"{out['accuracy']:.3f} | task success: {tasks}", flush=True)
                arrivals += int(np.array(env.outcome["tasks_done"]).sum()) - done0
                done0 = 0
                ep_seed += 1
                env.reset(ep_seed)
                type_keep = new_type_keep()
            ob_next = observe()
            if maps is not None and over:
                maps.new_episode(int(raw_obs["entities"].shape[0]))
            if w_aim > 0:
                pot = task_aim_potential if args.aim_target == "task" else aim_potential
                phi = pot(ob)
                phi_next = pot(ob_next) * (~done).float()
                shaped = w_aim * (cfg.gamma * phi_next - phi) * ob["agent"].float()
                reward = reward + shaped
                shaped_sum += float(shaped.sum())
            ro.add(ob, sid, cont, disc, logp, value, reward, done, policy.actions.decision(ob, disc), scripted)
            for k in tot:
                tot[k] += sum(info[k])
            # behaviour statistics over live agents
            a = ob["agent"]
            n = a.float().sum()
            if n > 0:
                act_stats["n"] += float(n)
                flags = policy.actions.stats(disc, ob)
                for k in ("trigger", "stance_change", "run", "crawl"):
                    act_stats[k] += float(flags[k][a].sum())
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
                act_stats["aiming"] += float(ob["arm"][a, 0].sum())     # in an aim commitment (aim_command)
                act_stats["aimed"] += float(ob["arm"][a, 1].sum())
                if "task" in ob:                                         # KILL_AT: aim at the target itself
                    terr, _, tseen = task_aim_error(ob)
                    ka = a & (ob["task_verb"] == VERBS.index("kill_at")) if "kill_at" in VERBS else a & False
                    act_stats["kill_at_n"] += float(ka.sum())
                    act_stats["kill_at_aim_err_deg"] += float(terr[ka].sum()) * 57.2958
                    act_stats["kill_at_target_seen"] += float(tseen[ka].sum())
                    act_stats["kill_at_aiming"] += float(ob["arm"][ka, 0].sum())
                for v, name in enumerate(VERBS):
                    act_stats[f"task_{name}"] += float((ob["task_verb"][a] == v).sum())
                # the same over MOVE_TO agent-steps only: the rest (after arrival, SURVIVE) dilutes them by episode phase
                mt = ob["task_verb"][a] == VERBS.index("move_to")
                act_stats["mt_n"] += float(mt.sum())
                act_stats["mt_speed"] += float((st[:, 1:3] * 5.0).norm(dim=-1)[mt].sum())
                act_stats["mt_prone"] += float(st[mt, 5].sum())
                act_stats["mt_run"] += float(flags["run"][a][mt].sum())
                act_stats["mt_changing_stance"] += float((~fd[:, 2])[mt].sum())
                # contacts of this step (BodyEnv bumps: 1 terrain, 2 unit, 4 blocked; user decision 2026-12-02)
                bm = torch.from_numpy(np.array(env.outcome["bumps"]).reshape(R).astype(np.int64)).to(device)[a]
                for bit, k in ((1, "terrain"), (2, "unit"), (4, "blocked")):
                    act_stats[f"mt_bump_{k}"] += float(((bm & bit) > 0)[mt].sum())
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
        if args.live_rows:
            _, _, _, last_value, _ = policy.act_live(ob, static, hk, world_wh, geo)
        else:
            _, _, _, last_value, _ = policy.act(ob, crop_maps(static, ob["pose"], world_wh, geo), hk,
                                                priv=priv_of(ob, static))
        t_roll = time.time() - t0
        stats = ppo_update(policy, opt, ro, last_value, cfg, world_wh, geo,
                           bc_coef=args.guide_bc * g_eps / args.guide_eps if guide is not None else 0.0,
                           imitate_all=args.guide_imitate == "all", trigger_w=args.guide_trigger_w,
                           aux_coef=args.aim_aux, belief_coef=args.belief_aux, pg_coef=0.0 if pretraining else 1.0,
                           distill_coef=d_coef, belief_opt=opt_b, belief_frac=args.belief_frac,
                           distill_sights=args.distill_sights)
        stats["distill_coef"] = d_coef
        stats["pretraining"] = float(pretraining)
        if guide is not None:
            stats.update(guide_eps=g_eps, guided_hits_per_agent_min=g_hits / max(stats["samples"] / 600.0, 1e-6))
        if device.type == "cuda":
            stats["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        h = h.detach()
        n = max(1.0, act_stats.pop("n"))
        n_mt = act_stats.pop("mt_n")
        n_ka = max(1.0, act_stats.pop("kill_at_n"))
        ka_stats = {k: act_stats.pop(k) / n_ka for k in ("kill_at_aim_err_deg", "kill_at_target_seen", "kill_at_aiming")}
        mt_stats = {k: act_stats.pop(k) / max(1.0, n_mt) for k in ("mt_speed", "mt_prone", "mt_run", "mt_changing_stance",
                                                                   "mt_bump_terrain", "mt_bump_unit", "mt_bump_blocked")}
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
        rate["arrivals_per_move_to_min"] = arrivals / max(n_mt / 600.0, 1e-6)  # per agent-minute spent in MOVE_TO
        dt = time.time() - t0
        emit("iter", iter=it, rollout_s=t_roll, total_s=dt, **stats, **beh, **mt_stats, **ka_stats, **rate)
        print(f"it {it:4d} | {stats['samples']:6d} samples {stats['samples'] / dt:6.0f}/s | ret {stats['mean_return']:+.3f} "
              f"| kl {stats['approx_kl']:.4f} ev {stats['explained_var']:+.2f} | shots/min {rate['shots_per_agent_min']:.1f} acc {rate['accuracy']:.3f} "
              f"kills/min {rate['kills_per_agent_min']:.3f} | trig {beh['trigger']:.2f} run {beh['run']:.2f} "
              f"prone {beh['prone']:.2f} speed {beh['speed']:.2f} sees {beh['sees_enemy']:.2f} "
              f"aim_err {beh['aim_err_deg']:.0f}deg still {beh['aim_still']:.2f}s can_fire {beh['can_fire']:.2f} "
              f"changing {beh['changing_stance']:.2f} | move_to {beh['task_move_to']:.2f} "
              f"arrivals/min {rate['arrivals_per_agent_min']:.2f} | in MOVE_TO: speed {mt_stats['mt_speed']:.2f} "
              f"prone {mt_stats['mt_prone']:.2f} changing {mt_stats['mt_changing_stance']:.2f} "
              f"arrivals/min {rate['arrivals_per_move_to_min']:.2f} into terrain/unit {mt_stats['mt_bump_terrain']:.3f}/"
              f"{mt_stats['mt_bump_unit']:.3f} blocked {mt_stats['mt_bump_blocked']:.3f}"
              + (f" | guide eps {g_eps:.3f} guided {stats['guided']:.3f} imitated {stats['imitated']:.3f} "
                 f"bc {stats['bc_loss']:.3f} hits {g_hits:.0f}" if guide is not None else "")
              + (f" | aux {stats['aux_loss']:.3f} yaw_err {stats['aux_yaw_err_deg']:.1f}deg "
                 f"side<5 {stats['aux_side_near']:.2f} on_acc {stats['aux_on_acc']:.3f}" if "aux_loss" in stats else "")
              + (f" | belief cls {stats['belief_class_loss']:.3f} en {stats['belief_enemy_loss']:.3f} acc now "
                 f"{stats['belief_acc_0_0']:.2f} (base {stats['belief_base_0_0']:.2f}) 1-5s "
                 f"{stats['belief_acc_11_50']:.2f} ({stats['belief_base_11_50']:.2f}) >5s {stats['belief_acc_51_126']:.2f} "
                 f"({stats['belief_base_51_126']:.2f}) obst>5s {stats['belief_obst_recall_51_126']:.2f} enemy "
                 f"r {stats['belief_enemy_recall']:.2f} p {stats['belief_enemy_precision']:.2f}"
                 if "belief_class_loss" in stats else "")
              + (f" | {'PRE ' if pretraining else ''}distill {d_coef:.2f} kl {stats.get('distill_kl', 0.0):.3f} sights {stats.get('distill_kl_sights', 0.0):.3f}"
                 if teacher is not None else "")
              + (f" | map fine terrain {stats['belief_fine_terrain']:.3f} acc now {stats['map_fine_acc_now']:.2f} "
                 f"({stats['map_fine_base_now']:.2f}) 1-5s {stats['map_fine_acc_1to5s']:.2f} "
                 f"({stats['map_fine_base_1to5s']:.2f}) >5s {stats['map_fine_acc_gt5s']:.2f} "
                 f"({stats['map_fine_base_gt5s']:.2f}) balanced acc now/>5s {stats['map_fine_balacc_now']:.2f}/"
                 f"{stats['map_fine_balacc_gt5s']:.2f} bldg/wall/hedge now {stats['map_fine_building_now']:.2f}/"
                 f"{stats['map_fine_wall_now']:.2f}/{stats['map_fine_hedge_now']:.2f} "
                 f"| units mate p occ/empty {stats['units_mate_p_occ']:.2f}/{stats['units_mate_p_empty']:.3f} "
                 f"ece {stats['units_mate_ece']:.3f} enemy p now/<5s/older/never {stats['units_enemy_age0_p']:.2f}/"
                 f"{stats['units_enemy_age1_p']:.2f}/{stats['units_enemy_age2_p']:.2f}/{stats['units_enemy_age3_p']:.2f} "
                 f"empty {stats['units_enemy_p_empty']:.3f} ece {stats['units_enemy_ece']:.3f} sigma now/older "
                 f"{stats['units_enemy_age0_sig']:.2f}/{stats['units_enemy_age2_sig']:.2f} vel err/still mate "
                 f"{stats['units_mate_verr']:.2f}/{stats['units_mate_still']:.2f} enemy "
                 f"{stats['units_enemy_verr']:.2f}/{stats['units_enemy_still']:.2f} "
                 f"| coarse acc >5s {stats['map_coarse_acc_gt5s']:.2f} ({stats['map_coarse_base_gt5s']:.2f}) "
                 f"area r/p {stats['map_coarse_area_recall']:.2f}/{stats['map_coarse_area_precision']:.2f}"
                 if "map_fine_acc_now" in stats else "")
              + (f" | offset err m (vs cell centre) mate {stats['units_mate_oerr']:.2f} ({stats['units_mate_ocen']:.2f}) "
                 f"enemy {stats['units_enemy_oerr']:.2f} ({stats['units_enemy_ocen']:.2f})"
                 if "units_mate_oerr" in stats else "")
              + (f" | slots/row {stats['slots_per_row']:.1f} exist p {stats['slots_has_p']:.2f}/{stats['slots_free_p']:.2f} "
                 f"side {stats['slots_side_acc']:.2f} pos err m now/<5s/older {stats['slots_now_err']:.2f}/"
                 f"{stats['slots_lt5s_err']:.2f}/{stats['slots_older_err']:.2f} (last seen {stats['slots_now_last']:.2f}/"
                 f"{stats['slots_lt5s_last']:.2f}/{stats['slots_older_last']:.2f}) within 2 m {stats['slots_now_in2']:.2f}/"
                 f"{stats['slots_lt5s_in2']:.2f}/{stats['slots_older_in2']:.2f} sigma {stats['slots_now_sig']:.2f}/"
                 f"{stats['slots_lt5s_sig']:.2f}/{stats['slots_older_sig']:.2f} mate vel err {stats['slots_mate_verr']:.2f} "
                 f"(still {stats['slots_mate_still']:.2f})"
                 if "slots_per_row" in stats else ""),
              flush=True)
        if it % args.save_every == 0 or it == args.iters:
            ck = {"iter": it, "policy": policy.state_dict(), "opt": opt.state_dict(), "args": vars(args), "layout": L}
            if opt_b is not None:
                ck["opt_b"] = opt_b.state_dict()
            torch.save(ck, run / f"ckpt_{it:04d}.pt")
            torch.save(ck, run / "latest.pt")


if __name__ == "__main__":
    main()
