# Swarmfront: notes for Claude Code

WWII RTS platform: headless deterministic C++20 sim (`core/`), Godot 4 client (`game/`), GDExtension (`gdext/`),
Python bindings + RL (`python/`, nanobind, uv venv, torch). Build, test and training commands: `README.md`.
Docs start at `docs/00_overview/01_PROJECT_OVERVIEW.md`; `docs/` is a symlink to a Dropbox folder on the main
machine (a plain copy elsewhere), not tracked by git.

## Current work: M3 embodied agents (`docs/01_milestones/03_EMBODIED_AGENTS.md`)
- Goal: one batched shared generalist policy controlling every soldier individually from its own perception,
  directed by tasks from the player or a commander AI (ADR 0015).
- Env: `sf.BodyEnv` (`core/src/body_env.cpp`): per-agent tasks (`SURVIVE` default, `MOVE_TO`), per-task reward
  rows, geodesic goal distance, embodiment descriptor. Trainer: `python -m swarmfront_rl.ego.train`
  (`python/swarmfront_rl/ego/`); policy `FusionPolicy` (`ego/fusion.py`): perception, task, embodiment and body
  streams with separate encoders, joined only in a fusion transformer.
- Training plan (M3 §6): tasks mixed early in one network (user decision 2026-11-28): every task enters the mix as
  soon as the env supports it (now `MOVE_TO`, `SURVIVE`, `KILL_AT`, `ENGAGE_FROM` vs passive dummies; run `mix1`),
  gates are readouts, an entropy floor keeps action options alive; self-play (P2) later.
- Perception: own eye-height sight as tokens + map crop masked to the 120° field of view (+5 m all round).
  Pixel perception / distillation is optional (ADR 0014, M3 §7).
- Critic: GRU state + privileged all-round 80 × 80 m map with all units (`--critic priv`, training only; M3 §5).
  The actor never reads privileged state.
- Status and run results are kept in the M3 doc: E4 (self-play runs `ego1` … `ego4`, aiming didn't emerge), E5 (P0–P4).

## Standing decisions (from the user)
- Aim direction and trigger are actions; nothing auto-fires for controlled units.
- Actions: a body choice (walk/run/crawl/stand/crouch/prone; no "keep", but a learnable current-mode logit bonus,
  +4 at start) and an arm choice (nothing/aim/trigger) gate the
  continuous move / turn / aim values; masked heads get no gradient; no deadzone; turn only with arm = nothing, no aim
  on the move, firing on the move allowed (M3 §3.1, `ego/actions.py`). Arm = aim is a committed aim command (a
  direction; the env swings and holds until settled; no decisions meanwhile, credited via GAE λ = 1); precision only
  while aimed (hip fire otherwise); state-dependent action noise.
- Ego-centric RL: each agent is rewarded and judged on its own; no team reward terms (ADR 0013).
- Rewards are designed per task instruction: each verb has its own terms (e.g. the default `SURVIVE` gets no
  geodesic progress term) (ADR 0015). The initial weights in M3 §4 are confirmed for P1a (2026-11-27); later rows still need confirmation.
- Infantry only for now; vehicles and aircraft later.
- No friendly fire: a teammate in the line of fire blocks the round unharmed; HE splash spares the own side.
- No scripted, random or heuristic *agent* opponents; passive dummies as task scenery are fine.
- Keep the survival bonus (the `alive` term of the `SURVIVE` row) for now; tune it later.
- Reward or action-design changes: propose with evidence and ask first.
- Ignore the M2 S1 curriculum and league.
- Commit only when the user asks.
- Keep the docs and the M3 checklist in sync with code changes.

## Checks
- C++: `cmake --build build && ./build/tests/sf_tests`
- Python: `PYTHONPATH=python .venv/bin/python -m pytest -q`
