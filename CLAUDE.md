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
- Training plan: phases P0–P4 (M3 §6): skills first (P1a `MOVE_TO`, P1b kill tasks vs dummies, P1c survival), then
  all tasks combined in self-play (P2), in one network with a gated task mix. P0 (plumbing) under way.
- Perception: own eye-height sight as tokens + map crop masked to the 120° field of view (+5 m all round).
  Pixel perception / distillation is optional (ADR 0014, M3 §7).
- Critic: GRU state + privileged all-round 80 × 80 m map with all units (`--critic priv`, training only; M3 §5).
  The actor never reads privileged state.
- Status and run results are kept in the M3 doc: E4 (self-play runs `ego1` … `ego4`, aiming didn't emerge), E5 (P0–P4).

## Standing decisions (from the user)
- Aim direction and trigger are actions; nothing auto-fires for controlled units.
- Ego-centric RL: each agent is rewarded and judged on its own; no team reward terms (ADR 0013).
- Rewards are designed per task instruction: each verb has its own terms (e.g. the default `SURVIVE` gets no
  geodesic progress term) (ADR 0015). The initial weights in M3 §4 are a proposal awaiting confirmation.
- Infantry only for now; vehicles and aircraft later.
- No scripted, random or heuristic *agent* opponents; passive dummies as task scenery are fine.
- Keep the survival bonus (the `alive` term of the `SURVIVE` row) for now; tune it later.
- Reward or action-design changes: propose with evidence and ask first.
- Ignore the M2 S1 curriculum and league.
- Commit only when the user asks.
- Keep the docs and the M3 checklist in sync with code changes.

## Checks
- C++: `cmake --build build && ./build/tests/sf_tests`
- Python: `PYTHONPATH=python .venv/bin/python -m pytest -q`
