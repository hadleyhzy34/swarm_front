# Swarmfront: notes for Claude Code

WWII RTS platform: headless deterministic C++20 sim (`core/`), Godot 4 client (`game/`), GDExtension (`gdext/`),
Python bindings + RL (`python/`, nanobind, uv venv, torch). Build, test and training commands: `README.md`.
Docs start at `docs/00_overview/01_PROJECT_OVERVIEW.md`; `docs/` is a symlink to a Dropbox folder on the main
machine (a plain copy elsewhere), not tracked by git.

## Current work: M3 embodied agents (`docs/01_milestones/03_EMBODIED_AGENTS.md`)
- Goal: one batched shared policy controlling every soldier individually from its own perception; later units are
  directed by tasks from the player or a commander AI.
- Env: `sf.BodyEnv` (`core/src/body_env.cpp`). Trainer: `python -m swarmfront_rl.ego.train` (`python/swarmfront_rl/ego/`).
- Perception: own eye-height sight as tokens + map crop masked to the 120° field of view (+5 m all round).
  Pixel perception / distillation is optional (ADR 0014, M3 §7).
- Critic: GRU state + privileged all-round 80 × 80 m map with all units (`--critic priv`, training only; M3 §5).
  The actor never reads privileged state.
- Status and run results are kept in the M3 doc, E4 (runs `ego1` … `ego4`).

## Standing decisions (from the user)
- Aim direction and trigger are actions; nothing auto-fires for controlled units.
- Ego-centric RL: each agent is rewarded and judged on its own; no team reward terms (ADR 0013).
- No scripted, random or heuristic *agent* opponents; passive dummies as task scenery are fine.
- Keep the survival bonus (`w_alive`) for now; tune it later.
- Reward or action-design changes: propose with evidence and ask first.
- Ignore the M2 S1 curriculum and league.
- Commit only when the user asks.
- Keep the docs and the M3 checklist in sync with code changes.

## Checks
- C++: `cmake --build build && ./build/tests/sf_tests`
- Python: `PYTHONPATH=python .venv/bin/python -m pytest -q`
