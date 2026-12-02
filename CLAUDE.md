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
- Next (user decisions 2026-11-28; M3 §7, E6): first-person pixel view (96 × 48, crosshair-centred, 23 data
  channels, GPU-rendered from the sim's geometry) replaces the seen-unit tokens; CNN trained by RL from scratch; a
  top-down minimap with terrain, task area, teammates and the enemies in view; aiming = turning + look pitch, aim =
  aim-down-sights (standing still, zoomed; slower turning with the sights up from px6, user decision 2026-11-29); `ATTACK_AREA` replaces `KILL_AT`; no aim shaping;
  run from scratch. View only with a decodable GRU belief from px7 (below).
  Built 2026-11-29: `ego/render.py` (reference), `ego/render_triton.py` (fused kernels, 5.9 ms / 1024 views),
  `ego/view.py`, `--actions crosshair --view`, `ATTACK_AREA`; run `px1` (`runs/px1.sh`): navigation learned,
  aiming did not (`ego/diag_attack.py`). Run `px2`: + guided aim exploration (`ego/guide.py`, `--guide-eps`; user
  decision 2026-11-29 "A + B": a scripted aim takes over a share ε of ATTACK_AREA engagements during training; no PPO
  loss on those steps, GAE through them with lambda = 1, copy loss on the ones that hit; ε decays to 0). Run `px3`
  (user decisions 2026-11-29): ATTACK_AREA v2 (no time cost, alive bonus, 60 s budget, ends when the area is cleared;
  60 s episodes), spread x0.5 with the sights up (`--ads-spread`), body-choice entropy 0.001 (`--ent-body`; px1
  cycled stances 65% of ATTACK_AREA time), copy loss on every guided engagement, trigger steps x5. Replaced by run
  `px4`: + simple sights (`--simple-sights`: raise 0.3 s with no trigger, fixed spread once up, a shot drops the
  sights, raised again only after the reload; terms and rates in M3 §3.1). px4 done: no aimed shooting (hip fire on
  every reload once ε = 0; M3 E6). Run `px5`: the guide held at ε 0.05 after decaying
  (`--guide-eps-final`; user decision 2026-11-29),
  re-armed every 2 s during a long engagement (`--guide-rearm 20`). Run `px6` (user decision 2026-11-29): + fine aim with the sights
  up (`--ads-turn-scale 0.1667`: turn and look pitch at 1/6 rate once up) + a training-only point-at-target side task
  (`--aim-aux 0.5`: predict the nearest seen enemy's offset from the crosshair; `guide.aim_labels`); tracking readout
  `ego/diag_track.py`. px6 done (it 600): ATTACK_AREA 32.4% (scripted shooter 30.6%), ENGAGE_FROM 37.3%, MOVE_TO
  within 1.5x 0.82; aimed shooting learned (fires the moment the sights are up; picks when to raise them; 68% of
  shots within 1°). Run `px7` (user decisions 2026-12-01): view only (`--no-minimap --no-task-channel`), the GRU
  state as a belief made decodable by a training-only map decoder (`--belief-aux`, `ego/belief.py`: terrain where the
  agent has looked this episode + remembered enemies), no prediction model; sizes are flags (`--hidden 512 --layers 3
  --summary-tokens 4`); grown from px6 (`fusion.grow_state`). Stage 0 (`ego/belief_probe.py`): px6's GRU state holds
  no decodable map; px7 stopped at it 116 (its 512-number belief never decoded above "all open"). Run `px8` (user
  decisions 2026-12-01; M3 E6): a belief of 168 tokens (fine 10 x 10 patches of 8 m: terrain + units; coarse 8 x 8 of
  32 m: terrain + the instruction marker; 4 global), north-up in the episode frame (odometry), updated by
  cross-attention + a per-token GRU gate, trained by its map loss only (`ego/belief_policy.py`, `ego/belief_map.py`);
  policy = 3 action queries over belief + view + instruction / body; px6 as teacher (pre-training, then a decaying KL).
  Map losses balanced by each channel's frequency in the batch; moving units = every live unit at its true position
  (occupancy + velocity with learned σ, β-NLL, sub-cell offset); no teammate information shared with the belief for
  now (`K_MATES = 0`); point offsets in the belief's attention (option B). Moving units are the open problem:
  proposals, results and related work in M3 §7.1; readout `ego/diag_belief.py`. px8 RL done (it 600, 2026-12-02): best it 200 / 500, about px6's level; fine aim fell after the KL to px6 ended (turn-head noise); run `px8s` (`--distill-sights 0.5`: a permanent KL to px6 with the sights up) from px8 it 200: done, it 400 ATTACK_AREA 35.6%, aim < 1° 0.68 (M3 E6). Run `px9` (user 2026-12-02): px6 dropped, `--ads-std` (own noise head with the sights up), `--slots 48` unit-slot tokens (explicit place / velocity / σ; births at unit points, association + track NMS; kept on one unit by sim index as a label; `MapTargets.slot_targets`, `slot_loss`), `--solid-bodies` (units block each other like walls; no reward term; M3 §3.1). Dev logs: `docs/05_dev_logs/`.

## Standing decisions (from the user)
- Aim direction and trigger are actions; nothing auto-fires for controlled units (training-only exception: the
  guided aim exploration of `ego/guide.py`, never at eval or in play).
- Actions: a body choice (walk/run/crawl/stand/crouch/prone; no "keep", but a learnable current-mode logit bonus,
  +4 at start) and an arm choice (nothing/aim/trigger) gate the
  continuous move / turn / aim values; masked heads get no gradient; no deadzone; turn only with arm = nothing, no aim
  on the move, firing on the move allowed (M3 §3.1, `ego/actions.py`). Movement rules (user decisions 2026-11-29,
  opt-in flags for the next run): crouch walk = a 7th body option; running forward only, steered by turning
  (`--run-steer`); sideways / backwards slower (`--strafe-speed 0.6`). Body contract for new rendered agents:
  `docs/02_tutorials/08_AGENT_ACTION_CONTRACT.md`. Arm = aim is a committed aim command (a
  direction; the env swings and holds until settled; no decisions meanwhile, credited via GAE λ = 1); precision only
  while aimed (hip fire otherwise); state-dependent action noise.
- Ego-centric RL: each agent is rewarded and judged on its own; no team reward terms (ADR 0013).
- Rewards are designed per task instruction: each verb has its own terms (e.g. the default `SURVIVE` gets no
  geodesic progress term) (ADR 0015). The initial weights in M3 §4 are confirmed for P1a (2026-11-27); later rows still need confirmation.
- Infantry only for now; vehicles and aircraft later.
- No friendly fire: a teammate in the line of fire blocks the round unharmed; HE splash spares the own side.
- Solid bodies (from px9, user decision 2026-12-02): controlled soldiers can't walk into other units (as at walls); no collision reward, avoidance is learned from the time lost.
- No scripted, random or heuristic *agent* opponents; passive dummies as task scenery are fine.
- Keep the survival bonus (the `alive` term of the `SURVIVE` row) for now; tune it later.
- Reward or action-design changes: propose with evidence and ask first.
- Ignore the M2 S1 curriculum and league.
- Commit only when the user asks.
- Keep the docs and the M3 checklist in sync with code changes.

## Checks
- C++: `cmake --build build && ./build/tests/sf_tests`
- Python: `PYTHONPATH=python .venv/bin/python -m pytest -q`
