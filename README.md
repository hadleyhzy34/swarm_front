# Swarmfront (working title)

A WWII real-time strategy platform: a headless deterministic C++ simulation, a Godot 4
client, and, next, hierarchical AI sub-agents that carry out player-issued tasks.
Documentation: start at the [project overview](docs/00_overview/01_PROJECT_OVERVIEW.md); everything else is
listed in the [docs index](docs/README.md) (overview, milestones, tutorials, design notes, decision records).
The `docs/` folder is a symlink to Dropbox, so its contents are not tracked by git.

## Build

Requirements: CMake ≥ 3.24, Ninja, a C++20 compiler, and Godot 4.5+ (developed on 4.7.2).

```sh
git submodule update --init                      # godot-cpp (branch 4.5)
cmake -S . -B build -G Ninja
cmake --build build                              # core, tests, bench, Godot extension
./build/tests/sf_tests                           # unit tests
./build/tests/sf_bench 300 120                   # 600+ units, 2 min game, headless
tools/check_units.sh                             # validate models, unit types, factions, scenarios
tools/build_environment_textures.sh              # (re)build sky + terrain textures from CC0 sources
tools/check_maps.sh                              # validate maps, random maps and building styles
```

The extension is written to `game/bin/`.

**Python (agent training, docs/01_milestones/02_AI_AGENTS.md):**
```sh
uv sync                                                        # .venv from pyproject.toml (torch, numpy, nanobind)
cmake -S . -B build -DSF_BUILD_PYTHON=ON -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build                                            # also builds python/swarmfront/_swarmfront*.so
PYTHONPATH=python .venv/bin/python -m pytest                   # bindings + encoder tests
PYTHONPATH=python .venv/bin/python -m swarmfront_rl.bench_encoder
./build/tests/sf_bench --battle 200 400                        # self-play battle env throughput
```

**Training on a separate GPU machine (Linux + CUDA, e.g. an RTX 4060 Ti; no Godot needed):**
```sh
# 1. on this Mac: copy the project without build outputs (-L copies the docs/ symlink's Dropbox contents as files).
#    Re-run the same command later to push code changes; it never touches the remote runs/.
rsync -aL --exclude build --exclude build-release --exclude .venv --exclude runs --exclude dist \
      --exclude game/.godot --exclude __pycache__ --exclude 'python/swarmfront/_swarmfront*.so' \
      ./ user@gpu-box:~/empire_earth/

# 2. on the GPU machine, once: an NVIDIA driver (nvidia-smi works), build tools and uv.
#    Ubuntu 22.04's apt cmake is 3.22, too old: take CMake >= 3.24 from pip/uv.
sudo apt install -y build-essential ninja-build rsync
curl -LsSf https://astral.sh/uv/install.sh | sh && uv tool install cmake

# 3. build and check (the PyPI torch wheel for Linux ships CUDA; uv fetches a Python >= 3.10 if needed)
cd ~/empire_earth && uv sync
cmake -S . -B build -G Ninja -DSF_BUILD_GDEXT=OFF -DSF_BUILD_PYTHON=ON -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build && ./build/tests/sf_tests | tail -1 && PYTHONPATH=python .venv/bin/python -m pytest -q
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
./build/tests/sf_bench --body                                  # body env throughput (M1: 138 steps/s at 200 v 200)

# 4. M3 RL, phase P1a (docs/01_milestones/03_EMBODIED_AGENTS.md §6, ADR 0015): every agent gets a MOVE_TO,
#    no enemies, random maps; fusion policy (task + embodiment + body + perception), privileged critic.
#    --device auto picks cuda.
mkdir -p runs
#    Mixed tasks from the start (M3 §6, 2026-11-28): MOVE_TO / SURVIVE / KILL_AT / ENGAGE_FROM against passive dummies.
PYTHONPATH=python nohup .venv/bin/python -m swarmfront_rl.ego.train --iters 400 --steps 32 --actions body_arm \
    --disc-floor 0.003 --lr-final 0.3 --per-side 1024 --dummies 512 --minibatch-rows 64 --max-ticks 600 \
    --random-map --one-side --p-move-to 0.35 --p-kill-at 0.3 --p-engage-from 0.2 --goal-min 5 --goal-max 120 \
    --goal-log --save-every 50 --run runs/mix2 > runs/mix2.log 2>&1 &
tail -f runs/mix2.log                                               # one line per iteration, one per finished episode
# P1a gate on a checkpoint (new maps; greedy by default, --no-greedy samples as in training):
PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.eval_nav --ckpt runs/nav_gpu1_best/latest.pt

# 5. back on the Mac: fetch the results
rsync -a user@gpu-box:~/empire_earth/runs/ ./runs/
```
- Task and reward flags:
  - `--p-move-to`, `--p-kill-at`, `--p-engage-from`: task shares per agent; the rest SURVIVE where they stand;
  - `--dummies N`: passive enemy dummies (side 1, with `--one-side`), targets for KILL_AT / ENGAGE_FROM;
  - `--goal-log`: MOVE_TO distances log-uniform (more short goals);
  - `--disc-floor F`: entropy floor on the discrete choices; `--lr-final F`: linear learning-rate decay to F × lr;
  - `--mode-bonus B` (default 4, body_arm): learnable bonus on the logit of the current body mode, so it persists;
  - `--aim-command` (default on, body_arm): arm = aim is a committed aim command (direction); precision only while
    aimed; GAE credits a commitment to the decision that started it. `--state-std` (default on): state-dependent noise;
  - `--live-rows` (default on): the rollout runs the policy only on live agent rows; `--amp` (default on): bf16
    encoders on CUDA. Together about 40% faster per iteration at 1024 agents (same results);
  - `--goal-min` / `--goal-max`: MOVE_TO goal distance (m);
  - `--reward VERB.TERM=VALUE`: override one reward weight;
  - `--init-move` (default 0.6): initial mean of move fwd, so an untrained agent walks instead of jittering;
  - `--init-from CKPT`: start from a checkpoint (policy + optimiser), e.g. the previous goal stage;
  - `--actions` (default `body_arm`): a body choice (walk/run/crawl/stand/crouch/prone) and an arm choice
    (nothing/aim/trigger) decide which continuous actions count, no deadzone (M3 §3.1). `legacy` = trigger/speed/stance
    with a 0.25 deadzone (checkpoints before 2026-11-28 load with it automatically).
- `--steps` is the rollout length and also the BPTT length (default 128 control steps = 12.8 s).
- `--minibatch-rows` (default 96): at 128 steps the fusion policy + privileged critic peak at ~11 GiB with 64 rows
  (96 runs out of memory on the 16 GB 4060 Ti at 1024 agents). Lower it on the Mac.
- `--arch ego` / `--critic own`: the E4 policy and the earlier critic (GRU state only). Outputs go to `--run`: `metrics.jsonl`, `ckpt_XXXX.pt`, `latest.pt`. After a code update, re-run step 1, then
`cmake --build build` and the tests on the GPU machine.

## Run

**Standalone app** (no Godot needed to play):
```sh
tools/package_macos.sh          # builds the release extension and exports dist/Swarmfront.app
open dist/Swarmfront.app        # or double-click it in Finder
```
Packaging needs the Godot export templates for your Godot version (Godot editor →
Editor → Manage Export Templates). On this machine the macOS template for 4.7.2 is
already installed.

**Dev loop** (rebuild the extension and launch with the installed Godot):
```sh
tools/play.sh                   # extra args are passed to the game, e.g. tools/play.sh --reveal
```

Game options (after `--`, or passed to `tools/play.sh`): `--seed=N --reveal --demo
--time-scale=X --cam=x,z,dist[,yaw] --screenshot=out.png --frames=N`

## Combat model

There are no hit points. Every shot samples an aim error from the weapon's dispersion,
both sideways and vertical, and is traced as a projectile. The first unit whose silhouette
(radius × height) the round passes through is hit. Buildings stop rounds, and each forest
cell crossed has an 18% chance to stop one, so cover comes out of the trace itself. A hit that
penetrates the armour facing the shooter destroys the unit; otherwise the round deflects. HE
weapons also have a blast radius with a distance-based kill probability. The HQ is the only
object that takes several penetrating hits (12). See [docs/03_design/01_ART_GUIDE.md](docs/03_design/01_ART_GUIDE.md)
for how unit art should be authored.

## Controls

| Input | Action |
|---|---|
| LMB / drag | select (Shift: add, double-click: all of that type on screen) |
| RMB | move · on an enemy: attack · with only the HQ selected: set the rally point |
| Shift+RMB | queue a waypoint |
| A / P then LMB | attack-move / patrol |
| S / H | stop / hold position |
| G | cycle stance mode of the selection: auto → stand → crouch → prone |
| Ctrl+1..9 / 1..9 | set / recall a control group |
| Z X C V B N | produce a unit at the HQ |
| Zoom | mouse wheel · **trackpad: pinch, or two-finger scroll up/down** · Page Up / Page Down |
| Pan / rotate | arrows · screen edge · middle-drag · **Option (⌥) + two-finger scroll** · Q / E rotate |
| Space · +/- · Home | pause · game speed · jump to HQ |
| F1 / F2 / F3 | help / reveal the map (debug) / performance readout |

Win by destroying the enemy HQ. Holding capture points raises your manpower and fuel
income.
