# WWII German Infantry — Rig v6 for Godot 4

Original historically inspired **unmarked** infantry character prototype, with one glTF/GLB skeleton and a Kar98k-style rifle attached rigidly to one bone. No political insignia. Intended as a **stylized gameplay asset** (not a high-end sculpt, motion capture, or AAA character).

## Why v6 exists

- Corrected `run_loop`: the old forearm bend pointed the fists backward, producing confusing arm silhouettes. v6 uses **positive forward elbow flex**, contralateral arms/legs, an obvious forward body lean and a head/neck orientation consistent with **local -Z forward**.
- Added `run_rifle_ready_loop`: holds rifle low in front while running instead of switching it back to the sling and pumping empty hands.
- Added `raise_weapon`: moves from the back sling to an aimed position **without firing**, so the character can prepare for a rifle-ready run.
- Reworked both hands for standing, crouched, and prone shooting using Kar98k rigid-weapon-space grip geometry. `RightGripContact` and `LeftSupportContact` marker nodes are children of the `Weapon` bone (not additional skeleton bones). Full arms are baked with two-link elbow IK and each hand's local fingertip direction rotates toward its grip point.
- Adjusted rifle placement for the left support arm in prone and standing, while preserving the existing 21 animations and muzzle FX timing.

## Godot 4 setup

1. Unzip this archive into your Godot project's **root**, preserving its `assets`, `scenes`, `scripts`, and `effects` folders.
2. Wait for the GLB at `res://assets/wwii_infantry/wwii_german_infantry_rig_v6.glb` to import.
3. Open `res://scenes/WWIIInfantryDemo_v6.tscn` and press **F6**.
4. Character scene: `res://scenes/WWIIInfantryUnit_v6.tscn`, controller: `res://scripts/WWIIInfantryUnit_v6.gd`.

Demo controls: `R` slung-weapon run, `C` low-ready rifle run, `A` raise rifle without firing, `F` fire + muzzle smoke, `H` bullet-hit particles + reaction, `K` kneel, `L` prone, `U` stand, `X` stop, `J` die.

### Game API

```gdscript
@onready var soldier = $WWIIInfantryUnit

func patrol(destination: Vector3):
    soldier.run_to(destination)               # rifle slung, running arms

func advance_armed(destination: Vector3):
    soldier.run_to_ready(destination)         # raises if needed, then combat run

func engage_enemy():
    soldier.aim_weapon()                      # no gunshot, ready for fire()
    soldier.fire()                            # when called after aim transition, fires

func on_hit(pos: Vector3):
    soldier.take_hit(20.0, pos)
```

For firing after `aim_weapon()`, wait until the non-looping `raise_weapon` clip completes before calling `fire()` if you need a guaranteed ready-shot animation. The controller queues/plays actions by stance, but it does not implement sophisticated networked animation-state prediction.

All movement animations are **in-place**. The `CharacterBody3D` controller translates/turns the soldier in world space. If you use an external NPC navigation controller, send the destination and let the scene handle movement/rotation, or replace its movement logic with yours.

## Animations (23 clips)

Original 21 retained: `idle_loop`, `move_loop`, `run_loop`, `fire`, `fire_ready`, `aim_idle_loop`, `stow_weapon`, `lie_down`, `prone_idle_loop`, `fire_prone`, `rise_from_prone`, `hunker_down`, `hunkered_idle_loop`, `fire_hunkered`, `rise_from_hunkered`, `death`, `death_armed`, `hit_react`, `hit_react_armed`, `hit_react_hunkered`, `hit_react_prone`.

New: `run_rifle_ready_loop`, `raise_weapon`. Suffix `_loop` clips are configured as looping by the included controller; the remaining actions are non-looping. Godot may shorten imported animation names; the controller looks up both canonical and shortened loop names.

## Weapon grip and socket details

- `Weapon` is one bone belonging to the **same** 19-bone skeleton as the body.
- All **1,103** vertices of the rifle are weighted **100% to `Weapon`**.
- The three non-skeletal child marker nodes `RightGripContact`, `LeftSupportContact` and `RifleMuzzle` mark the weapon geometry. No new bones are introduced by markers.
- The approximate grip contact centers are stored in rifle coordinates: right near the receiver at 0.555 m from the butt; left under the handguard at 0.732 m from the butt. Animations are baked so these markers can be used for later runtime IK or VFX.
- The character hands use rigid finger meshes attached to the two existing `Hand` bones. They are positioned and oriented much more accurately in the **held poses**, but there are **no articulated finger bones**. For film-level rifle gripping, add finger rigs and hand-authored pose corrections or use a dedicated animation package, while staying under 64 bones and 4 weights per vertex.
- The staged transition from back sling to front hold may still show small hand contact gaps and some mesh intersections at intermediate frames. The ready/aim/fire poses have tighter contact than the draw motion.

## Runtime FX

Muzzle smoke/flash is implemented in `WWIIInfantryUnit_v6.gd` with Godot `GPUParticles3D` attached to `Weapon` using `BoneAttachment3D`. Hit particles and damage reactions are also in the Godot script. Particle effects are **not** embedded inside the GLB, so use the complete ZIP rather than only the standalone GLB for full behavior.

## Structural checks

- glTF binary 2.0 (.glb), 1 skin, 19 joints (cap 64), max 3 active weights/vertex (cap 4)
- 24,568 mesh vertices, 47,488 triangles; 1,103 rigidly skinned rifle vertices
- All 23 clip names present; valid time tracks and normalized quaternion/weight data
- Faces front **local -Z**, vertical **+Y**; Godot 4 uses this same orientation convention
- Includes validation report in `validation/` and `tools/validate_infantry_rig_v6.py`; see `previews/v6_animation_comparison.jpg` for offline side/front/rear and action renders
- **Native Godot playback and GDScript compilation were not tested here** (engine executable not available). Structural GLB and offline pose-render tests passed. Check Godot import, animation blend transitions, foot sliding, and muzzle placement in your game.

## Modifying the model

The `tools/upgrade_infantry_glb_v6.py` script can reproduce this rig from the earlier `v5.glb`. It requires Python, numpy, scipy, trimesh, and the bundled tools. For renders, install VTK and Pillow. The v5 source GLB is not bundled to avoid doubling the ZIP size, but is available from the previous v5 package.

```bash
python tools/upgrade_infantry_glb_v6.py /path/to/wwii_german_infantry_rig_v5.glb assets/wwii_infantry/wwii_german_infantry_rig_v6.glb
python tools/validate_infantry_rig_v6.py assets/wwii_infantry/wwii_german_infantry_rig_v6.glb
```
