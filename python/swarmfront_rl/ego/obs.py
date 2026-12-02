"""Ego-centric observation for the M3 body env (docs/01_milestones/03_EMBODIED_AGENTS.md E3), built on the GPU.

Every agent observes only what it perceives itself:
- **seen units:** its own eye-height sight list (`BodyEnv.obs["sight"]`, at most K, nearest first), each as a token
  in the agent's frame (x forward, y left): relative position, distance, height difference, relative heading,
  stance, enemy or friend, whether that unit's weapon points at the agent, velocity;
- **map crop:** the static map layers sampled on a grid in the agent's frame (rotated with its heading), masked to its
  field of view like its sight (the 120 deg cone ahead out to the sight range, plus 5 m all round), with heights
  relative to its own ground;
- **body state:** its proprioceptive features (no absolute position), plus speed and cooldown relative to its type's
  limits;
- **task** (ADR 0015 §2): its verb and the task anchor projected into its frame every step, with radius and age;
- **embodiment** (ADR 0015 §4): a static descriptor of its unit type, and the type id (which the trainer may drop).

Rows are agent slots of both sides flattened: row = side * S + slot (R = 2S rows; non-agents are masked).
Crops are computed from (pose, static map) when the policy runs, so a rollout stores only the pose.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

import swarmfront as sf

PR = {n: i for i, n in enumerate(sf.proprio_feature_names())}
EN = {n: i for i, n in enumerate(sf.body_entity_feature_names())}
TK = {n: i for i, n in enumerate(sf.body_task_feature_names())}
EM = {n: i for i, n in enumerate(sf.body_embodiment_feature_names())}
VERBS = sf.task_verbs()   # task verb names by id

ENT_F = 16   # seen-unit token features (see seen_unit_features)
SELF_F = 23  # body-state features (see body_features)
MAP_C = 13   # crop channels: ground (relative), terrain one-hot x7, building, canopy, wall, hedge, valid
TASK_F = 6   # task features: anchor ahead, anchor left (m), log distance, radius, age, inside the radius
EMB_F = 21   # embodiment features (see embodiment_features)
REL_F = 2    # body state relative to the type's limits: speed / max speed, cooldown / reload


@dataclass
class CropGeometry:
    """Crop window in the agent frame, sized to the field of view: rows run from far_m ahead back to just behind the
    agent, columns span the cone's width (sight_m * sin(half_fov) to each side)."""
    rows: int = 24           # forward: 45 m ahead .. 3 m behind
    cols: int = 40           # sideways: +-40 m
    cell_m: float = 2.0      # metres per crop cell
    far_m: float = 45.0      # far edge of row 0, metres ahead
    sight_m: float = 45.0    # range of the cone (rifleman sight 42 m)
    half_fov: float = 1.0472  # 60 deg, as World::kSightHalfFov
    near_m: float = 5.0      # all-round awareness radius, as World::kSightNear
    all_round: bool = False  # True: no field-of-view mask (the privileged critic's map, not the agent's view)

    def cell_offsets(self, device=None) -> tuple[torch.Tensor, torch.Tensor]:
        """[rows, cols] metres ahead (u) and to the left (v) of each cell centre."""
        ahead = self.far_m - (torch.arange(self.rows, device=device, dtype=torch.float32) + 0.5) * self.cell_m
        left = ((self.cols - 1) / 2.0 - torch.arange(self.cols, device=device, dtype=torch.float32)) * self.cell_m
        return ahead[:, None].expand(self.rows, self.cols), left[None, :].expand(self.rows, self.cols)

    def view_mask(self, device=None) -> torch.Tensor:
        """[rows, cols] 1 where the cell centre is in the field of view (cone within sight_m, or within near_m)."""
        u, v = self.cell_offsets(device)
        if self.all_round:
            return torch.ones_like(u)
        r2 = u * u + v * v
        cone = (r2 <= self.sight_m ** 2) & (torch.atan2(v, u).abs() <= self.half_fov)
        return (cone | (r2 <= self.near_m ** 2)).float()


# The privileged critic's window (training only, never the policy's input): 80 x 80 m all round the agent, rotated
# with its heading (row 0 = 40 m ahead, last row = 40 m behind).
CRITIC_GEO = CropGeometry(rows=40, cols=40, cell_m=2.0, far_m=40.0, all_round=True)
UNIT_C = 4   # privileged unit channels: friends, enemies, enemies whose weapon points at the agent, enemies' eye height


def to_torch(obs_np: dict, device) -> dict:
    """Copy BodyEnv.obs views into tensors on `device`."""
    out = {}
    for k in ("agent", "proprio", "entities", "entity_type", "sight", "sight_count", "task", "task_geodesic",
              "embodiment"):
        if k in obs_np:
            out[k] = torch.from_numpy(np.array(obs_np[k])).to(device)
    out["agent"] = out["agent"].bool()
    return out


def body_features(proprio: torch.Tensor) -> torch.Tensor:
    """[..., 24] raw proprio -> [..., SELF_F] normalised body features (no absolute position)."""
    p = proprio
    cols = [
        p[..., PR["eye_height"]] / 1.5,
        p[..., PR["vel_fwd"]] / 5.0, p[..., PR["vel_left"]] / 5.0,
        p[..., PR["stance_stand"]], p[..., PR["stance_crouch"]], p[..., PR["stance_prone"]], p[..., PR["stance_change"]],
        p[..., PR["aim_yaw"]] / 1.0472, p[..., PR["aim_pitch"]] / 0.2618, p[..., PR["aim_still"]] / 2.0,
        p[..., PR["cooldown"]].clamp(max=4.0) / 2.0, p[..., PR["under_fire"]] / 4.0,
        p[..., PR["last_move_fwd"]], p[..., PR["last_move_left"]], p[..., PR["last_turn"]], p[..., PR["last_trigger"]],
        p[..., PR["last_walk"]], p[..., PR["last_run"]], p[..., PR["last_crawl"]],
        p[..., PR["target_stand"]], p[..., PR["target_crouch"]], p[..., PR["target_prone"]],  # stance changing to
        p[..., PR["weapon_ready"]],
    ]
    return torch.stack(cols, -1)


def pose_of(proprio: torch.Tensor) -> torch.Tensor:
    """[..., 24] -> [..., 4]: x, y, heading (rad), ground z."""
    h = torch.atan2(proprio[..., PR["heading_sin"]], proprio[..., PR["heading_cos"]])
    return torch.stack([proprio[..., PR["pos_x"]], proprio[..., PR["pos_y"]], h, proprio[..., PR["ground_z"]]], -1)


def seen_unit_features(pose: torch.Tensor, side: torch.Tensor, ent: torch.Tensor) -> torch.Tensor:
    """pose [R, 4], side [R], ent [R, K, 13] (gathered entity rows) -> [R, K, ENT_F] in the agent frame."""
    x, y, h, gz = (pose[:, i:i + 1] for i in range(4))
    c, s = torch.cos(h), torch.sin(h)
    dx, dy = ent[..., EN["x"]] - x, ent[..., EN["y"]] - y
    fx, fy = dx * c + dy * s, -dx * s + dy * c                      # rotate into the agent frame
    dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
    eh = torch.atan2(ent[..., EN["heading_sin"]], ent[..., EN["heading_cos"]])
    rel_h = eh - h
    st = ent[..., EN["stance"]].round().long().clamp(0, 2)
    aim = eh + ent[..., EN["aim_yaw"]]                               # that unit's weapon direction (world)
    to_me = torch.atan2(-dy, -dx)                                    # from that unit towards this agent
    vx, vy = ent[..., EN["vel_x"]], ent[..., EN["vel_y"]]
    cols = [
        fx / 40.0, fy / 40.0, dist / 40.0, (ent[..., EN["z"]] - gz) / 3.0,
        torch.cos(rel_h), torch.sin(rel_h),
        (st == 0).float(), (st == 1).float(), (st == 2).float(),
        (ent[..., EN["team"]] != side[:, None].float()).float(), ent[..., EN["structure"]],
        torch.cos(aim - to_me), torch.sin(aim - to_me), ent[..., EN["aim_pitch"]] / 0.2618,
        (vx * c + vy * s) / 5.0, (-vx * s + vy * c) / 5.0,
    ]
    return torch.stack(cols, -1)


def task_features(pose: torch.Tensor, task: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """pose [R, 4], raw task rows [R, kTkCount] -> verb [R] (long), features [R, TASK_F] in the agent frame.

    The env keeps task anchors in world metres; here they are re-expressed in the agent's frame (x ahead, y left) at
    every step, so a goal turns and comes closer as the agent moves. Ahead/left stay in metres: the policy encodes
    them with Fourier features."""
    x, y, h = pose[:, 0], pose[:, 1], pose[:, 2]
    dx, dy = task[:, TK["anchor_x"]] - x, task[:, TK["anchor_y"]] - y
    c, s = torch.cos(h), torch.sin(h)
    u, v = dx * c + dy * s, -dx * s + dy * c
    dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
    r = task[:, TK["radius"]]
    cols = [u, v, torch.log1p(dist) / 5.0, r / 10.0, (task[:, TK["elapsed"]] / 60.0).clamp(max=2.0), (dist <= r).float()]
    return task[:, TK["verb"]].round().long().clamp(min=0), torch.stack(cols, -1)


def embodiment_features(e: torch.Tensor) -> torch.Tensor:
    """Raw embodiment rows [R, EMB_F] -> normalised descriptor (log scale for ranges, times and penetration)."""
    cols = [
        e[:, EM["speed"]] / 5.0, e[:, EM["turn_rate"]] / 10.0, torch.log1p(e[:, EM["sight"]] / 40.0),
        e[:, EM["radius"]] / 0.5, e[:, EM["height"]] / 2.0, torch.log1p(e[:, EM["range"]] / 40.0),
        torch.log1p(e[:, EM["reload"]]), e[:, EM["dispersion"]] / 0.05, torch.log1p(e[:, EM["penetration"]] / 10.0),
        e[:, EM["blast"]] / 2.0, e[:, EM["ready_time"]], e[:, EM["crouch"]], e[:, EM["prone"]],
        e[:, EM["crouch_time"]] / 2.0, e[:, EM["prone_time"]] / 2.0,
    ]
    return torch.cat([torch.stack(cols, -1), e[:, EM["weapon_small_arms"]:EM["weapon_small_arms"] + 6]], -1)


def relative_body(proprio: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """[R, REL_F]: speed / the type's max speed, cooldown / its reload (so body state reads the same across types)."""
    speed = torch.sqrt(proprio[:, PR["vel_fwd"]] ** 2 + proprio[:, PR["vel_left"]] ** 2)
    frac_v = speed / e[:, EM["speed"]].clamp(min=0.1)
    frac_c = (proprio[:, PR["cooldown"]] / e[:, EM["reload"]].clamp(min=0.05)).clamp(0.0, 1.0)
    return torch.stack([frac_v.clamp(max=2.0), frac_c], -1)


def build(obs: dict) -> dict:
    """Torch BodyEnv obs (see to_torch) -> per-row ego observation (no crops; see crop_maps)."""
    T, S, _ = obs["proprio"].shape
    R = T * S
    prop = obs["proprio"].reshape(R, -1)
    side = torch.arange(T, device=prop.device).repeat_interleave(S)
    sight = obs["sight"].reshape(R, -1)
    mask = sight >= 0
    idx = sight.clamp(min=0).long()
    ent = obs["entities"][idx]                                       # [R, K, 13]
    pose = pose_of(prop)
    feats = seen_unit_features(pose, side, ent) * mask[..., None]
    etype = torch.where(mask, obs["entity_type"][idx].long() + 1, torch.zeros_like(idx))  # 0 = padding
    out = {"self": body_features(prop), "ent": feats, "ent_type": etype, "ent_mask": mask, "pose": pose,
           "agent": obs["agent"].reshape(R),
           # body mode one-hot (walk, run, crawl, stand, crouch, prone, crouch walk): set by the body_arm action set,
           # else 0; an action set without crouch walk reads the first 6 (ActionSet.mode_onehot)
           "mode": prop[:, PR["mode_walk"]:PR["mode_crouch_walk"] + 1],
           # aim_command: (an aim commitment under way, the weapon is aimed), else 0
           "arm": prop[:, PR["aiming"]:PR["aiming"] + 2]}
    if "task" in obs:
        task_raw = obs["task"].reshape(R, -1)
        out["task_verb"], out["task"] = task_features(pose, task_raw)
        # unit pointer (ADR 0015 §2): flags the seen-unit token of this agent's KILL_AT target (-1 = no target)
        tgt = task_raw[:, TK["target"]].round().long()
        out["ent_target"] = ((idx == tgt[:, None]) & mask & (tgt[:, None] >= 0)).float()
        emb = obs["embodiment"].reshape(R, -1)
        out["embod"] = embodiment_features(emb)
        out["self_rel"] = relative_body(prop, emb)
        # own unit type id + 1 (0 = unknown: padding, or dropped by the trainer so the descriptor has to carry it)
        out["type"] = torch.where(out["agent"], obs["entity_type"].repeat(T).long() + 1, torch.zeros_like(out["task_verb"]))
    return out


def static_tensor(env, device) -> torch.Tensor:
    """BodyEnv.static_layers -> [MAP_C - 1, H, W] normalised map layers (ground height stays absolute here)."""
    st = torch.from_numpy(np.array(env.static_layers)).float()
    names = sf.body_static_layer_names()
    scale = torch.ones(st.shape[0])
    for n, k in (("building_height", 10.0), ("canopy_height", 10.0), ("wall_height", 2.0), ("hedge_height", 2.0)):
        scale[names.index(n)] = 1.0 / k
    return (st * scale[:, None, None]).to(device)


def crop_maps(static: torch.Tensor, pose: torch.Tensor, world_wh: tuple[float, float], g: CropGeometry) -> torch.Tensor:
    """Sample [MAP_C, rows, cols] per row in the agent frame, rotated with its heading and masked to its field of view.

    static [C, H, W] (layer 0 = ground height), pose [N, 4] -> [N, MAP_C, rows, cols]. Crop rows run forward
    (row 0 = farthest ahead), columns run from the agent's left to its right. Cells outside the 120 deg cone (and
    outside the 5 m all-round radius) are zero, as is the last ("valid") channel there.
    """
    n, dev = pose.shape[0], pose.device
    kr, kc = g.rows, g.cols
    u, v = g.cell_offsets(dev)
    x, y, h, gz = pose[:, 0, None, None], pose[:, 1, None, None], pose[:, 2, None, None], pose[:, 3, None, None]
    c, s = torch.cos(h), torch.sin(h)
    wx = x + c * u - s * v
    wy = y + s * u + c * v
    W, H = world_wh
    grid = torch.stack([wx / W * 2 - 1, wy / H * 2 - 1], -1)                                  # [n, kr, kc, 2]
    out = F.grid_sample(static[None], grid.reshape(1, n * kr, kc, 2), mode="bilinear", padding_mode="border",
                        align_corners=False)[0]                                               # [C, n*kr, kc]
    out = out.reshape(static.shape[0], n, kr, kc).permute(1, 0, 2, 3)
    inside = ((wx >= 0) & (wx < W) & (wy >= 0) & (wy < H)).float()
    valid = (inside * g.view_mask(dev))[:, None]
    ground = (out[:, :1] - gz[:, None]) / 5.0
    out = torch.cat([ground, out[:, 1:], torch.ones_like(ground)], 1) * valid
    return out


def unit_maps(pose: torch.Tensor, feats: torch.Tensor, alive: torch.Tensor, rows: torch.Tensor,
              g: CropGeometry = CRITIC_GEO) -> torch.Tensor:
    """Privileged map of *all* live units around each queried agent, seen or not (critic only).

    pose [R, 4], feats [R, SELF_F] (body_features), alive [R] of every row at one step; rows [n] the agents queried
    -> [n, UNIT_C, rows, cols] on g's grid (agent frame, rotated with its heading). Channels per cell: friends (count),
    enemies (count), enemies aiming at the agent (sum of max(0, cos(weapon - bearing to the agent))^16, ~0.5 at 17 deg),
    enemies' eye height (max, /1.5 m). The agent itself is left out.
    """
    R, n, dev = pose.shape[0], rows.numel(), pose.device
    side = (torch.arange(R, device=dev) >= R // 2)
    q = pose[rows]                                                                 # [n, 4]
    dx = pose[None, :, 0] - q[:, None, 0]
    dy = pose[None, :, 1] - q[:, None, 1]
    c, s = torch.cos(q[:, 2:3]), torch.sin(q[:, 2:3])
    u, v = dx * c + dy * s, -dx * s + dy * c                                       # [n, R] ahead, left
    r = ((g.far_m - u) / g.cell_m).floor().long()
    k = ((g.cols - 1) / 2.0 - v / g.cell_m).round().long()
    ok = alive[None, :] & (r >= 0) & (r < g.rows) & (k >= 0) & (k < g.cols)
    ok &= torch.arange(R, device=dev)[None, :] != rows[:, None]
    enemy = side[None, :] != side[rows][:, None]
    weapon = pose[:, 2] + feats[:, 7] * 1.0472                                     # world yaw of each unit's weapon
    to_me = torch.atan2(-dy, -dx)
    aim = torch.cos(weapon[None, :] - to_me).clamp(min=0.0) ** 16
    eye = feats[:, 0][None, :].expand(n, R)
    cell = (r * g.cols + k).clamp(0, g.rows * g.cols - 1)
    out = torch.zeros(n, UNIT_C, g.rows * g.cols, device=dev)
    okf = ok.float()
    out[:, 0].scatter_add_(1, cell, okf * (~enemy).float())
    out[:, 1].scatter_add_(1, cell, okf * enemy.float())
    out[:, 2].scatter_add_(1, cell, okf * enemy.float() * aim)
    out[:, 3].scatter_reduce_(1, cell, okf * enemy.float() * eye, reduce="amax")
    out[:, :3] = out[:, :3].clamp(max=3.0) / 3.0
    return out.reshape(n, UNIT_C, g.rows, g.cols)


def critic_maps(static: torch.Tensor, pose: torch.Tensor, feats: torch.Tensor, alive: torch.Tensor,
                rows: torch.Tensor, world_wh: tuple[float, float], g: CropGeometry = CRITIC_GEO) -> torch.Tensor:
    """Privileged critic input for `rows` at one step: the all-round map crop (no field-of-view mask) + unit_maps
    -> [n, MAP_C + UNIT_C, g.rows, g.cols]."""
    return torch.cat([crop_maps(static, pose[rows], world_wh, g), unit_maps(pose, feats, alive, rows, g)], 1)
