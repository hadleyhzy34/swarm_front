"""Perception inputs of the first-person policy (M3 §7, E6; user decisions 2026-11-28), from a built observation.

- view: the 96 x 48 first-person data picture (render_triton: compact G-buffer, then the 23 channels in bf16),
  rendered from the observation itself: the camera from the agent's pose, eye height, look pitch and sights state;
  the units from its seen-unit tokens (agent frame -> world); the task area from its task features. So a rollout
  stores no frames: the update re-renders them from the stored observations, like the map crops.
- minimap: the field-of-view map crop (obs.crop_maps) plus two unit channels on the same grid: teammates (every live
  agent of the side, user decision 2026-11-28) and the enemies in the agent's sight list.
"""
from __future__ import annotations

import math

import torch

from .obs import CropGeometry
from .render import STANCE_HEIGHT, STRUCTURE_SIZE, KINDS, Geometry, ViewConfig
from .render_triton import TritonGeometry, expand_fast, render_fast

MINIMAP_UNIT_C = 2          # teammates, enemies in view
_GEO_CACHE: dict = {}


def geometry_of(static: torch.Tensor, world_wh) -> TritonGeometry:
    """The renderer's geometry from obs.static_tensor (heights un-normalised), cached per map tensor."""
    key = (static.data_ptr(), tuple(static.shape))
    g = _GEO_CACHE.get(key)
    if g is None:
        if len(_GEO_CACHE) > 8:
            _GEO_CACHE.clear()
        L = static.float().clone()
        L[8] *= 10.0          # building / canopy heights (/10 in static_tensor), wall / hedge (/2)
        L[9] *= 10.0
        L[10] *= 2.0
        L[11] *= 2.0
        g = TritonGeometry(Geometry(L, world_wh))
        _GEO_CACHE[key] = g
    return g


def view_inputs(ob: dict, unit_height: float = 1.7, unit_radius: float = 0.5):
    """Rows of obs.build() -> (cam, units, task) in world coordinates for render_fast."""
    x, y, h, gz = ob["pose"].unbind(-1)
    c, s = torch.cos(h), torch.sin(h)
    me = ob["self"]
    cam = {"x": x, "y": y, "z": gz + me[:, 0] * 1.5 - 0.1, "yaw": h, "pitch": me[:, 8] * 0.2618,
           "ads": ob["arm"][:, 1] > 0.5}
    e = ob["ent"]
    fx, fy, dz = e[..., 0] * 40.0, e[..., 1] * 40.0, e[..., 3] * 3.0
    wx = x[:, None] + fx * c[:, None] - fy * s[:, None]
    wy = y[:, None] + fx * s[:, None] + fy * c[:, None]
    heading = torch.atan2(e[..., 5], e[..., 4]) + h[:, None]                     # rel heading -> world
    to_me = torch.atan2(-(wy - y[:, None]), -(wx - x[:, None]))
    aim = to_me + torch.atan2(e[..., 12], e[..., 11])                            # cos / sin(aim - to_me)
    vf, vl = e[..., 14] * 5.0, e[..., 15] * 5.0
    structure = e[..., 10] > 0.5
    st = e[..., 6:9].argmax(-1)
    units = {"x": wx, "y": wy, "z": gz[:, None] + dz,
             "height": torch.where(structure, STRUCTURE_SIZE[0],
                                   unit_height * torch.tensor(STANCE_HEIGHT, device=e.device)[st]),
             "radius": torch.where(structure, STRUCTURE_SIZE[1], torch.full_like(fx, unit_radius)),
             "heading": heading, "aim": aim,
             "vx": vf * c[:, None] - vl * s[:, None], "vy": vf * s[:, None] + vl * c[:, None],
             "mask": ob["ent_mask"], "enemy": e[..., 9] > 0.5,
             "kind": torch.where(structure, KINDS.index("structure"), KINDS.index("infantry"))}
    task = None
    if "task" in ob:
        t = ob["task"]                                                           # ahead, left (m), ..., radius / 10
        task = {"x": x + t[:, 0] * c - t[:, 1] * s, "y": y + t[:, 0] * s + t[:, 1] * c, "radius": t[:, 3] * 10.0}
    return cam, units, task


def render_view(static: torch.Tensor, ob: dict, world_wh, cfg: ViewConfig = ViewConfig()) -> torch.Tensor:
    """Rows of obs.build() -> the first-person view [n, N_CH, H, W] (bf16)."""
    cam, units, task = view_inputs(ob)
    return expand_fast(render_fast(geometry_of(static, world_wh), cam, units, task, cfg), cfg)


def minimap_units(pose_all: torch.Tensor, valid_all: torch.Tensor, rows: torch.Tensor, ob_rows: dict,
                  g: CropGeometry = CropGeometry()) -> torch.Tensor:
    """[n, 2, rows, cols] on the agent's crop grid: teammates (every live agent of its side but itself; counts) and the
    enemies in its sight list (counts). pose_all / valid_all: every row of the step; rows: the agents queried."""
    R, n, dev = pose_all.shape[0], rows.numel(), pose_all.device
    out = torch.zeros(n, MINIMAP_UNIT_C, g.rows, g.cols, device=dev)
    if n == 0:
        return out
    side = (torch.arange(R, device=dev) >= R // 2)
    q = pose_all[rows]
    c, s = torch.cos(q[:, 2:3]), torch.sin(q[:, 2:3])

    def splat(u, v, ok, ch):                                                     # agent-frame ahead / left (m)
        r = ((g.far_m - u) / g.cell_m).floor().long()
        k = ((g.cols - 1) / 2.0 - v / g.cell_m).round().long()
        ok = ok & (r >= 0) & (r < g.rows) & (k >= 0) & (k < g.cols)
        b = torch.arange(n, device=dev)[:, None].expand_as(r)
        idx = ((b * MINIMAP_UNIT_C + ch) * g.rows + r.clamp(0, g.rows - 1)) * g.cols + k.clamp(0, g.cols - 1)
        out.view(-1).index_add_(0, idx[ok], torch.ones(int(ok.sum()), device=dev))

    dx = pose_all[None, :, 0] - q[:, None, 0]
    dy = pose_all[None, :, 1] - q[:, None, 1]
    mate = valid_all[None, :] & (side[None, :] == side[rows][:, None]) & (torch.arange(R, device=dev)[None, :] != rows[:, None])
    splat(dx * c + dy * s, -dx * s + dy * c, mate, 0)
    e = ob_rows["ent"]
    splat(e[..., 0] * 40.0, e[..., 1] * 40.0, ob_rows["ent_mask"] & (e[..., 9] > 0.5), 1)
    return out
