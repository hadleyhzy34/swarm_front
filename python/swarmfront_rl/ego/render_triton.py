"""Fused GPU kernels for the first-person view (M3 §7, E6; Option 1, user decision 2026-11-28).

Same geometry and rules as render.py (the reference), but one kernel launch per pass instead of dozens of PyTorch
operations: a program per (agent, block of columns) marches the columns' rays and fills their pixels on-chip, writing
only a compact G-buffer: surface class, depth, the hard-geometry depth for the unit pass, task-area flag.

Terrain pass, per pixel: the first ray sample whose top reaches the pixel's elevation (tan(el) * t <= top - camera z;
no trig in the loop). Forest as in render.py: after `forest_see_m` of forest along a ray the wood is opaque; nearer
trees are crowns from `crown_base` to the canopy top, see-through below.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .render import CH, KINDS, N_CH, SURFACES, Geometry, ViewConfig, _wrap

TREE = SURFACES.index("tree")


@triton.jit
def _sample(ground, hard_h, canopy, surf, px, py, R, C, cell, world_w, world_h):
    # ground: bilinear (grid_sample, align_corners=False, border padding): cell centres at (i + 0.5) * cell
    u = px / cell - 0.5
    v = py / cell - 0.5
    u0f = tl.floor(u)
    v0f = tl.floor(v)
    fu = u - u0f
    fv = v - v0f
    u0 = tl.minimum(tl.maximum(u0f.to(tl.int32), 0), C - 1)
    v0 = tl.minimum(tl.maximum(v0f.to(tl.int32), 0), R - 1)
    u1 = tl.minimum(tl.maximum(u0f.to(tl.int32) + 1, 0), C - 1)
    v1 = tl.minimum(tl.maximum(v0f.to(tl.int32) + 1, 0), R - 1)
    g00 = tl.load(ground + v0 * C + u0)
    g01 = tl.load(ground + v0 * C + u1)
    g10 = tl.load(ground + v1 * C + u0)
    g11 = tl.load(ground + v1 * C + u1)
    gz = (g00 * (1 - fu) + g01 * fu) * (1 - fv) + (g10 * (1 - fu) + g11 * fu) * fv
    # the rest: nearest cell; heights 0 outside the world
    ix = tl.minimum(tl.maximum(tl.floor(px / cell).to(tl.int32), 0), C - 1)
    iy = tl.minimum(tl.maximum(tl.floor(py / cell).to(tl.int32), 0), R - 1)
    inside = (px >= 0) & (px < world_w) & (py >= 0) & (py < world_h)
    off = iy * C + ix
    hard = tl.where(inside, tl.load(hard_h + off), 0.0)
    can = tl.where(inside, tl.load(canopy + off), 0.0)
    srf = tl.load(surf + off)
    return gz, hard, can, srf


@triton.jit
def _step(t, dt, cx, cy, cz, dx, dy, tan_el, assigned, cls, dep, du, du_as, fdist, last,
          ground, hard_h, canopy, surf, R, C, cell, world_w, world_h, see_m, crown_base, TREE_ID: tl.constexpr):
    px = cx + dx * t
    py = cy + dy * t
    gz, hard, can, srf = _sample(ground, hard_h, canopy, surf, px, py, R, C, cell, world_w, world_h)
    forest = can > 0.5
    fdist = fdist + tl.where(forest, dt, 0.0)
    deep = forest & (fdist > see_m)
    hard_e = tl.where(deep, tl.maximum(hard, can), hard)
    srf_e = tl.where(deep & (can > hard - 1e-3), TREE_ID, srf)
    ray = tan_el[None, :] * t                                            # [BC, BH] ray height above the camera at t
    cond = ray <= (gz + hard_e - cz)[:, None]
    crown = forest & (~deep) & (can > crown_base + 0.2)
    ccond = crown[:, None] & (ray >= (gz + crown_base - cz)[:, None]) & (ray <= (gz + can - cz)[:, None])
    new_h = (~assigned) & cond
    new_c = (~assigned) & ccond & (~cond)
    cls = tl.where(new_h, srf_e[:, None], tl.where(new_c, TREE_ID, cls))
    dep = tl.where(new_h | new_c, t, dep)
    assigned = assigned | new_h | new_c
    ucond = ray <= (gz + hard - cz)[:, None]                             # hard geometry without forest (unit test)
    du = tl.where((~du_as) & ucond, t, du)
    du_as = du_as | ucond
    return assigned, cls, dep, du, du_as, fdist, srf_e


@triton.jit
def _terrain_kernel(ground, hard_h, canopy, surf, R, C, cell, world_w, world_h,
                    cam_x, cam_y, cam_z, cam_yaw, cam_pitch, half_h, half_v, task_x, task_y, task_r,
                    out_cls, out_dep, out_du, out_task,
                    near_m, step, far_step, range_m, see_m, crown_base,
                    W: tl.constexpr, H: tl.constexpr, BC: tl.constexpr, BH: tl.constexpr,
                    K_NEAR: tl.constexpr, K_FAR: tl.constexpr, TREE_ID: tl.constexpr):
    n = tl.program_id(0)
    cb = tl.program_id(1)
    cols = cb * BC + tl.arange(0, BC)
    rows = tl.arange(0, BH)
    cmask = cols < W
    rmask = rows < H
    cx = tl.load(cam_x + n)
    cy = tl.load(cam_y + n)
    cz = tl.load(cam_z + n)
    yaw = tl.load(cam_yaw + n)
    pitch = tl.load(cam_pitch + n)
    hh = tl.load(half_h + n)
    hv = tl.load(half_v + n)
    az = yaw + hh * (1 - 2 * (cols.to(tl.float32) + 0.5) / W)                   # column 0 = left
    el = pitch + hv * (1 - 2 * (rows.to(tl.float32) + 0.5) / H)                 # row 0 = top
    tan_el = tl.sin(el) / tl.cos(el)
    dx = tl.cos(az)
    dy = tl.sin(az)
    assigned = tl.zeros((BC, BH), dtype=tl.int1)
    cls = tl.zeros((BC, BH), dtype=tl.int32)
    dep = tl.zeros((BC, BH), dtype=tl.float32)
    du = tl.full((BC, BH), float("inf"), dtype=tl.float32)
    du_as = tl.zeros((BC, BH), dtype=tl.int1)
    fdist = tl.zeros((BC,), dtype=tl.float32)
    last = tl.zeros((BC,), dtype=tl.int32)
    for i in range(K_NEAR):
        t = (i + 1) * step
        assigned, cls, dep, du, du_as, fdist, last = _step(
            t, step, cx, cy, cz, dx, dy, tan_el, assigned, cls, dep, du, du_as, fdist, last,
            ground, hard_h, canopy, surf, R, C, cell, world_w, world_h, see_m, crown_base, TREE_ID)
    for i in range(K_FAR):
        t = near_m + (i + 1) * far_step
        assigned, cls, dep, du, du_as, fdist, last = _step(
            t, far_step, cx, cy, cz, dx, dy, tan_el, assigned, cls, dep, du, du_as, fdist, last,
            ground, hard_h, canopy, surf, R, C, cell, world_w, world_h, see_m, crown_base, TREE_ID)
    # below the horizon with no hit within range: far ground (the last sample's surface), at the range
    far = (~assigned) & (el < 0)[None, :]
    cls = tl.where(far, last[:, None], cls)
    dep = tl.where(far, range_m, dep)
    # task area: the hit point inside the task's circle
    tx = tl.load(task_x + n)
    ty = tl.load(task_y + n)
    tr = tl.load(task_r + n)
    hx = cx + dx[:, None] * dep - tx
    hy = cy + dy[:, None] * dep - ty
    in_task = (dep > 0) & (hx * hx + hy * hy <= tr * tr) & (tr > 0)
    off = n * (H * W) + rows[None, :] * W + cols[:, None]
    m = cmask[:, None] & rmask[None, :]
    tl.store(out_cls + off, cls.to(tl.uint8), mask=m)
    tl.store(out_dep + off, dep, mask=m)
    tl.store(out_du + off, du, mask=m)
    tl.store(out_task + off, in_task.to(tl.uint8), mask=m)


class TritonGeometry:
    """Geometry (render.py) flattened for the kernels."""

    def __init__(self, geo: Geometry):
        self.ground = geo.ground.contiguous().float()
        self.hard_h = geo.hard_h.contiguous().float()
        self.canopy = geo.canopy.contiguous().float()
        self.surf = geo.hard_surf.contiguous().to(torch.int32)
        self.R, self.C, self.cell = geo.rows, geo.cols, float(geo.cell)
        self.world_w, self.world_h = float(geo.world_w), float(geo.world_h)


def terrain(tg: TritonGeometry, cam: dict, task: dict | None, cfg: ViewConfig = ViewConfig(), block_c: int = 32,
            num_warps: int = 1):
    """Terrain G-buffer: class [N, H, W] uint8, depth [N, H, W] (0 = sky), hard depth without forest [N, H, W]
    (inf = none; for the unit pass), task-area flag [N, H, W] uint8."""
    N, dev = cam["x"].shape[0], cam["x"].device
    W, H = cfg.width, cfg.height
    f = lambda v: v.contiguous().float()                                               # noqa: E731
    hh = torch.where(cam["ads"], cfg.ads_half_h, cfg.hip_half_h).float().contiguous()
    hv = torch.where(cam["ads"], cfg.ads_half_v, cfg.hip_half_v).float().contiguous()
    if task is None:
        z = torch.zeros(N, device=dev)
        task = {"x": z, "y": z, "radius": z}
    cls = torch.empty(N, H, W, dtype=torch.uint8, device=dev)
    dep = torch.empty(N, H, W, dtype=torch.float32, device=dev)
    du = torch.empty(N, H, W, dtype=torch.float32, device=dev)
    tk = torch.empty(N, H, W, dtype=torch.uint8, device=dev)
    k_near = round(cfg.near_m / cfg.step)
    k_far = round((cfg.range_m - cfg.near_m) / cfg.far_step)
    grid = (N, triton.cdiv(W, block_c))
    _terrain_kernel[grid](tg.ground, tg.hard_h, tg.canopy, tg.surf, tg.R, tg.C, tg.cell, tg.world_w, tg.world_h,
                          f(cam["x"]), f(cam["y"]), f(cam["z"]), f(cam["yaw"]), f(cam["pitch"]), hh, hv,
                          f(task["x"]), f(task["y"]), f(task["radius"]), cls, dep, du, tk,
                          cfg.near_m, cfg.step, cfg.far_step, cfg.range_m, cfg.forest_see_m, cfg.crown_base,
                          W=W, H=H, BC=block_c, BH=triton.next_power_of_2(H), K_NEAR=k_near, K_FAR=k_far,
                          TREE_ID=TREE, num_warps=num_warps)
    return cls, dep, du, tk


# ---- unit pass + compact G-buffer (M3 §7: 5 bytes per pixel + a unit table per agent) ------------------------------

@triton.jit
def _units_kernel(c0_ptr, c1_ptr, r0_ptr, r1_ptr, d_ptr, valid_ptr, force_ptr, du_ptr, tdep_ptr,
                  out_slot, out_cov, out_dep, vis_any,
                  K: tl.constexpr, W: tl.constexpr, H: tl.constexpr, BC: tl.constexpr, BH: tl.constexpr):
    n = tl.program_id(0)
    cb = tl.program_id(1)
    cols = cb * BC + tl.arange(0, BC)
    rows = tl.arange(0, BH)
    m = (cols < W)[:, None] & (rows < H)[None, :]
    off = n * (H * W) + rows[None, :] * W + cols[:, None]
    du = tl.load(du_ptr + off, mask=m, other=0.0)
    colf = cols.to(tl.float32)
    rowf = rows.to(tl.float32)
    best_d = tl.full((BC, BH), float("inf"), dtype=tl.float32)
    best_c = tl.zeros((BC, BH), dtype=tl.float32)
    best_k = tl.full((BC, BH), 255, dtype=tl.int32)
    cen_d = tl.full((BC, BH), float("inf"), dtype=tl.float32)
    for k in range(K):
        base = n * K + k
        v = tl.load(valid_ptr + base)
        if v != 0:
            a0 = tl.load(c0_ptr + base)
            a1 = tl.load(c1_ptr + base)
            b0 = tl.load(r0_ptr + base)
            b1 = tl.load(r1_ptr + base)
            d = tl.load(d_ptr + base)
            fz = tl.load(force_ptr + base)
            cc = tl.minimum(tl.maximum(tl.minimum(colf + 1, a1) - tl.maximum(colf, a0), 0.0), 1.0)
            rc = tl.minimum(tl.maximum(tl.minimum(rowf + 1, b1) - tl.maximum(rowf, b0), 0.0), 1.0)
            cov = cc[:, None] * rc[None, :]
            front = (cov > 0) & ((d < du) | (fz != 0)) & m
            seen = tl.max(tl.max(front.to(tl.int32), 1), 0)
            if seen != 0:
                tl.atomic_max(vis_any + base, 1)
            near = front & (d < best_d)
            best_d = tl.where(near, d, best_d)
            best_c = tl.where(near, cov, best_c)
            best_k = tl.where(near, k, best_k)
            cin = (((colf + 0.5) >= a0) & ((colf + 0.5) <= a1))[:, None] & (((rowf + 0.5) >= b0) & ((rowf + 0.5) <= b1))[None, :]
            cen_d = tl.where(front & cin & (d < cen_d), d, cen_d)
    tdep = tl.load(tdep_ptr + off, mask=m, other=0.0)
    dep = tl.where(cen_d < float("inf"), cen_d, tdep)
    tl.store(out_slot + off, best_k.to(tl.uint8), mask=m)
    tl.store(out_cov + off, (best_c * 255.0 + 0.5).to(tl.uint8), mask=m)
    tl.store(out_dep + off, dep.to(tl.float16), mask=m)


TABLE = ("friend", "enemy") + tuple(f"kind_{k}" for k in KINDS) + (
    "facing_me", "aim_at_me", "motion_across", "motion_closing", "task_area")


def unit_table(cam: dict, units: dict, task: dict | None, cfg: ViewConfig = ViewConfig()):
    """Per agent and sight-list slot: the unit's box in pixels (c0, c1, r0, r1), distance, whether it can show in the
    view, and its table row (TABLE order, fp16) [N, K, len(TABLE)]."""
    W, H = cfg.width, cfg.height
    hh = torch.where(cam["ads"], cfg.ads_half_h, cfg.hip_half_h)[:, None]
    hv = torch.where(cam["ads"], cfg.ads_half_v, cfg.hip_half_v)[:, None]
    c = {k: v[:, None] for k, v in cam.items()}
    ux, uy = units["x"] - c["x"], units["y"] - c["y"]
    d = torch.sqrt(ux * ux + uy * uy).clamp(min=0.3)
    b = _wrap(torch.atan2(uy, ux) - c["yaw"])
    half = torch.asin((units["radius"] / d).clamp(max=1.0))
    c0, c1 = (hh - (b + half)) / (2 * hh) * W, (hh - (b - half)) / (2 * hh) * W
    top_e = torch.atan2(units["z"] + units["height"] - c["z"], d) - c["pitch"]
    bot_e = torch.atan2(units["z"] - c["z"], d) - c["pitch"]
    r0, r1 = (hv - top_e) / (2 * hv) * H, (hv - bot_e) / (2 * hv) * H
    valid = units["mask"] & (b.abs() < hh + half) & (r1 > 0) & (r0 < H)
    to_me, los = torch.atan2(-uy, -ux), torch.atan2(uy, ux)
    cols = [(~units["enemy"]).float(), units["enemy"].float()]
    cols += list(F.one_hot(units["kind"].clamp(0, len(KINDS) - 1), len(KINDS)).float().unbind(-1))
    cols += [torch.cos(units["heading"] - to_me), torch.cos(units["aim"] - to_me).clamp(min=0) ** 16,
             (-units["vx"] * torch.sin(los) + units["vy"] * torch.cos(los)) / 5.0,
             -(units["vx"] * torch.cos(los) + units["vy"] * torch.sin(los)) / 5.0]
    if task is not None:
        r = task["radius"][:, None]
        cols.append((((units["x"] - task["x"][:, None]) ** 2 + (units["y"] - task["y"][:, None]) ** 2 <= r * r)
                     & (r > 0)).float())
    else:
        cols.append(torch.zeros_like(d))
    f = lambda v: v.float().contiguous()                                                   # noqa: E731
    return {"c0": f(c0), "c1": f(c1), "r0": f(r0), "r1": f(r1), "d": f(d),
            "valid": valid.to(torch.int32).contiguous(), "table": torch.stack(cols, -1).half()}


@dataclass
class GBuffer:
    """Compact view: per pixel the terrain class (bits 0-3) + terrain-in-task-area (bit 7), the hitscan depth (fp16,
    0 = sky), the covering unit's slot (255 = none) and its coverage (0-255); per agent the unit table."""
    cls: torch.Tensor          # [N, H, W] uint8
    depth: torch.Tensor        # [N, H, W] float16
    slot: torch.Tensor         # [N, H, W] uint8
    cov: torch.Tensor          # [N, H, W] uint8
    table: torch.Tensor        # [N, K, len(TABLE)] float16
    pitch: torch.Tensor        # [N] (for the height channel)
    ads: torch.Tensor          # [N] bool


def render_fast(tg: TritonGeometry, cam: dict, units: dict, task: dict | None,
                cfg: ViewConfig = ViewConfig(), block_c: int = 32) -> GBuffer:
    """The view as a compact G-buffer (terrain kernel + unit kernel). expand() gives render.py's 23 channels."""
    N, dev = cam["x"].shape[0], cam["x"].device
    W, H = cfg.width, cfg.height
    cls, tdep, du, tk = terrain(tg, cam, task, cfg, block_c)
    ut = unit_table(cam, units, task, cfg)
    K = ut["d"].shape[1]
    slot = torch.empty(N, H, W, dtype=torch.uint8, device=dev)
    cov = torch.empty(N, H, W, dtype=torch.uint8, device=dev)
    dep = torch.empty(N, H, W, dtype=torch.float16, device=dev)
    vis = torch.zeros(N, K, dtype=torch.int32, device=dev)
    force = torch.zeros(N, K, dtype=torch.int32, device=dev)
    args = lambda sel, fz, vz: (ut["c0"][sel], ut["c1"][sel], ut["r0"][sel], ut["r1"][sel], ut["d"][sel],  # noqa: E731
                                ut["valid"][sel], fz, du[sel], tdep[sel])
    if K > 0:
        grid = (N, triton.cdiv(W, block_c))
        _units_kernel[grid](*args(slice(None), force, vis), slot, cov, dep, vis,
                            K=K, W=W, H=H, BC=block_c, BH=triton.next_power_of_2(H), num_warps=1)
        # a unit in the sight list that the coarse grid hides entirely: draw it without the depth test (as render.py)
        missing = (ut["valid"] > 0) & (vis == 0)
        rows = missing.any(1).nonzero().squeeze(-1)
        if rows.numel():
            n2 = rows.numel()
            s2 = torch.empty(n2, H, W, dtype=torch.uint8, device=dev)
            c2 = torch.empty_like(s2)
            d2 = torch.empty(n2, H, W, dtype=torch.float16, device=dev)
            v2 = torch.zeros(n2, K, dtype=torch.int32, device=dev)
            a = args(rows, missing[rows].to(torch.int32).contiguous(), v2)
            _units_kernel[(n2, triton.cdiv(W, block_c))](*[t.contiguous() for t in a], s2, c2, d2, v2,
                                                         K=K, W=W, H=H, BC=block_c, BH=triton.next_power_of_2(H),
                                                         num_warps=1)
            slot[rows], cov[rows], dep[rows] = s2, c2, d2
    else:
        slot.fill_(255)
        cov.zero_()
        dep.copy_(tdep.half())
    return GBuffer(cls | (tk << 7), dep, slot, cov, ut["table"], cam["pitch"].float(), cam["ads"])


def expand(gb: GBuffer, cfg: ViewConfig = ViewConfig()) -> torch.Tensor:
    """Compact G-buffer -> render.py's channels [N, N_CH, H, W] (float32)."""
    N, H, W = gb.cls.shape
    dev = gb.cls.device
    out = torch.zeros(N, N_CH, H, W, device=dev)
    c = gb.cov.float() / 255.0
    has = gb.slot != 255
    c = c * has
    cls = (gb.cls & 0x0F).long()
    tbit = ((gb.cls >> 7) & 1).float()
    out[:, CH["surf_sky"]:CH["surf_sky"] + len(SURFACES)] = (F.one_hot(cls, len(SURFACES)).permute(0, 3, 1, 2).float()
                                                            * (1 - c)[:, None])
    K = gb.table.shape[1]
    if K > 0:
        idx = gb.slot.long().clamp(max=K - 1).reshape(N, -1, 1).expand(-1, -1, gb.table.shape[-1])
        val = gb.table.float().gather(1, idx).reshape(N, H, W, -1).permute(0, 3, 1, 2) * c[:, None]
        for i, name in enumerate(TABLE[:-1]):
            out[:, CH[name]] = val[:, i]
        out[:, CH["task_area"]] = (1 - c) * tbit + val[:, -1]
    else:
        out[:, CH["task_area"]] = tbit
    d = gb.depth.float()
    lg = math.log1p(cfg.depth_scale)
    out[:, CH["depth"]] = torch.where(d > 0, torch.log1p(d) / lg, torch.zeros_like(d))
    hv = torch.where(gb.ads, cfg.ads_half_v, cfg.hip_half_v)
    el = gb.pitch[:, None] + hv[:, None] * (1 - 2 * (torch.arange(H, device=dev) + 0.5) / H)    # [N, H]
    out[:, CH["height"]] = d * torch.tan(el)[:, :, None] / 5.0
    return out


@triton.jit
def _expand_kernel(cls_ptr, dep_ptr, slot_ptr, cov_ptr, table_ptr, pitch_ptr, halfv_ptr, out_ptr, inv_lg,
                   K, HW, W: tl.constexpr, H: tl.constexpr, NT: tl.constexpr, NS: tl.constexpr,
                   C_DEPTH: tl.constexpr, C_HEIGHT: tl.constexpr, C_SURF: tl.constexpr, C_UNIT: tl.constexpr,
                   C_TASK: tl.constexpr, NC: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    p = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = p < HW
    src = n * HW + p
    cb = tl.load(cls_ptr + src, mask=m, other=0).to(tl.int32)
    d = tl.load(dep_ptr + src, mask=m, other=0.0).to(tl.float32)
    s = tl.load(slot_ptr + src, mask=m, other=255).to(tl.int32)
    has = s != 255
    c = tl.where(has, tl.load(cov_ptr + src, mask=m, other=0).to(tl.float32) / 255.0, 0.0)
    cls = cb & 15
    tbit = ((cb >> 7) & 1).to(tl.float32)
    dst = out_ptr + n * (NC * HW) + p
    pitch = tl.load(pitch_ptr + n)
    hv = tl.load(halfv_ptr + n)
    row = (p // W).to(tl.float32)
    el = pitch + hv * (1 - 2 * (row + 0.5) / H)
    tl.store(dst + C_DEPTH * HW, tl.where(d > 0, tl.log(1 + d) * inv_lg, 0.0).to(tl.bfloat16), mask=m)
    tl.store(dst + C_HEIGHT * HW, (d * tl.sin(el) / tl.cos(el) / 5.0).to(tl.bfloat16), mask=m)
    for i in tl.static_range(NS):
        tl.store(dst + (C_SURF + i) * HW, tl.where(cls == i, 1 - c, 0.0).to(tl.bfloat16), mask=m)
    trow = table_ptr + (n * K + tl.minimum(s, K - 1)) * NT
    for i in tl.static_range(NT - 1):
        v = tl.load(trow + i, mask=m & has, other=0.0).to(tl.float32)
        tl.store(dst + (C_UNIT + i) * HW, (v * c).to(tl.bfloat16), mask=m)
    vt = tl.load(trow + NT - 1, mask=m & has, other=0.0).to(tl.float32)
    tl.store(dst + C_TASK * HW, ((1 - c) * tbit + c * vt).to(tl.bfloat16), mask=m)


def expand_fast(gb: GBuffer, cfg: ViewConfig = ViewConfig(), block: int = 1024) -> torch.Tensor:
    """expand() in one kernel, bf16 output [N, N_CH, H, W] (the CNN's input)."""
    N, H, W = gb.cls.shape
    K = max(1, gb.table.shape[1])
    table = gb.table if gb.table.shape[1] > 0 else torch.zeros(N, 1, len(TABLE), dtype=torch.float16,
                                                                   device=gb.cls.device)
    out = torch.empty(N, N_CH, H, W, dtype=torch.bfloat16, device=gb.cls.device)
    hv = torch.where(gb.ads, cfg.ads_half_v, cfg.hip_half_v).float().contiguous()
    unit0 = CH[TABLE[0]]
    assert [CH[t] for t in TABLE[:-1]] == list(range(unit0, unit0 + len(TABLE) - 1))
    _expand_kernel[(N, triton.cdiv(H * W, block))](
        gb.cls, gb.depth, gb.slot, gb.cov, table.contiguous(), gb.pitch.contiguous(), hv, out,
        1.0 / math.log1p(cfg.depth_scale), K, H * W, W=W, H=H, NT=len(TABLE), NS=len(SURFACES),
        C_DEPTH=CH["depth"], C_HEIGHT=CH["height"], C_SURF=CH["surf_sky"], C_UNIT=unit0, C_TASK=CH["task_area"],
        NC=N_CH, BLOCK=block, num_warps=4)
    return out
