"""Decodable belief: what the agent has seen this episode, as a local top-down map (M3 §7, E6; user decision
2026-12-01, run px7). Training and readouts only: the actor never reads any of this.

The policy sees only its first-person view; its GRU state is the belief. A decoder (FusionPolicy.belief_dec) is trained
to reconstruct from that state the map around the agent, all round (CRITIC_GEO: 80 x 80 m, 2 m cells, rotated with its
heading), scored only where the agent has actually looked this episode. So the belief is asked to hold what was seen,
not to guess what never was.

Per cell of that map:
- terrain class (CLASSES): open, road, water, trees, obstacle (building / wall / hedge), from the sim's 2 m layers;
- age: control steps since the cell was last in view (0 = in view now; "never" = not seen this episode);
- enemy: an enemy was seen in the cell, at most ENEMY_HORIZON steps ago, and the cell hasn't been seen empty since.

"In view" comes from the rendered view itself, like a 2D lidar: per image column, every cell along the column's ray up
to the farthest surface that column shows (so walls and buildings hide what is behind them), plus the 5 m all-round
awareness radius of the sim. The tracker keeps one world grid per row, reset at death and at episode end.
"""
from __future__ import annotations

import math

import torch

import swarmfront as sf

from .obs import CRITIC_GEO, CropGeometry
from .render import CH, ViewConfig

CLASSES = ("open", "road", "water", "trees", "obstacle")
N_CLASSES = len(CLASSES)
NEVER = -30000              # last-seen step of a cell not seen this episode (int16)
ENEMY_HORIZON = 100         # steps (10 s) an unconfirmed enemy sighting stays in the belief
AGE_NEVER = 127             # packed target: age 0..126 (clamped), 127 = never seen; bit 7 = enemy
AGE_BINS = ((0, 1), (1, 11), (11, 51), (51, 127))    # readout bins: in view now, 0.1-1 s, 1-5 s, > 5 s ago
NEAR_M = 5.0                # all-round awareness radius (World::kSightNear)
_CLASS_CACHE: dict = {}


def class_grid(static: torch.Tensor) -> torch.Tensor:
    """obs.static_tensor -> [H, W] long terrain class per sim cell (CLASSES). Priority: obstacle > trees > water >
    road > open."""
    key = (static.data_ptr(), tuple(static.shape))
    g = _CLASS_CACHE.get(key)
    if g is not None:
        return g
    if len(_CLASS_CACHE) > 8:
        _CLASS_CACHE.clear()
    names = sf.body_static_layer_names()
    terr = static[1:8].argmax(0)                          # grass, field, road, forest, water, building, bridge
    lay = {n: static[names.index(n)] for n in ("building_height", "canopy_height", "wall_height", "hedge_height")}
    g = torch.zeros_like(terr)
    g = torch.where((terr == 2) | (terr == 6), 1, g)                                   # road, bridge
    g = torch.where(terr == 4, 2, g)                                                   # water
    g = torch.where((terr == 3) | (lay["canopy_height"] > 0.005), 3, g)                # forest, trees
    hard = (lay["building_height"] > 0.005) | (lay["wall_height"] > 0.025) | (lay["hedge_height"] > 0.025)
    g = torch.where((terr == 5) | hard, 4, g)                                          # building, wall, hedge
    _CLASS_CACHE[key] = g
    return g


def crop_cells(pose: torch.Tensor, grid_hw: tuple[int, int], world_wh, g: CropGeometry = CRITIC_GEO):
    """pose [n, 4] -> (flat world-grid index [n, rows * cols], inside the world [n, rows * cols]) of the cells of g's
    window around each agent (agent frame, rotated with its heading; nearest cell)."""
    u, v = g.cell_offsets(pose.device)
    x, y, h = pose[:, 0, None, None], pose[:, 1, None, None], pose[:, 2, None, None]
    c, s = torch.cos(h), torch.sin(h)
    wx, wy = x + c * u - s * v, y + s * u + c * v
    Hg, Wg = grid_hw
    W, H = world_wh
    inside = (wx >= 0) & (wx < W) & (wy >= 0) & (wy < H)
    ix = (wx / W * Wg).floor().long().clamp(0, Wg - 1)
    iy = (wy / H * Hg).floor().long().clamp(0, Hg - 1)
    return (iy * Wg + ix).flatten(1), inside.flatten(1)


class BeliefTracker:
    """Per row: when each world cell was last in view, and when an enemy was last seen in it (episode steps)."""

    def __init__(self, rows: int, grid_hw: tuple[int, int], world_wh, device, cfg: ViewConfig = ViewConfig()):
        self.hw, self.wh, self.cfg = grid_hw, world_wh, cfg
        Hg, Wg = grid_hw
        self.seen = torch.full((rows, Hg * Wg), NEVER, dtype=torch.int16, device=device)
        self.enemy = torch.full_like(self.seen, NEVER)
        self.t = 0
        r = torch.arange(0.5, cfg.range_m, 1.0, device=device)                  # ray samples every 1 m (2 m cells)
        self.ray = r
        cell = world_wh[0] / Wg
        k = int(math.ceil(NEAR_M / cell))
        off = torch.stack(torch.meshgrid(torch.arange(-k, k + 1, device=device), torch.arange(-k, k + 1, device=device),
                                         indexing="ij"), -1).reshape(-1, 2).float() * cell
        self.near = off[(off ** 2).sum(-1) <= NEAR_M ** 2]                       # [M, 2] metres (dy, dx)

    def reset_rows(self, rows: torch.Tensor) -> None:
        """rows [R] bool: death or episode end; nothing carries over."""
        self.seen[rows] = NEVER
        self.enemy[rows] = NEVER

    def new_episode(self) -> None:
        self.seen.fill_(NEVER)
        self.enemy.fill_(NEVER)
        self.t = 0

    def _flat(self, wx: torch.Tensor, wy: torch.Tensor):
        Hg, Wg = self.hw
        W, H = self.wh
        ok = (wx >= 0) & (wx < W) & (wy >= 0) & (wy < H)
        ix = (wx / W * Wg).floor().long().clamp(0, Wg - 1)
        iy = (wy / H * Hg).floor().long().clamp(0, Hg - 1)
        return iy * Wg + ix, ok

    @torch.no_grad()
    def update(self, idx: torch.Tensor, ob: dict, view: torch.Tensor) -> None:
        """One control step. idx [n] the rows with a rendered view [n, N_CH, H, W] (view.render_view of ob[idx]);
        ob: the full step's rows (pose, arm, ent, ent_mask)."""
        n = idx.numel()
        if n:
            cfg = self.cfg
            pose = ob["pose"][idx]
            x, y, yaw = pose[:, 0], pose[:, 1], pose[:, 2]
            d = torch.expm1(view[:, CH["depth"]].float() * math.log1p(cfg.depth_scale))        # [n, H, W] m, sky 0
            far = d.amax(1).clamp(max=cfg.range_m)                                              # [n, W] per column
            ads = ob["arm"][idx, 1] > 0.5
            hh = torch.where(ads, cfg.ads_half_h, cfg.hip_half_h)
            colc = (torch.arange(cfg.width, device=d.device) + 0.5) / cfg.width
            az = yaw[:, None] + hh[:, None] * (1 - 2 * colc)                                   # column 0 = left
            r = self.ray
            wx = x[:, None, None] + torch.cos(az)[..., None] * r                               # [n, W, K]
            wy = y[:, None, None] + torch.sin(az)[..., None] * r
            ok = r <= far[..., None]
            wx = torch.cat([wx.flatten(1), x[:, None] + self.near[None, :, 1]], 1)
            wy = torch.cat([wy.flatten(1), y[:, None] + self.near[None, :, 0]], 1)
            ok = torch.cat([ok.flatten(1), torch.ones(n, self.near.shape[0], dtype=torch.bool, device=d.device)], 1)
            cell, inside = self._flat(wx, wy)
            ok = ok & inside
            rr = idx[:, None].expand_as(cell)
            self.seen[rr[ok], cell[ok]] = self.t
            # enemies in the sight list (agent frame -> world): seen now, there
            e, m = ob["ent"][idx], ob["ent_mask"][idx] & (ob["ent"][idx][..., 9] > 0.5)
            fx, fy = e[..., 0] * 40.0, e[..., 1] * 40.0
            c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
            ecell, ein = self._flat(x[:, None] + fx * c - fy * s, y[:, None] + fx * s + fy * c)
            ok = m & ein
            er = idx[:, None].expand_as(ecell)
            self.seen[er[ok], ecell[ok]] = self.t
            self.enemy[er[ok], ecell[ok]] = self.t
        self.t += 1

    @torch.no_grad()
    def targets(self, rows: torch.Tensor, pose: torch.Tensor, g: CropGeometry = CRITIC_GEO) -> torch.Tensor:
        """rows [n], their pose [n, 4] -> packed [n, g.rows, g.cols] uint8 (call after update at the same step):
        bits 0-6 age in steps (0..126, AGE_NEVER = not seen this episode / outside the world), bit 7 enemy."""
        cell, inside = crop_cells(pose, self.hw, self.wh, g)
        last = self.seen[rows[:, None], cell].long()                     # step this cell was last in view
        age = torch.where(inside & (last > NEVER), (self.t - 1 - last).clamp(0, AGE_NEVER - 1), AGE_NEVER)
        en = self.enemy[rows[:, None], cell].long()
        enemy = inside & (en > NEVER) & (en >= last) & (self.t - 1 - en <= ENEMY_HORIZON)
        return (age | (enemy.long() << 7)).to(torch.uint8).reshape(-1, g.rows, g.cols)


def unpack(packed: torch.Tensor):
    """packed targets -> (age [..] long, enemy [..] bool)."""
    p = packed.long()
    return p & 127, (p >> 7) > 0


def terrain_targets(static: torch.Tensor, pose: torch.Tensor, world_wh, g: CropGeometry = CRITIC_GEO) -> torch.Tensor:
    """pose [n, 4] -> [n, g.rows, g.cols] long terrain class around each agent (CLASSES)."""
    cls = class_grid(static)
    cell, _ = crop_cells(pose, cls.shape, world_wh, g)
    return cls.flatten()[cell].reshape(-1, g.rows, g.cols)


def belief_loss(pred: torch.Tensor, terrain: torch.Tensor, packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """pred [N, N_CLASSES + 1, rows, cols] (class logits, enemy logit), terrain [N, rows, cols], packed [N, rows, cols]
    -> per-row (class loss summed over seen cells, enemy loss summed over all cells) [N] each. Class: cross-entropy where
    the cell was seen this episode; enemy: binary cross-entropy everywhere (a never-seen cell holds no remembered enemy),
    positives weighted 20x (rare)."""
    age, enemy = unpack(packed)
    seen = (age < AGE_NEVER).float()
    ce = torch.nn.functional.cross_entropy(pred[:, :N_CLASSES], terrain, reduction="none")
    bce = torch.nn.functional.binary_cross_entropy_with_logits(pred[:, N_CLASSES], enemy.float(), reduction="none",
                                                               pos_weight=torch.tensor(20.0, device=pred.device))
    return (ce * seen).flatten(1).sum(-1), bce.flatten(1).sum(-1)


@torch.no_grad()
def belief_counts(pred: torch.Tensor, terrain: torch.Tensor, packed: torch.Tensor, rowmask: torch.Tensor) -> dict:
    """Sums behind belief_readout (to pool over many batches): per age bin (AGE_BINS) cells, correct cells, cells of
    the majority class (open), obstacle cells and correct obstacle cells; remembered-enemy true / false positives and
    misses. Rows where rowmask [N] is set."""
    age, enemy = unpack(packed)
    m = rowmask[:, None, None]
    cls = pred[:, :N_CLASSES].argmax(1)
    out = {}
    for lo, hi in AGE_BINS:
        k = m & (age >= lo) & (age < hi)
        ob = k & (terrain == CLASSES.index("obstacle"))
        tag = f"{lo}_{hi - 1}"
        out.update({f"cells_{tag}": float(k.sum()), f"ok_{tag}": float(((cls == terrain) & k).sum()),
                    f"open_{tag}": float(((terrain == 0) & k).sum()), f"obst_{tag}": float(ob.sum()),
                    f"obst_ok_{tag}": float(((cls == terrain) & ob).sum())})
    pe, te = (pred[:, N_CLASSES] > 0) & m, enemy & m
    out.update(enemy_tp=float((pe & te).sum()), enemy_fp=float((pe & ~te).sum()), enemy_fn=float((~pe & te).sum()))
    return out


def readout_of(c: dict) -> dict:
    """belief_counts sums -> accuracy per age bin next to the majority-class baseline (always "open"), obstacle
    recall, remembered-enemy recall / precision."""
    out = {}
    for lo, hi in AGE_BINS:
        tag = f"{lo}_{hi - 1}"
        n = max(c[f"cells_{tag}"], 1.0)
        out[f"acc_{tag}"] = c[f"ok_{tag}"] / n
        out[f"base_{tag}"] = c[f"open_{tag}"] / n
        out[f"obst_recall_{tag}"] = c[f"obst_ok_{tag}"] / max(c[f"obst_{tag}"], 1.0)
        out[f"cells_{tag}"] = c[f"cells_{tag}"]
    out["enemy_recall"] = c["enemy_tp"] / max(c["enemy_tp"] + c["enemy_fn"], 1.0)
    out["enemy_precision"] = c["enemy_tp"] / max(c["enemy_tp"] + c["enemy_fp"], 1.0)
    out["enemy_cells"] = c["enemy_tp"] + c["enemy_fn"]
    return out


def belief_readout(pred: torch.Tensor, terrain: torch.Tensor, packed: torch.Tensor, rowmask: torch.Tensor) -> dict:
    """Accuracy of the decoded map per age bin (AGE_BINS), next to the majority-class baseline (always "open"), the
    obstacle recall, and the remembered-enemy recall / precision, over rows where rowmask [N] is set."""
    return readout_of(belief_counts(pred, terrain, packed, rowmask))
