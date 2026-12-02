"""Belief-token grids and their training targets (M3 §7, E6, run px8; user decisions 2026-12-01). Training and
readouts only: the actor never reads a target.

Two grids, both north-up in the agent's episode frame (its spawn pose; positions in it come from integrating its own
movement) and centred on the agent's patch:
    FINE    10 x 10 patches of 8 m, each patch 4 x 4 cells of 2 m   -> 40 x 40 cells, +-40 m
    COARSE   8 x 8 patches of 32 m, each patch 4 x 4 cells of 8 m   -> 32 x 32 cells, +-128 m
Cell (i, j) of a grid: i along the episode frame's y (left at spawn), j along its x (ahead at spawn); the grid's first
patch is the agent's patch - patches / 2 on each axis.

What each grid holds (user decisions 2026-12-01, after the first pre-training): the fine grid the terrain and the
units around the agent (dynamic: their confidence should fade once out of view), the coarse grid the terrain and the
instruction only (no units).
    fine:   terrain class, obstacle height, moving units (teammates, enemies): occupancy and velocity
    coarse: terrain class, obstacle height, own task area on its verb's channel (no goal-edge marker: today's goals,
            <= 120 m, always fall inside the +-128 m grid; user decision 2026-12-01: no hand-weighted marker cells)

Targets per cell, packed in two uint8 maps per grid (A, B; channels a grid doesn't hold stay 0):
    A: terrain class (3 bits, CLASSES; coarse: the majority of its 4 x 4 sub-cells of 2 m)
       | look age bin << 3 (3 bits: 0 never looked at this episode, 1 in view now, 2 0.1-1 s ago, 3 1-5 s, 4 > 5 s;
         coarse: its most recently seen sub-cell) | enemy << 6 | teammate << 7
    B: coarse: own task area | obstacle height << 2 (6 bits, 0.25 m steps, max 15.75 m)
       fine: the look-age bin of the enemy in the cell (2 bits, readouts only: 0 in the sight list now, 1 seen within
             5 s, 2 longer ago, 3 never) | obstacle height << 2
    V (fine): velocity of the units in the cell (mean; teammates x, y, enemies x, y; episode frame; int8, 0.05 m/s)
    O (fine): where in the cell the units are (mean offset from the cell's corner, as a share of the cell, x and y per
              kind; uint8 / 255; the CenterPoint-style sub-cell offset, user decision 2026-12-01)
Moving units (user decision 2026-12-01: one rule for all, two losses): every live unit in the window at its true
position now (UNIT_TARGETS "all"; "seen": only units the agent has had in its sight list this episode), whether the
agent sees it or not. The belief learns its own confidence from the losses (belief_map.map_loss): occupancy by per-cell
cross-entropy (unweighted: the best output is the probability the cell is occupied given what the agent has observed,
sharp when seen, spreading and fading after), velocity with a learned uncertainty per cell (error^2 e^-s / 2 + s), so
the cells it can't predict weigh less. Own task area: the cell centre inside its task's circle (the channel is chosen
by its verb, TASK_CHANNELS).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import swarmfront as sf

from .belief import NEVER
from .obs import VERBS

# terrain classes of the belief maps (user decision 2026-12-01: walls and hedges as classes of their own)
CLASSES = ("open", "road", "water", "trees", "building", "wall", "hedge")
N_CLS = len(CLASSES)
_CLASS_CACHE: dict = {}


def class_grid(static: torch.Tensor) -> torch.Tensor:
    """obs.static_tensor -> [H, W] long CLASSES per sim cell. Priority: building > wall > hedge > trees > water > road
    > open."""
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
    g = torch.where((terr == 2) | (terr == 6), 1, g)
    g = torch.where(terr == 4, 2, g)
    g = torch.where((terr == 3) | (lay["canopy_height"] > 0.005), 3, g)
    g = torch.where(lay["hedge_height"] > 0.025, 6, g)
    g = torch.where(lay["wall_height"] > 0.025, 5, g)
    g = torch.where((terr == 5) | (lay["building_height"] > 0.005), 4, g)
    _CLASS_CACHE[key] = g
    return g

UNIT_TARGETS = "all"     # moving units scored: "all" live ones, or "seen": only units this agent has had in its sight
                         # list this episode (by the sim's unit id; a label only; train.py --unit-targets)
VEL_STEP = 0.05                                          # m/s per int8 step of the velocity targets
UNIT_AGE_EDGES = (1, 51)                                 # readout bins of a unit's look age: now, <= 5 s, longer, never
AGE_EDGES = (0, 1, 11, 51)                               # age bins 1..4 start at these steps
TASK_CHANNELS = ("survive", "engage_from", "attack_area", "move_to")
HEIGHT_STEP = 0.25


@dataclass(frozen=True)
class Grid:
    patch_m: float
    patches: int
    cells_per_patch: int = 4

    @property
    def cell_m(self) -> float:
        return self.patch_m / self.cells_per_patch

    @property
    def cells(self) -> int:
        return self.patches * self.cells_per_patch


FINE = Grid(8.0, 10)
COARSE = Grid(32.0, 8)
GRIDS = (FINE, COARSE)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def to_frame(frame: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """frame [n, 3] (spawn x, y, heading), world points [n, ..., 2] -> episode-frame points [n, ..., 2]."""
    shape = (-1,) + (1,) * (xy.dim() - 2)
    c, s = torch.cos(frame[:, 2]).view(shape), torch.sin(frame[:, 2]).view(shape)
    dx, dy = xy[..., 0] - frame[:, 0].view(shape), xy[..., 1] - frame[:, 1].view(shape)
    return torch.stack([dx * c + dy * s, -dx * s + dy * c], -1)


def to_world(frame: torch.Tensor, ep: torch.Tensor) -> torch.Tensor:
    shape = (-1,) + (1,) * (ep.dim() - 2)
    c, s = torch.cos(frame[:, 2]).view(shape), torch.sin(frame[:, 2]).view(shape)
    x, y = ep[..., 0], ep[..., 1]
    return torch.stack([frame[:, 0].view(shape) + x * c - y * s, frame[:, 1].view(shape) + x * s + y * c], -1)


def patch_index(g: Grid, rel: torch.Tensor) -> torch.Tensor:
    """Episode-frame position [n, 2] -> the agent's patch [n, 2] (long, x then y)."""
    return torch.floor(rel / g.patch_m).long()


def grid_origin(g: Grid, pidx: torch.Tensor) -> torch.Tensor:
    """Agent's patch [n, 2] -> episode-frame corner (x, y) of the grid's first cell [n, 2] (metres)."""
    return (pidx - g.patches // 2).float() * g.patch_m


def cell_centres(g: Grid, pidx: torch.Tensor, sub: int = 1) -> torch.Tensor:
    """[n, cells * sub, cells * sub, 2] episode-frame centres of the grid's cells (sub > 1: of sub x sub sub-cells)."""
    k = g.cells * sub
    step = g.cell_m / sub
    a = (torch.arange(k, device=pidx.device, dtype=torch.float32) + 0.5) * step
    o = grid_origin(g, pidx)
    x = o[:, 0, None, None] + a[None, None, :]
    y = o[:, 1, None, None] + a[None, :, None]
    return torch.stack([x.expand(-1, k, k), y.expand(-1, k, k)], -1)


def token_centres(g: Grid, pidx: torch.Tensor) -> torch.Tensor:
    """[n, patches * patches, 2] episode-frame centres of the grid's patches (= its tokens, row-major in y then x)."""
    a = (torch.arange(g.patches, device=pidx.device, dtype=torch.float32) + 0.5) * g.patch_m
    o = grid_origin(g, pidx)
    x = (o[:, 0, None, None] + a[None, None, :]).expand(-1, g.patches, g.patches)
    y = (o[:, 1, None, None] + a[None, :, None]).expand(-1, g.patches, g.patches)
    return torch.stack([x, y], -1).flatten(1, 2)


def height_grid(static: torch.Tensor) -> torch.Tensor:
    """obs.static_tensor -> [H, W] tallest obstacle per sim cell (building, canopy, wall, hedge), metres."""
    names = sf.body_static_layer_names()
    return torch.stack([static[names.index("building_height")] * 10.0, static[names.index("canopy_height")] * 10.0,
                        static[names.index("wall_height")] * 2.0, static[names.index("hedge_height")] * 2.0]).amax(0)


class MapTargets:
    """Per row: when each world cell was last in view (belief.BeliefTracker's grid) and when each entity was last in
    its sight list. Builds the packed targets of both grids."""

    def __init__(self, rows: int, n_ent: int, device, slots: int = 0):
        self.last_ent = torch.full((rows, n_ent), NEVER, dtype=torch.int16, device=device)
        self.last_xy = torch.zeros(rows, n_ent, 2, device=device)          # world place at the last sight
        self.assign = torch.full((rows, slots), -1, dtype=torch.long, device=device)   # slot -> unit index (px9)

    def reset_rows(self, rows: torch.Tensor) -> None:
        self.last_ent[rows] = NEVER
        self.assign[rows] = -1

    def new_episode(self, n_ent: int | None = None) -> None:
        if n_ent is not None and n_ent != self.last_ent.shape[1]:
            dev = self.last_ent.device
            self.last_ent = torch.full((self.last_ent.shape[0], n_ent), NEVER, dtype=torch.int16, device=dev)
            self.last_xy = torch.zeros(self.last_ent.shape[0], n_ent, 2, device=dev)
        else:
            self.last_ent.fill_(NEVER)
        self.assign.fill_(-1)

    @torch.no_grad()
    def see(self, idx: torch.Tensor, sight: torch.Tensor, t: int, ent: torch.Tensor | None = None) -> None:
        """idx [n] agent rows, sight [R, K] entity indices (-1 = none) of this step; ent [E, 13] raw entity rows
        (their places are kept as the last-seen places)."""
        s = sight[idx].long()
        ok = s >= 0
        r = idx[:, None].expand_as(s)
        self.last_ent[r[ok], s[ok]] = t
        if ent is not None:
            from .obs import EN
            e_xy = torch.stack([ent[:, EN["x"]], ent[:, EN["y"]]], -1)
            self.last_xy[r[ok], s[ok]] = e_xy[s[ok]]

    @torch.no_grad()
    def slot_targets(self, idx, frame, pred: torch.Tensor, ent: torch.Tensor, side: torch.Tensor,
                     self_xy: torch.Tensor, t: int) -> torch.Tensor:
        """Unit-slot targets (px9, user decision 2026-12-02) for agent rows idx [n]: a slot keeps its unit (the sim's
        unit index, a label only) while that unit is alive, seen this episode and within SLOT_WINDOW of the agent, and
        the model didn't restart the slot this step (pred[..., 8]: a birth drops the old label) or drop it (existence
        logit <= 0) more than SLOT_GATE away from the unit; units without a slot
        go to free slots, nearest units first, each to the free slot whose predicted place (pred [n, K, SLOT_F], episode
        frame) is nearest, only within SLOT_GATE (greedy): a unit no slot has reached stays unlabelled. frame [n, 3],
        ent [E, 13], side [n], self_xy [n, 2] (world). -> [n, K, SLOT_T]: assigned, enemy, x, y, vx, vy (episode
        frame), look age (steps; 0 = in sight now), last-seen x, y (episode frame)."""
        from .obs import EN
        n, K = idx.numel(), self.assign.shape[1]
        dev = idx.device
        e_xy = torch.stack([ent[:, EN["x"]], ent[:, EN["y"]]], -1)
        ep = to_frame(frame, e_xy[None].expand(n, -1, -1))                        # [n, E, 2]
        me = to_frame(frame, self_xy[:, None])                                     # [n, 1, 2]
        le = self.last_ent[idx].long()
        off = (ep - me).abs().amax(-1)
        ok = ((ent[:, EN["alive"]] > 0.5)[None] & (le > NEVER) & (off <= SLOT_WINDOW)
              & (((e_xy[None] - self_xy[:, None]) ** 2).sum(-1) > 0.05 ** 2))      # [n, E]
        a = self.assign[idx]
        far = ((pred[..., 0:2] - ep.gather(1, a.clamp(min=0)[..., None].expand(-1, -1, 2))) ** 2).sum(-1) > SLOT_GATE ** 2
        lost = (pred[..., 6] <= 0) & far                       # the model dropped it and it is off its unit
        a = torch.where((a >= 0) & ok.gather(1, a.clamp(min=0)) & (pred[..., 8] < 0.5) & ~lost, a,
                        torch.full_like(a, -1))
        taken = torch.zeros(ok.shape, dtype=torch.long, device=dev).scatter_add_(1, a.clamp(min=0),
                                                                                 (a >= 0).long()) > 0
        new = ok & ~taken
        free = a < 0
        nf = free.sum(1)
        M = min(K, new.shape[1])
        dist, cand = torch.topk(torch.where(new, -off, torch.full_like(off, -1e9)), M, dim=1)   # nearest first
        cvalid = (dist > -1e8) & (torch.arange(M, device=dev)[None] < nf[:, None])
        if bool(cvalid.any()):
            cxy = ep.gather(1, cand[..., None].expand(-1, -1, 2))                  # [n, M, 2]
            cost = ((pred[:, :, None, 0:2] - cxy[:, None]) ** 2).sum(-1)            # [n, K, M]
            big = torch.tensor(float("inf"), device=dev)
            cost = torch.where(free[:, :, None] & cvalid[:, None, :] & (cost <= SLOT_GATE ** 2), cost, big)
            rr = torch.arange(n, device=dev)
            for _ in range(M):
                v, flat = cost.flatten(1).min(1)
                go = torch.isfinite(v)
                if not bool(go.any()):
                    break
                k, j = flat // M, flat % M
                r_, k_, j_ = rr[go], k[go], j[go]
                a[r_, k_] = cand[r_, j_]
                cost[r_, k_, :] = big
                cost[r_, :, j_] = big
        self.assign[idx] = a
        has = a >= 0
        ai = a.clamp(min=0)
        g2 = lambda x: x.gather(1, ai[..., None].expand(-1, -1, 2))
        team = ent[:, EN["team"]].round().long()
        vel = rotate_xy(torch.stack([ent[:, EN["vel_x"]], ent[:, EN["vel_y"]]], -1)[None].expand(n, -1, -1),
                        -frame[:, 2])
        last = to_frame(frame, self.last_xy[idx])
        out = torch.cat([has[..., None].float(), (team[ai] != side[:, None].long()).float()[..., None],
                         g2(ep), g2(vel), (t - le.gather(1, ai)).clamp(min=0).float()[..., None], g2(last)], -1)
        return out * has[..., None].float()

    @torch.no_grad()
    def build(self, idx, frame, pidx: dict, tracker, t: int, static, world_wh, ent: torch.Tensor, side: torch.Tensor,
              self_xy: torch.Tensor, verb, anchor_world, radius, chunk: int = 256) -> dict:
        """Packed targets for agent rows idx [n]. frame [n, 3] episode frames, pidx {Grid: [n, 2]} the grids' patches,
        tracker: belief.BeliefTracker (updated with this step's view; t = its step count - 1), ent [E, 13] raw entity
        rows (obs.EN), side [n] the agents' sides, self_xy [n, 2] their world positions, verb [n], anchor_world [n, 2],
        radius [n] (m) of each agent's task. -> {"fine_a", "fine_b", "fine_v", "coarse_a", "coarse_b"}."""
        from .obs import EN
        cls_g, h_g = class_grid(static), height_grid(static)
        Hs, Ws = cls_g.shape
        W, H = world_wh
        out = {}
        e_xy = torch.stack([ent[:, EN["x"]], ent[:, EN["y"]]], -1)
        e_alive = ent[:, EN["alive"]] > 0.5
        e_team = ent[:, EN["team"]].round().long()
        e_vel = torch.stack([ent[:, EN["vel_x"]], ent[:, EN["vel_y"]]], -1)
        out["fine_v"] = torch.zeros(idx.numel(), 4, FINE.cells, FINE.cells, dtype=torch.int8, device=idx.device)
        out["fine_o"] = torch.zeros(idx.numel(), 4, FINE.cells, FINE.cells, dtype=torch.uint8, device=idx.device)
        for name, g in (("fine", FINE), ("coarse", COARSE)):
            sub = 4 if g is COARSE else 1                       # coarse 8 m cell = 4 x 4 sim cells of 2 m
            A = torch.empty(idx.numel(), g.cells, g.cells, dtype=torch.uint8, device=idx.device)
            B = torch.empty_like(A)
            for s0 in range(0, idx.numel(), chunk):
                sl = slice(s0, s0 + chunk)
                rows, fr, pi = idx[sl], frame[sl], pidx[g][sl]
                n = rows.numel()
                pts = to_world(fr, cell_centres(g, pi, sub))                          # [n, k, k, 2]
                inside = (pts[..., 0] >= 0) & (pts[..., 0] < W) & (pts[..., 1] >= 0) & (pts[..., 1] < H)
                ix = (pts[..., 0] / W * Ws).floor().long().clamp(0, Ws - 1)
                iy = (pts[..., 1] / H * Hs).floor().long().clamp(0, Hs - 1)
                flat = iy * Ws + ix
                cls = cls_g.flatten()[flat]
                hgt = h_g.flatten()[flat] * inside
                last = tracker.seen[rows[:, None, None], flat].long()
                last = torch.where(inside, last, torch.full_like(last, NEVER))
                if sub > 1:                                                        # 4 x 4 sub-cells -> one 8 m cell
                    k = g.cells
                    blk = lambda x: x.view(n, k, sub, k, sub).permute(0, 1, 3, 2, 4).reshape(n, k, k, sub * sub)
                    cls = torch.nn.functional.one_hot(blk(cls), N_CLS).sum(-2).argmax(-1)
                    hgt = blk(hgt).amax(-1)
                    last = blk(last).amax(-1)
                age = (t - last).clamp(min=0)
                abin = torch.zeros_like(age)
                for b, edge in enumerate(AGE_EDGES):
                    abin = torch.where(age >= edge, b + 1, abin)
                abin = torch.where(last > NEVER, abin, 0)
                # units: cell of each (row, unit) pair on this grid
                o = grid_origin(g, pi)

                kk = g.cells * g.cells

                def splat(ok):
                    """Units (ok [n, E]) -> occupied [n, k, k], mean velocity (episode frame) [n, 2, k, k], the
                    smallest look-age bin of the units in each cell [n, k, k], mean offset in the cell (share of the
                    cell from its corner) [n, 2, k, k]."""
                    ep = to_frame(fr, e_xy[None].expand(n, -1, -1))
                    j = ((ep[..., 0] - o[:, None, 0]) / g.cell_m).floor().long()
                    i = ((ep[..., 1] - o[:, None, 1]) / g.cell_m).floor().long()
                    ok = ok & (i >= 0) & (i < g.cells) & (j >= 0) & (j < g.cells)
                    b = torch.arange(n, device=idx.device)[:, None].expand_as(i)[ok]
                    c = (i * g.cells + j)[ok]
                    cnt = torch.zeros(n, kk, device=idx.device).index_put_((b, c), torch.ones_like(c, dtype=torch.float),
                                                                          accumulate=True)
                    ve = rotate_xy(e_vel[None].expand(n, -1, -1), -fr[:, 2])[ok]           # world -> episode frame
                    vel = torch.stack([torch.zeros(n, kk, device=idx.device).index_put_((b, c), ve[:, a],
                                                                                         accumulate=True)
                                       for a in range(2)], 1) / cnt.clamp(min=1)[:, None]
                    fx = ((ep[..., 0] - o[:, None, 0]) / g.cell_m - j.float())[ok]           # 0..1 within the cell
                    fy = ((ep[..., 1] - o[:, None, 1]) / g.cell_m - i.float())[ok]
                    off = torch.stack([torch.zeros(n, kk, device=idx.device).index_put_((b, c), f, accumulate=True)
                                       for f in (fx, fy)], 1) / cnt.clamp(min=1)[:, None]
                    le = self.last_ent[rows].long()
                    ua = torch.where(le > NEVER, (t - le).clamp(min=0), torch.full_like(le, 1 << 20))
                    ubin = torch.where(ua < UNIT_AGE_EDGES[0], 0, torch.where(ua < UNIT_AGE_EDGES[1], 1,
                                                                              torch.where(ua < (1 << 20), 2, 3)))
                    agebin = torch.full((n, kk), 3, dtype=torch.long, device=idx.device)
                    agebin = agebin.scatter_reduce(1, (i * g.cells + j).clamp(0, kk - 1),
                                                   torch.where(ok, ubin, 3), reduce="amin")
                    return (cnt > 0).view(n, g.cells, g.cells), vel.view(n, 2, g.cells, g.cells), \
                        agebin.view(n, g.cells, g.cells), off.view(n, 2, g.cells, g.cells)

                if g is FINE:                                                      # units: the fine grid only
                    me = ((e_xy[None] - self_xy[sl][:, None]) ** 2).sum(-1) > 0.05 ** 2   # not the agent itself
                    ok = e_alive[None, :] & me
                    if UNIT_TARGETS == "seen":
                        ok = ok & (self.last_ent[rows].long() > NEVER)
                    foe = e_team[None, :] != side[sl, None].long()
                    mate, mv, _, mo = splat(ok & ~foe)
                    enemy, ev, eage, eo = splat(ok & foe)
                    out["fine_v"][sl] = (torch.cat([mv, ev], 1) / VEL_STEP).round().clamp(-127, 127).to(torch.int8)
                    out["fine_o"][sl] = (torch.cat([mo, eo], 1) * 255).round().clamp(0, 255).to(torch.uint8)
                else:
                    enemy = mate = torch.zeros(n, g.cells, g.cells, dtype=torch.bool, device=idx.device)
                # task: own area (cell centre inside the circle) and the goal-edge marker
                cen = cell_centres(g, pi)                                          # episode frame
                anc = to_frame(fr, anchor_world[sl][:, None])[:, 0]                   # [n, 2]
                r = radius[sl].clamp(min=g.cell_m * 0.5)
                area = ((cen - anc[:, None, None]) ** 2).sum(-1) <= (r ** 2)[:, None, None]
                has_task = torch.isin(verb[sl], torch.tensor([VERBS.index(v) for v in TASK_CHANNELS],
                                                             device=idx.device)) & (g is COARSE)   # coarse grid only
                area = area & has_task[:, None, None]
                hq = (hgt / HEIGHT_STEP).round().clamp(0, 63).long()
                A[sl] = (cls | (abin << 3) | (enemy.long() << 6) | (mate.long() << 7)).to(torch.uint8)
                low = eage if g is FINE else area.long()
                B[sl] = (low | (hq << 2)).to(torch.uint8)
            out[f"{name}_a"], out[f"{name}_b"] = A, B
        return out


def rotate_xy(v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """[n, M, 2] rotated by a [n]."""
    c, s = torch.cos(a)[:, None], torch.sin(a)[:, None]
    return torch.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c], -1)


def unpack(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Packed targets -> fields. "area" is the coarse grid's, "uage" (enemy look-age bin) the fine grid's."""
    a, b = a.long(), b.long()
    return {"cls": a & 7, "age": (a >> 3) & 7, "enemy": (a >> 6) & 1, "mate": (a >> 7) & 1, "area": b & 1,
            "uage": b & 3, "height": ((b >> 2) & 63).float() * HEIGHT_STEP}


# decoder channels per grid: terrain class logits, height, then fine: teammate, enemy occupancy logits, teammate
# velocity x, y + log-variance, enemy velocity x, y + log-variance, teammate offset x, y, enemy offset x, y (share of
# the cell); coarse: task areas
N_OUT = {"fine": N_CLS + 1 + 2 + 6 + 4, "coarse": N_CLS + 1 + len(TASK_CHANNELS)}
OFF0 = N_CLS + 1 + 2 + 6                                 # first offset channel (fine)


def task_channel(verb: torch.Tensor) -> torch.Tensor:
    """[N] verb -> [N] index into TASK_CHANNELS (-1: a verb without a map channel)."""
    lut = torch.full((len(VERBS),), -1, dtype=torch.long, device=verb.device)
    for i, v in enumerate(TASK_CHANNELS):
        lut[VERBS.index(v)] = i
    return lut[verb.clamp(0, len(VERBS) - 1)]


SLOT_WINDOW = 40.0         # m: a unit slot follows units this far from the agent (the fine grid's reach)
SLOT_T = 9                 # slot target fields (MapTargets.slot_targets)
SLOT_GATE = 4.0            # m: a newly labelled unit goes only to a free slot predicted this close to it
SLOT_SIGMA_MIN = 0.25      # m and m/s: floors of a slot's learned position / velocity uncertainty
SIGMA_MIN = 0.25           # m/s: the learned velocity uncertainty's floor (at most 16x weight on an error)
VEL_BETA = 0.5             # beta-NLL (Seitzer et al. 2022): each cell's loss x its own sigma^(2 beta), held fixed


def unit_velocity_nll(vh, s, v, occ):
    """Velocity with a learned uncertainty on the occupied cells: the mean over them (all rows given) of
    sg(sigma^(2 beta)) (|v^ - v|^2 e^-s / 2 + s) (s: log-variance per cell, sigma >= SIGMA_MIN; isotropic 2D Gaussian;
    sg = no gradient). The plain form (beta 0) let the passive dummies' zero velocity drive sigma to its floor and
    its x400 weight's gradient spikes starve every other map loss (px8pre2, 2026-12-01). vh, v [N, 2, k, k], s, occ
    [N, k, k]."""
    s = s.clamp(2.0 * math.log(SIGMA_MIN), 6.0)
    nll = (0.5 * ((vh - v) ** 2).sum(1) * torch.exp(-s) + s) * torch.exp(VEL_BETA * s).detach()
    m = occ.float()
    return (nll * m).sum() / m.sum().clamp(min=1.0)


def balanced_bce(logit: torch.Tensor, tgt: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy with each side weighted by its own frequency in the batch (user decision 2026-12-01):
    1/2 (mean over the positive cells) + 1/2 (mean over the negative cells), over the cells where m is set. A side
    with no cells in the batch is left out. (Unweighted, ~0.4% positives kept the belief at "always empty".)"""
    l = torch.nn.functional.binary_cross_entropy_with_logits(logit, tgt, reduction="none")
    pos, neg = (tgt > 0.5) & m, (tgt <= 0.5) & m
    out = l.sum() * 0.0
    for side in (pos, neg):
        if bool(side.any()):
            out = out + 0.5 * l[side].mean()
    return out


def balanced_ce(logits: torch.Tensor, cls: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Cross-entropy with every class present in the batch weighted equally (the mean of the per-class mean losses),
    over the cells where m is set. logits [N, C, k, k], cls, m [N, k, k]."""
    ce = torch.nn.functional.cross_entropy(logits, cls, reduction="none")[m]
    c = cls[m]
    if c.numel() == 0:
        return logits.sum() * 0.0
    C = logits.shape[1]
    sums = torch.zeros(C, device=ce.device, dtype=ce.dtype).index_add_(0, c, ce)
    cnt = torch.bincount(c, minlength=C).to(ce.dtype)
    present = cnt > 0
    return (sums[present] / cnt[present]).mean()


def map_loss(pred: torch.Tensor, a: torch.Tensor, b: torch.Tensor, verb: torch.Tensor, grid: str,
             vel: torch.Tensor | None = None, rows: torch.Tensor | None = None, off: torch.Tensor | None = None):
    """pred [N, N_OUT[grid], k, k], packed targets a, b [N, k, k], verb [N], vel: the fine grid's velocity targets
    [N, 4, k, k] (int8), rows [N] bool: the rows that count (live agents) -> (loss, parts {name: loss}), batch
    scalars. Every class and binary channel is balanced by its frequency in the batch (user decision 2026-12-01):
    terrain class (balanced_ce over the classes present) and height (L1 on height / 4 m, mean) on cells looked at
    this episode; fine: unit occupancy (balanced_bce per kind) and unit velocity (unit_velocity_nll, mean over
    occupied cells) and sub-cell offset (off [N, 4, k, k] uint8: L1 on the share of the cell, mean over occupied
    cells); coarse: task areas (balanced_bce per verb channel, summed)."""
    u = unpack(a, b)
    rm = (torch.ones(a.shape[0], dtype=torch.bool, device=a.device) if rows is None else rows)[:, None, None]
    seen = (u["age"] > 0) & rm
    hl = (pred[:, N_CLS] - u["height"] / 4.0).abs()
    parts = {"terrain": balanced_ce(pred[:, :N_CLS], u["cls"], seen),
             "height": (hl * seen).sum() / seen.sum().clamp(min=1)}
    c0 = N_CLS + 1
    allc = rm.expand_as(u["mate"])
    if grid == "fine":
        parts["mate"] = balanced_bce(pred[:, c0], u["mate"].float(), allc)
        parts["enemy"] = balanced_bce(pred[:, c0 + 1], u["enemy"].float(), allc)
        v = vel.float() * VEL_STEP
        parts["mate_vel"] = unit_velocity_nll(pred[:, c0 + 2:c0 + 4], pred[:, c0 + 4], v[:, 0:2], (u["mate"] > 0) & rm)
        parts["enemy_vel"] = unit_velocity_nll(pred[:, c0 + 5:c0 + 7], pred[:, c0 + 7], v[:, 2:4],
                                               (u["enemy"] > 0) & rm)
        if off is not None:
            of = off.float() / 255.0
            for k, name in enumerate(("mate", "enemy")):
                m = ((u[name] > 0) & rm).float()
                l1 = (pred[:, OFF0 + 2 * k:OFF0 + 2 * k + 2] - of[:, 2 * k:2 * k + 2]).abs().sum(1)
                parts[f"{name}_off"] = (l1 * m).sum() / m.sum().clamp(min=1.0)
    else:
        ch = task_channel(verb)
        tgt = torch.zeros_like(pred[:, c0:c0 + len(TASK_CHANNELS)])
        has = ch >= 0
        tgt[has, ch[has]] = u["area"][has].float()
        parts["task"] = sum(balanced_bce(pred[:, c0 + i], tgt[:, i], allc) for i in range(len(TASK_CHANNELS)))
    return sum(parts.values()), parts


@torch.no_grad()
def unit_counts(pred: torch.Tensor, a: torch.Tensor, b: torch.Tensor, vel: torch.Tensor,
                off: torch.Tensor | None = None) -> dict:
    """Fine-grid unit readout sums: per kind the predicted probability on occupied and on empty cells (as output,
    i.e. balanced), calibration of the prior-corrected probability (10 bins: sum of p, occupied count, cells),
    velocity error vs standing still and the
    learned uncertainty (sigma = e^(s/2)) on occupied cells; for enemies also per look-age bin (now, <= 5 s, longer,
    never seen)."""
    u = unpack(a, b)
    c0 = N_CLS + 1
    v = vel.float() * VEL_STEP
    out = {}
    for k, name in enumerate(("mate", "enemy")):
        p = torch.sigmoid(pred[:, c0 + k])
        occ = u[name] > 0
        r = occ.float().mean() / (~occ).float().mean().clamp(min=1e-9)   # balanced loss -> true probability:
        pc = p * r / (p * r + 1 - p)                                     # odds x n_pos / n_neg (this batch)
        vh, s = pred[:, c0 + 2 + 3 * k:c0 + 4 + 3 * k], pred[:, c0 + 4 + 3 * k].clamp(2.0 * math.log(SIGMA_MIN), 6)
        vt = v[:, 2 * k:2 * k + 2]
        err = ((vh - vt) ** 2).sum(1).sqrt()
        still = (vt ** 2).sum(1).sqrt()
        sig = torch.exp(s / 2)
        out[f"{name}_occ_n"], out[f"{name}_occ_p"] = float(occ.sum()), float(p[occ].sum())
        out[f"{name}_empty_n"], out[f"{name}_empty_p"] = float((~occ).sum()), float(p[~occ].sum())
        out[f"{name}_verr"], out[f"{name}_still"], out[f"{name}_sig"] = (float(err[occ].sum()), float(still[occ].sum()),
                                                                         float(sig[occ].sum()))
        if off is not None:                              # position error in the cell (m) vs "at the cell centre"
            of = off.float()[:, 2 * k:2 * k + 2] / 255.0
            po = pred[:, OFF0 + 2 * k:OFF0 + 2 * k + 2]
            out[f"{name}_oerr"] = float((((po - of) ** 2).sum(1).sqrt() * FINE.cell_m)[occ].sum())
            out[f"{name}_ocen"] = float((((of - 0.5) ** 2).sum(1).sqrt() * FINE.cell_m)[occ].sum())
        bins = (pc * 10).long().clamp(max=9)
        for bi in range(10):
            m = bins == bi
            out[f"{name}_cal_n_{bi}"] = float(m.sum())
            out[f"{name}_cal_p_{bi}"] = float(pc[m].sum())
            out[f"{name}_cal_o_{bi}"] = float(occ[m].sum())
        if name == "enemy":
            for ab in range(4):
                m = occ & (u["uage"] == ab)
                out[f"enemy_age{ab}_n"], out[f"enemy_age{ab}_p"] = float(m.sum()), float(p[m].sum())
                out[f"enemy_age{ab}_sig"], out[f"enemy_age{ab}_verr"] = float(sig[m].sum()), float(err[m].sum())
    return out


def unit_readout(c: dict) -> dict:
    """unit_counts sums -> mean probabilities, expected calibration error, velocity error / standing-still baseline,
    mean sigma; enemies per look-age bin (age0 now, age1 <= 5 s, age2 longer, age3 never)."""
    r = {}
    for name in ("mate", "enemy"):
        if f"{name}_occ_n" not in c:
            continue
        no = max(c[f"{name}_occ_n"], 1.0)
        r[f"{name}_p_occ"] = c[f"{name}_occ_p"] / no
        r[f"{name}_p_empty"] = c[f"{name}_empty_p"] / max(c[f"{name}_empty_n"], 1.0)
        r[f"{name}_verr"], r[f"{name}_still"], r[f"{name}_sig"] = (c[f"{name}_verr"] / no, c[f"{name}_still"] / no,
                                                                   c[f"{name}_sig"] / no)
        if f"{name}_oerr" in c:
            r[f"{name}_oerr"], r[f"{name}_ocen"] = c[f"{name}_oerr"] / no, c[f"{name}_ocen"] / no
        tot = sum(c[f"{name}_cal_n_{bi}"] for bi in range(10))
        r[f"{name}_ece"] = sum(abs(c[f"{name}_cal_p_{bi}"] - c[f"{name}_cal_o_{bi}"]) for bi in range(10)) / max(tot, 1.0)
    for ab in range(4):
        if f"enemy_age{ab}_n" in c:
            n = max(c[f"enemy_age{ab}_n"], 1.0)
            r[f"enemy_age{ab}_p"], r[f"enemy_age{ab}_sig"] = c[f"enemy_age{ab}_p"] / n, c[f"enemy_age{ab}_sig"] / n
            r[f"enemy_age{ab}_verr"] = c[f"enemy_age{ab}_verr"] / n
    return r


@torch.no_grad()
def map_counts(pred: torch.Tensor, a: torch.Tensor, b: torch.Tensor, verb: torch.Tensor, grid: str) -> dict:
    """Sums for readouts of one grid: terrain correct / cells and majority-class (open) cells per look-age bin, found
    cells of each obstacle class (building, wall, hedge) per bin; fine: teammate / enemy, coarse: own task area true
    positives, false positives and misses."""
    u = unpack(a, b)
    cls = pred[:, :N_CLS].argmax(1)
    out = {}
    for k in range(1, 5):
        m = u["age"] == k
        out[f"{grid}_cells_{k}"] = float(m.sum())
        out[f"{grid}_ok_{k}"] = float(((cls == u["cls"]) & m).sum())
        out[f"{grid}_open_{k}"] = float(((u["cls"] == 0) & m).sum())
        for c in CLASSES:
            ob = m & (u["cls"] == CLASSES.index(c))
            out[f"{grid}_{c}_{k}"] = float(ob.sum())
            out[f"{grid}_{c}_ok_{k}"] = float(((cls == u["cls"]) & ob).sum())
    c0 = N_CLS + 1
    if grid == "fine":
        heads = ()                                       # units: unit_counts (probabilities, not thresholds)
    else:
        ch = task_channel(verb)
        area_logit = torch.where((ch >= 0)[:, None, None],
                                 pred[:, c0:c0 + len(TASK_CHANNELS)].gather(
                                     1, ch.clamp(min=0)[:, None, None, None].expand(-1, 1, *pred.shape[2:]))[:, 0],
                                 torch.full_like(pred[:, 0], -1e4))
        heads = (("area", area_logit, u["area"]),)
    for name, logit, tgt in heads:
        p, t_ = logit > 0, tgt > 0
        out[f"{grid}_{name}_tp"] = float((p & t_).sum())
        out[f"{grid}_{name}_fp"] = float((p & ~t_).sum())
        out[f"{grid}_{name}_fn"] = float((~p & t_).sum())
    return out


def readout(c: dict) -> dict:
    """map_counts sums -> accuracies (with the always-open baseline), obstacle-class recall, recall / precision."""
    r = {}
    for grid, names in (("fine", ()), ("coarse", ("area",))):
        if f"{grid}_cells_1" not in c:
            continue
        for k, tag in zip(range(1, 5), ("now", "lt1s", "1to5s", "gt5s")):
            n = max(c[f"{grid}_cells_{k}"], 1.0)
            r[f"{grid}_acc_{tag}"] = c[f"{grid}_ok_{k}"] / n
            r[f"{grid}_base_{tag}"] = c[f"{grid}_open_{k}"] / n
            rec = []
            for cl in CLASSES:
                r[f"{grid}_{cl}_{tag}"] = c[f"{grid}_{cl}_ok_{k}"] / max(c[f"{grid}_{cl}_{k}"], 1.0)
                if c[f"{grid}_{cl}_{k}"] > 0:
                    rec.append(r[f"{grid}_{cl}_{tag}"])
            r[f"{grid}_balacc_{tag}"] = sum(rec) / max(len(rec), 1)       # mean recall over the classes present
        for name in names:
            tp, fp, fn = (c[f"{grid}_{name}_{x}"] for x in ("tp", "fp", "fn"))
            r[f"{grid}_{name}_recall"] = tp / max(tp + fn, 1.0)
            r[f"{grid}_{name}_precision"] = tp / max(tp + fp, 1.0)
    return r


def gauss_nll(pred, s, tgt, m, s_min: float):
    """beta-NLL of an isotropic 2D Gaussian (s: log sigma), mean over m: sg(sigma^(2 beta)) (|pred - tgt|^2 / (2
    sigma^2) + 2 log sigma) (as unit_velocity_nll)."""
    lv = 2.0 * s.clamp(min=math.log(s_min))
    nll = (0.5 * ((pred - tgt) ** 2).sum(-1) * torch.exp(-lv) + lv) * torch.exp(VEL_BETA * lv).detach()
    m = m.float()
    return (nll * m).sum() / m.sum().clamp(min=1.0)


def slot_loss(pred: torch.Tensor, tgt: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Unit slots (px9): pred [N, K, SLOT_F] (belief_policy.SLOT_F), tgt [N, K, SLOT_T], valid [N] -> loss, parts.
    Existence: balanced BCE over every slot of the valid rows (assigned vs free); on the assigned slots: enemy BCE,
    position and velocity beta-NLL with their learned sigma. Each part weight 1."""
    v = valid[:, None].expand(-1, pred.shape[1])
    has = (tgt[..., 0] > 0.5) & v
    ex = balanced_bce(pred[..., 6], tgt[..., 0], v)
    hf = has.float()
    side = (torch.nn.functional.binary_cross_entropy_with_logits(pred[..., 7], tgt[..., 1], reduction="none")
            * hf).sum() / hf.sum().clamp(min=1.0)
    pos = gauss_nll(pred[..., 0:2], pred[..., 4], tgt[..., 2:4], has, SLOT_SIGMA_MIN)
    vel = gauss_nll(pred[..., 2:4], pred[..., 5], tgt[..., 4:6], has, SLOT_SIGMA_MIN)
    return ex + side + pos + vel, {"exist": ex, "side": side, "pos": pos, "vel": vel}


SLOT_AGE = ((0, 1, "now"), (1, 51, "lt5s"), (51, 1 << 30, "older"))


@torch.no_grad()
def slot_counts(pred: torch.Tensor, tgt: torch.Tensor, valid: torch.Tensor) -> dict:
    """Readout sums: existence probability on assigned / free slots; side accuracy; per look age (now, <= 5 s, longer)
    the position error against the last-seen place (the "stood still where last seen" baseline) and the mean sigma;
    teammates' velocity error against standing still; assigned slots per row."""
    v = valid[:, None].expand(-1, pred.shape[1])
    has = (tgt[..., 0] > 0.5) & v
    free = v & ~has
    p = torch.sigmoid(pred[..., 6].float())
    out = {"slot_has_n": float(has.sum()), "slot_free_n": float(free.sum()), "slot_rows": float(valid.sum()),
           "slot_has_p": float(p[has].sum()), "slot_free_p": float(p[free].sum()),
           "slot_side_ok": float((((pred[..., 7] > 0).float() == tgt[..., 1]) & has).sum())}
    err = ((pred[..., 0:2] - tgt[..., 2:4]) ** 2).sum(-1).sqrt()
    base = ((tgt[..., 7:9] - tgt[..., 2:4]) ** 2).sum(-1).sqrt()
    age = tgt[..., 6]
    for lo, hi, tag in SLOT_AGE:
        m = has & (age >= lo) & (age < hi)
        out[f"slot_{tag}_n"] = float(m.sum())
        out[f"slot_{tag}_err"] = float(err[m].sum())
        out[f"slot_{tag}_last"] = float(base[m].sum())
        out[f"slot_{tag}_sig"] = float(torch.exp(pred[..., 4])[m].sum())
        out[f"slot_{tag}_in2"] = float((err[m] < 2.0).sum())
    mate = has & (tgt[..., 1] < 0.5)
    out["slot_mate_n"] = float(mate.sum())
    out["slot_mate_verr"] = float(((pred[..., 2:4] - tgt[..., 4:6]) ** 2).sum(-1).sqrt()[mate].sum())
    out["slot_mate_still"] = float((tgt[..., 4:6] ** 2).sum(-1).sqrt()[mate].sum())
    return out


def slot_readout(c: dict) -> dict:
    """slot_counts sums -> means."""
    if "slot_has_n" not in c:
        return {}
    nh = max(c["slot_has_n"], 1.0)
    r = {"per_row": c["slot_has_n"] / max(c["slot_rows"], 1.0), "has_p": c["slot_has_p"] / nh,
         "free_p": c["slot_free_p"] / max(c["slot_free_n"], 1.0), "side_acc": c["slot_side_ok"] / nh}
    for _, _, tag in SLOT_AGE:
        n = max(c[f"slot_{tag}_n"], 1.0)
        r[f"{tag}_err"], r[f"{tag}_last"], r[f"{tag}_sig"] = (c[f"slot_{tag}_err"] / n, c[f"slot_{tag}_last"] / n,
                                                              c[f"slot_{tag}_sig"] / n)
        r[f"{tag}_in2"] = c[f"slot_{tag}_in2"] / n
    nm = max(c["slot_mate_n"], 1.0)
    r["mate_verr"], r["mate_still"] = c["slot_mate_verr"] / nm, c["slot_mate_still"] / nm
    return r
