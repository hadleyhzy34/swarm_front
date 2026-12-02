"""First-person pixel view for every agent at once, on the GPU (M3 §7, E6; user decisions 2026-11-28).

A data picture, not an image: each pixel holds channels (depth, height, surface class, team, unit kind, unit cues,
task area), equal angle per pixel, centred on the crosshair (the camera sits at the muzzle, looking along the view
yaw / pitch). Built from the sim's own geometry on its 2 m grid, so what is seen matches what stops rounds.

Terrain: per agent and image column a ray is marched (0.5 m steps to 10 m, then 1 m) to the sight range. Hard
geometry (ground + the highest of building / wall / hedge) gives each sample's top elevation angle; a running maximum
along the ray gives occlusion, and each pixel takes the first sample whose top reaches its elevation (searchsorted on
the running maximum). Forest follows the sim's sight rule (rays see two forest cells in, not through the wood): after
4 m of forest along a ray the wood is opaque from the ground to the canopy top; nearer trees are crowns from 2.5 m to
the canopy top (you see under them), found per pixel as the first sample whose crown spans its elevation.
Units: only those in the agent's sight list (the sim's line of sight against the real props: trees as trunk + crown,
walls and buildings as boxes), as boxes of their real width and posture height with fractional pixel coverage
(sub-pixel position); per pixel the nearest one in front of the hard geometry (ground, buildings, walls, hedges on the
2 m grid; not forest) wins, blended by its coverage. A seen unit this coarser geometry would hide entirely is drawn
without the depth test, so the view never drops a unit the sim says is visible. Rendering the props themselves (as
the sim's sight and ballistics do) is a later refinement.

    pics = render(geo, cam, units, task)    # [N, C, H, W]
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

SURFACES = ("sky", "grass", "field", "road", "water", "bridge", "building", "tree", "wall", "hedge")
KINDS = ("infantry", "vehicle", "gun", "structure")
CHANNELS = (("depth", "height") + tuple(f"surf_{s}" for s in SURFACES) + ("friend", "enemy")
            + tuple(f"kind_{k}" for k in KINDS) + ("facing_me", "aim_at_me", "motion_across", "motion_closing")
            + ("task_area",))
CH = {n: i for i, n in enumerate(CHANNELS)}
N_CH = len(CHANNELS)

# sim static layers (sf.body_static_layer_names()): ground_height, 7 terrain one-hots, building / canopy / wall / hedge
# heights. Terrain kinds in that order: grass, field, road, forest, water, building, bridge -> surface class
TERRAIN_TO_SURF = (SURFACES.index("grass"), SURFACES.index("field"), SURFACES.index("road"), SURFACES.index("grass"),
                   SURFACES.index("water"), SURFACES.index("building"), SURFACES.index("bridge"))
MUZZLE_BELOW_EYE = 0.1
STRUCTURE_SIZE = (4.0, 3.0)      # m: height, radius of a structure (HQ), approximate
STANCE_HEIGHT = (1.0, 0.62, 0.3)   # x unit height (rifleman 1.7 m): stand, crouch, prone (unit data, stance "height")


@dataclass(frozen=True)
class ViewConfig:
    width: int = 96
    height: int = 48
    hip_half_h: float = math.radians(60)    # 120 x 60 deg at the hip (= the sight cone)
    hip_half_v: float = math.radians(30)
    ads_half_h: float = math.radians(20)    # 40 x 20 deg aiming down sights (3x finer)
    ads_half_v: float = math.radians(10)
    step: float = 0.5                       # m between ray samples up to near_m, then far_step
    near_m: float = 10.0
    far_step: float = 1.0
    range_m: float = 45.0                   # sight range of the rifleman (42 m) + margin
    forest_see_m: float = 4.0               # rays see two forest cells (2 m) in, then the wood is opaque (sim rule)
    crown_base: float = 2.5                 # m above ground where tree crowns start
    depth_scale: float = 45.0               # depth channel: log1p(d) / log1p(depth_scale)


class Geometry:
    """The map for the renderer, from BodyEnv.static_layers (metres), on the GPU."""

    def __init__(self, layers: torch.Tensor, world_wh: tuple[float, float]):
        L = layers.float()
        self.ground = L[0]                                              # [Hc, Wc] m (absolute)
        kind = L[1:8].argmax(0)
        ground_surf = torch.tensor(TERRAIN_TO_SURF, device=L.device)[kind]
        b, c, w, h = L[8], L[9], L[10], L[11]
        hard_top, hard_i = torch.stack([b, w, h], 0).max(0)
        self.hard_h = hard_top                                          # m above ground: building / wall / hedge
        self.canopy = c                                                 # m above ground: tree top (0 = no tree)
        obst_surf = torch.tensor([SURFACES.index("building"), SURFACES.index("wall"), SURFACES.index("hedge")],
                                 device=L.device)[hard_i]
        self.hard_surf = torch.where(hard_top > 0.05, obst_surf, ground_surf)
        self.world_w, self.world_h = world_wh
        self.rows, self.cols = self.ground.shape
        self.cell = self.world_w / self.cols

    def sample(self, x: torch.Tensor, y: torch.Tensor):
        """World points -> (ground z bilinear, hard top above ground, canopy top above ground, hard surface class)."""
        gx, gy = x / self.world_w * 2 - 1, y / self.world_h * 2 - 1
        grid = torch.stack([gx, gy], -1).reshape(1, -1, 1, 2)
        z = F.grid_sample(self.ground[None, None], grid, mode="bilinear", padding_mode="border",
                          align_corners=False).reshape(x.shape)
        ix = (x / self.cell).floor().long().clamp(0, self.cols - 1)
        iy = (y / self.cell).floor().long().clamp(0, self.rows - 1)
        inside = (x >= 0) & (x < self.world_w) & (y >= 0) & (y < self.world_h)
        return z, self.hard_h[iy, ix] * inside, self.canopy[iy, ix] * inside, self.hard_surf[iy, ix]


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def _cover(lo: torch.Tensor, hi: torch.Tensor, n: int) -> torch.Tensor:
    """Coverage of pixel cells [0, n) by the interval [lo, hi] (pixel units), per row: [..., n]."""
    c = torch.arange(n, device=lo.device, dtype=lo.dtype)
    return (torch.minimum(c + 1, hi[..., None]) - torch.maximum(c, lo[..., None])).clamp(0, 1)


@torch.no_grad()
def render(geo: Geometry, cam: dict, units: dict, task: dict | None = None, cfg: ViewConfig = ViewConfig()):
    """cam: x, y, z (camera height, absolute), yaw, pitch (world, rad), ads (bool) [N].
    units: x, y, z (ground), height (m), radius (m), heading, aim (world weapon yaw), vx, vy [N, K];
           mask [N, K] bool, enemy [N, K] bool, kind [N, K] long (index into KINDS). Order: nearest first.
    task: x, y, radius [N] (radius 0 = no area) or None.  ->  [N, N_CH, H, W] float."""
    N, dev = cam["x"].shape[0], cam["x"].device
    W, H = cfg.width, cfg.height
    hh = torch.where(cam["ads"], cfg.ads_half_h, cfg.hip_half_h)                      # [N]
    hv = torch.where(cam["ads"], cfg.ads_half_v, cfg.hip_half_v)
    colc = (torch.arange(W, device=dev) + 0.5) / W
    rowc = (torch.arange(H, device=dev) + 0.5) / H
    az = cam["yaw"][:, None] + hh[:, None] * (1 - 2 * colc)                           # [N, W] column 0 = left
    el = cam["pitch"][:, None] + hv[:, None] * (1 - 2 * rowc)                         # [N, H] row 0 = top

    # 1. terrain: march every column's ray
    t = torch.cat([torch.arange(cfg.step, cfg.near_m + 1e-6, cfg.step, device=dev),
                   torch.arange(cfg.near_m + cfg.far_step, cfg.range_m + 1e-6, cfg.far_step, device=dev)])  # [K]
    K = t.numel()
    dx, dy = torch.cos(az), torch.sin(az)
    px = cam["x"][:, None, None] + dx[..., None] * t                                   # [N, W, K]
    py = cam["y"][:, None, None] + dy[..., None] * t
    gz, hard, canopy, surf = geo.sample(px, py)
    cz = cam["z"][:, None, None]
    q = el[:, None, :].expand(N, W, H).contiguous()
    # depth of hard geometry without forest, for the units' depth test (the sim's sight list already decided whether
    # a unit is seen through trees; forest here is visual context only)
    m_u = torch.cummax(torch.atan2(gz + hard - cz, t), -1).values.contiguous()
    k_u = torch.searchsorted(m_u, q)
    d_units = torch.where(k_u < K, t[k_u.clamp(max=K - 1)], torch.full_like(q, float("inf")))
    tree = SURFACES.index("tree")
    forest = canopy > 0.5
    dt = torch.diff(t, prepend=t.new_zeros(1))
    deep = forest & (torch.cumsum(forest * dt, -1) > cfg.forest_see_m)                 # past the treeline: opaque
    hard = torch.where(deep, torch.maximum(hard, canopy), hard)
    surf = torch.where(deep & (canopy > hard - 1e-3), torch.full_like(surf, tree), surf)
    e_hard = torch.atan2(gz + hard - cz, t)                                            # elevation of each sample's top
    m_hard = torch.cummax(e_hard, -1).values.contiguous()
    k_hard = torch.searchsorted(m_hard, q)                                              # [N, W, H] first sample >= el
    hit_h = k_hard < K
    kc = k_hard.clamp(max=K - 1)
    inf = torch.full_like(q, float("inf"))
    d_hard = torch.where(hit_h, t[kc], inf)
    s_hard = surf.gather(-1, kc)
    # near tree crowns (2.5 m .. canopy top), see-through below: first sample whose crown spans the pixel's elevation
    crown = forest & ~deep & (canopy > cfg.crown_base + 0.2)
    d_crown = inf.clone()
    if bool(crown.any()):
        big = torch.tensor(float("inf"), device=dev)
        e_b = torch.where(crown, torch.atan2(gz + cfg.crown_base - cz, t), big)
        e_t = torch.atan2(gz + canopy - cz, t)
        for s0 in range(0, N, 256):
            e = slice(s0, s0 + 256)
            qq = el[e][:, None, None, :]                                                # [n, 1, 1, H]
            inside_c = (e_b[e][..., None] <= qq) & (qq <= e_t[e][..., None])            # [n, W, K, H]
            first = inside_c.int().argmax(2)                                            # first sample along the ray
            d_crown[e] = torch.where(inside_c.any(2), t[first], inf[e])
    crown_win = d_crown < d_hard
    hit = hit_h | crown_win
    d_terr = torch.where(crown_win, d_crown, d_hard)
    s_hit = torch.where(crown_win, torch.full_like(s_hard, tree), s_hard)
    # below the horizon with no hit within range: far ground (kind of the last sample), at the range
    far = ~hit & (q < 0)
    s_far = surf[..., -1:].expand(N, W, H)
    s_pix = torch.where(hit, s_hit, torch.where(far, s_far, torch.zeros_like(s_hit)))
    d_pix = torch.where(hit, d_terr, torch.where(far, torch.full_like(q, cfg.range_m), torch.zeros_like(q)))
    zh_pix = torch.where(hit | far, d_pix * torch.tan(q), torch.zeros_like(q))          # height of the point vs camera

    out = torch.zeros(N, N_CH, W, H, device=dev)                                        # built as [.., W, H], then .T
    lg = math.log1p(cfg.depth_scale)
    out[:, CH["depth"]] = torch.where(d_pix > 0, torch.log1p(d_pix) / lg, torch.zeros_like(d_pix))
    out[:, CH["height"]] = zh_pix / 5.0
    out[:, CH["surf_sky"]:CH["surf_sky"] + len(SURFACES)] = F.one_hot(s_pix, len(SURFACES)).permute(0, 3, 1, 2).float()
    if task is not None:
        hx = cam["x"][:, None, None] + dx[..., None] * d_pix
        hy = cam["y"][:, None, None] + dy[..., None] * d_pix
        r = task["radius"][:, None, None]
        inside = ((hx - task["x"][:, None, None]) ** 2 + (hy - task["y"][:, None, None]) ** 2 <= r * r) & (r > 0)
        out[:, CH["task_area"]] = (inside & (d_pix > 0)).float()

    # 2. units: per pixel the nearest unit in front of hard geometry (a z-buffer), blended by its pixel coverage
    _draw_units(out, d_units, cam, units, task, hh, hv, el, cfg, lg)
    return out.transpose(2, 3).contiguous()                                              # [N, C, H, W]


UNIT_CH = [CH["friend"], CH["enemy"]] + [CH[f"kind_{k}"] for k in KINDS] + [
    CH["facing_me"], CH["aim_at_me"], CH["motion_across"], CH["motion_closing"], CH["task_area"]]


def _draw_units(out, d_hard, cam, units, task, hh, hv, el, cfg: ViewConfig, lg: float, chunk: int = 256):
    """Units into out [N, C, W, H] (in place). Each pixel takes the nearest unit covering it that is nearer than the
    hard geometry there; its fraction of the pixel (coverage) goes into the team / kind / cue / task channels and takes
    that share from the surfaces (two units sharing a pixel: the nearer wins, a sub-pixel simplification). Depth and
    height are the hitscan values: the nearest unit whose box contains the pixel centre, else the terrain."""
    W, H = cfg.width, cfg.height
    c = {k: v[:, None] for k, v in cam.items()}
    ux, uy = units["x"] - c["x"], units["y"] - c["y"]                                   # [N, K]
    d = torch.sqrt(ux * ux + uy * uy).clamp(min=0.3)
    b = _wrap(torch.atan2(uy, ux) - c["yaw"])                                            # bearing vs the view centre
    half = torch.asin((units["radius"] / d).clamp(max=1.0))
    h_, v_ = hh[:, None], hv[:, None]
    c0, c1 = (h_ - (b + half)) / (2 * h_) * W, (h_ - (b - half)) / (2 * h_) * W
    top_e = torch.atan2(units["z"] + units["height"] - c["z"], d) - c["pitch"]
    bot_e = torch.atan2(units["z"] - c["z"], d) - c["pitch"]
    r0, r1 = (v_ - top_e) / (2 * v_) * H, (v_ - bot_e) / (2 * v_) * H
    vis = units["mask"] & (b.abs() < h_ + half) & (r1 > 0) & (r0 < H)
    k_eff = int(vis.sum(1).max()) if vis.numel() else 0
    if k_eff == 0:
        return
    order = torch.argsort((~vis).float(), dim=1, stable=True)[:, :k_eff]               # visible units first
    pick = lambda t: t.gather(1, order)                                                   # noqa: E731
    d, c0, c1, r0, r1, vis = pick(d), pick(c0), pick(c1), pick(r0), pick(r1), pick(vis)
    to_me = torch.atan2(-uy, -ux)
    los = torch.atan2(uy, ux)
    attr = [pick((~units["enemy"]).float()), pick(units["enemy"].float())]
    kind = F.one_hot(units["kind"].clamp(0, len(KINDS) - 1), len(KINDS)).float()        # [N, K, 4]
    attr += [pick(kind[..., i]) for i in range(len(KINDS))]
    attr += [pick(torch.cos(units["heading"] - to_me)), pick(torch.cos(units["aim"] - to_me).clamp(min=0) ** 16),
             pick((-units["vx"] * torch.sin(los) + units["vy"] * torch.cos(los)) / 5.0),   # + = to the agent's left
             pick(-(units["vx"] * torch.cos(los) + units["vy"] * torch.sin(los)) / 5.0)]   # + = coming closer
    if task is not None:
        r = task["radius"][:, None]
        ins = ((units["x"] - task["x"][:, None]) ** 2 + (units["y"] - task["y"][:, None]) ** 2 <= r * r) & (r > 0)
        attr.append(pick(ins.float()))
    else:
        attr.append(torch.zeros_like(d))
    attr = torch.stack(attr, -1)                                                         # [N, k, F]
    surf = slice(CH["surf_sky"], CH["surf_sky"] + len(SURFACES))
    for s in range(0, d.shape[0], chunk):
        e = slice(s, s + chunk)
        a = _cover(c0[e], c1[e], W)[..., :, None] * _cover(r0[e], r1[e], H)[..., None, :]  # [n, k, W, H]
        cov = (a > 0) & vis[e][..., None, None]
        front = cov & (d[e][..., None, None] < d_hard[e][:, None])
        # a unit in the sight list is seen (the sim's line of sight to its head or torso, against the real props);
        # if this coarser 2 m geometry would hide all of it, draw it without the depth test
        hidden = ~front.flatten(2).any(-1)                                                # [n, k]
        front = front | (cov & hidden[..., None, None])
        dmin, win = torch.where(front, d[e][..., None, None], torch.full_like(a, float("inf"))).min(1)
        cc = torch.arange(W, device=a.device) + 0.5
        rc = torch.arange(H, device=a.device) + 0.5
        centre = (((cc >= c0[e][..., None]) & (cc <= c1[e][..., None]))[..., :, None]
                  & ((rc >= r0[e][..., None]) & (rc <= r1[e][..., None]))[..., None, :])           # [n, k, W, H]
        dcen = torch.where(front & centre, d[e][..., None, None], torch.full_like(a, float("inf"))).min(1).values
        alpha = a.gather(1, win[:, None]).squeeze(1) * torch.isfinite(dmin)               # [n, W, H]
        n = alpha.shape[0]
        val = attr[e].gather(1, win.reshape(n, -1, 1).expand(-1, -1, attr.shape[-1])).reshape(n, W, H, -1)
        val = val.permute(0, 3, 1, 2)                                                     # [n, F, W, H]
        A = alpha[:, None]
        out[e, UNIT_CH] = out[e, UNIT_CH] * (1 - A) + val * A
        hitu = torch.isfinite(dcen)                                                       # the centre ray hits a unit
        out[e, CH["depth"]] = torch.where(hitu, torch.log1p(dcen.clamp(max=1e4)) / lg, out[e, CH["depth"]])
        zc = torch.tan(el[e])[:, None, :] * dcen.clamp(max=1e4)
        out[e, CH["height"]] = torch.where(hitu, zc / 5.0, out[e, CH["height"]])
        out[e, surf] = out[e, surf] * (1 - A)


# ---- from the body env ------------------------------------------------------------------------------------------

def geometry_from_env(env, device) -> Geometry:
    import numpy as np
    L = env.layout
    return Geometry(torch.from_numpy(np.array(env.static_layers)).to(device), (L["world_w"], L["world_h"]))


def inputs_from_obs(obs: dict, rows: torch.Tensor | None = None, aim_offset: bool = True, unit_height: float = 1.7,
                    unit_radius: float = 0.5):
    """Torch BodyEnv obs (obs.to_torch) -> (cam, units, task) for the given rows (default: every row).

    aim_offset: the current env's weapon yaw offset (aim_yaw) turns the view; the planned pixel design has none
    (view = body heading + look pitch). Unit size: one infantry type for now (rifleman 1.7 m x stance, r 0.5 m)."""
    from .obs import EN, PR, TK
    T, S, _ = obs["proprio"].shape
    prop = obs["proprio"].reshape(T * S, -1)
    sight = obs["sight"].reshape(T * S, -1)
    if rows is None:
        rows = torch.arange(T * S, device=prop.device)
    prop, sight = prop[rows], sight[rows]
    side = (rows >= S).long()
    yaw = torch.atan2(prop[:, PR["heading_sin"]], prop[:, PR["heading_cos"]])
    if aim_offset:
        yaw = yaw + prop[:, PR["aim_yaw"]]
    cam = {"x": prop[:, PR["pos_x"]], "y": prop[:, PR["pos_y"]],
           "z": prop[:, PR["ground_z"]] + prop[:, PR["eye_height"]] - MUZZLE_BELOW_EYE,
           "yaw": yaw, "pitch": prop[:, PR["aim_pitch"]], "ads": prop[:, PR["aimed"]] > 0.5}
    mask = sight >= 0
    e = obs["entities"][sight.clamp(min=0).long()]                                       # [n, K, 13]
    st = e[..., EN["stance"]].round().long().clamp(0, 2)
    eh = torch.atan2(e[..., EN["heading_sin"]], e[..., EN["heading_cos"]])
    structure = e[..., EN["structure"]] > 0.5
    units = {"x": e[..., EN["x"]], "y": e[..., EN["y"]], "z": e[..., EN["z"]],
             "height": torch.where(structure, STRUCTURE_SIZE[0],
                                   unit_height * torch.tensor(STANCE_HEIGHT, device=e.device)[st]),
             "radius": torch.where(structure, STRUCTURE_SIZE[1], torch.full_like(e[..., EN["x"]], unit_radius)),
             "heading": eh, "aim": eh + e[..., EN["aim_yaw"]], "vx": e[..., EN["vel_x"]], "vy": e[..., EN["vel_y"]],
             "mask": mask & (e[..., EN["alive"]] > 0.5),
             "enemy": e[..., EN["team"]].round().long() != side[:, None],
             "kind": torch.where(structure, KINDS.index("structure"), KINDS.index("infantry"))}
    task = None
    if "task" in obs:
        tk = obs["task"].reshape(T * S, -1)[rows]
        task = {"x": tk[:, TK["anchor_x"]], "y": tk[:, TK["anchor_y"]], "radius": tk[:, TK["radius"]]}
    return cam, units, task


PREVIEW = {"surf_sky": (0.62, 0.75, 0.90), "surf_grass": (0.45, 0.55, 0.30), "surf_field": (0.70, 0.65, 0.40),
           "surf_road": (0.55, 0.52, 0.48), "surf_water": (0.30, 0.40, 0.65), "surf_bridge": (0.50, 0.40, 0.30),
           "surf_building": (0.45, 0.42, 0.40), "surf_tree": (0.15, 0.35, 0.15), "surf_wall": (0.60, 0.55, 0.50),
           "surf_hedge": (0.25, 0.45, 0.20), "friend": (0.10, 0.30, 0.95), "enemy": (0.90, 0.10, 0.10)}


def preview(pic: torch.Tensor) -> torch.Tensor:
    """[C, H, W] -> [3, H, W] RGB for looking at (surfaces shaded by depth, units in team colours, task area tinted)."""
    rgb = torch.zeros(3, pic.shape[1], pic.shape[2], device=pic.device)
    for name, c in PREVIEW.items():
        rgb += pic[CH[name]][None] * torch.tensor(c, device=pic.device)[:, None, None]
    shade = 1.0 - 0.45 * pic[CH["depth"]]
    rgb = rgb * torch.where(pic[CH["surf_sky"]] > 0.5, torch.ones_like(shade), shade)[None]
    rgb[1] += 0.25 * pic[CH["task_area"]]
    return rgb.clamp(0, 1)
