"""Per-unit observation encoder (hand-coded perception "P1", docs/04_adr/0009_P1_PERCEPTION_FOR_VERTICAL_DEMO.md).

One forward pass encodes every agent of every batch item (a batch item = one side of one env):

    pack agents       [B, S] slots      -> [B, A] live agents (A = most agents in any batch item; padded)
    map CNN           static + dynamic  -> [B, Cm, H/2, W/2] feature map              once per batch item
    crops             grid_sample of the feature map in each agent's frame:
                        local   crop x crop points over 64 m, centred 16 m ahead  -> conv -> [B, A, D]
                        context crop x crop points over 256 m, centred on agent   -> conv -> [B, A, D]
    entities          per-row MLP (rows never mix)                              -> [B, S, D]
    neighbours        gather enemy_idx / ally_idx + relative geometry, attention -> [B, A, D] each
    self              self features + unit type embedding                         -> [B, A, D]
    fuse              MLP over the five parts                                     -> [B, A, D]

The crop sample points use the same geometry as the move-action cells (ObservationBuilder::move_cell_to_world):
local sample point (i, j) is the centre of move cells (2i..2i+1, 2j..2j+1).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Feature indices, mirrored from core/include/sf/obs.h (tests check them against the C++ name lists).
EF_POS, EF_HEADING = 6, 8
SF_POS, SF_HEADING = 27, 29


@dataclass
class EncoderConfig:
    d_model: int = 128
    map_channels: int = 32
    crop_points: int = 16    # sample points per crop side (local and context)
    type_dim: int = 16
    heads: int = 4


@dataclass
class Geometry:
    """Crop and map geometry, from the env layout and ObsConfig."""
    world_w: float
    world_h: float
    crop_cells: int = 32
    local_cell_m: float = 2.0
    local_forward_m: float = 16.0
    context_cell_m: float = 8.0

    @staticmethod
    def from_env(layout: dict, obs_config) -> "Geometry":
        return Geometry(layout["world_w"], layout["world_h"], obs_config.crop_cells, obs_config.local_cell_m,
                        obs_config.local_forward_m, obs_config.context_cell_m)


def pack_agents(agent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """agent [B, S] (0/1) -> idx [B, A] slot of each packed agent, valid [B, A]. Agents first, in slot order."""
    a = agent.bool()
    count = int(a.sum(1).max().item()) if a.numel() else 0
    count = max(count, 1)
    order = torch.argsort((~a).to(torch.int32), dim=1, stable=True)[:, :count]
    valid = torch.gather(a, 1, order)
    return order, valid


def gather_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [B, S, ...], idx [B, A] -> [B, A, ...]."""
    shape = idx.shape + x.shape[2:]
    flat = idx.reshape(idx.shape[0], -1)
    view = flat.view(*flat.shape, *([1] * (x.dim() - 2))).expand(*flat.shape, *x.shape[2:])
    return torch.gather(x, 1, view).reshape(shape)


def crop_points_world(pose: torch.Tensor, geo: Geometry, points: int, local: bool) -> torch.Tensor:
    """pose [..., 3] (x, y, heading) -> world xy of the crop sample points [..., points(u), points(v), 2]."""
    cells = geo.crop_cells
    cell_m = geo.local_cell_m if local else geo.context_cell_m
    span = cells * cell_m                       # metres covered along each axis
    step = span / points
    k = (torch.arange(points, device=pose.device, dtype=pose.dtype) + 0.5) * step - 0.5 * span
    u = k + (geo.local_forward_m if local else 0.0)   # forward offsets (rows)
    v = k                                             # left offsets (columns)
    c, s = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    uu, vv = torch.meshgrid(u, v, indexing="ij")      # [P, P]
    shape = pose.shape[:-1] + (1, 1)
    c, s = c.reshape(shape), s.reshape(shape)
    x = pose[..., 0].reshape(shape) + uu * c - vv * s  # forward = (c, s), left = (-s, c)
    y = pose[..., 1].reshape(shape) + uu * s + vv * c
    return torch.stack([x, y], dim=-1)


class NeighbourAttention(nn.Module):
    """Query = the agent; keys = its gathered neighbours (+ a learned null token, so "nobody near" is defined)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.rel = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, q: torch.Tensor, tokens: torch.Tensor, rel: torch.Tensor,
                present: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # q [N, D], tokens [N, K, D], rel [N, K, 5], present [N, K] bool
        # Returns the attended summary [N, D] and the per-neighbour keys [N, K, D] (token + relative geometry),
        # which the policy's target pointer scores.
        keys = tokens + self.rel(rel)
        kv = torch.cat([self.null.expand(keys.shape[0], 1, -1), keys], dim=1)
        pad = torch.cat([torch.zeros_like(present[:, :1]), ~present], dim=1)
        out, _ = self.attn(q.unsqueeze(1), kv, kv, key_padding_mask=pad, need_weights=False)
        return self.norm(out.squeeze(1)), keys


class ObservationEncoder(nn.Module):
    def __init__(self, layout: dict, geo: Geometry, cfg: EncoderConfig = EncoderConfig()):
        super().__init__()
        self.layout, self.geo, self.cfg = layout, geo, cfg
        d, cm = cfg.d_model, cfg.map_channels
        self.ds = layout["static_h"] // layout["dyn_h"]
        in_c = layout["static_c"] + layout["dyn_c"]
        self.map_net = nn.Sequential(
            nn.Conv2d(in_c, cm, 3, padding=1), nn.GELU(),
            nn.Conv2d(cm, cm, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(cm, cm, 3, padding=1), nn.GELU(),
        )

        def crop_net() -> nn.Module:
            p = cfg.crop_points // 4
            return nn.Sequential(
                nn.Conv2d(cm, 64, 3, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(),
                nn.Flatten(), nn.Linear(64 * p * p, d), nn.GELU(),
            )

        self.local_net, self.context_net = crop_net(), crop_net()
        n_types = layout["unit_types"] + 1  # +1: index 0 = none (type id -1)
        self.self_type = nn.Embedding(n_types, cfg.type_dim)
        self.ent_type = nn.Embedding(n_types, cfg.type_dim)
        self.self_net = nn.Sequential(nn.Linear(layout["self_f"] + cfg.type_dim, d), nn.GELU(), nn.Linear(d, d))
        self.ent_net = nn.Sequential(nn.Linear(layout["ent_f"] + cfg.type_dim, d), nn.GELU(), nn.Linear(d, d))
        self.enemy_attn = NeighbourAttention(d, cfg.heads)
        self.ally_attn = NeighbourAttention(d, cfg.heads)
        self.fuse = nn.Sequential(nn.Linear(5 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.LayerNorm(d))

    # ---------------------------------------------------------------- parts

    def map_features(self, static: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        """static [B, Cs, H, W], dynamic [B, Cd, Hd, Wd] -> [B, Cm, H/2, W/2]."""
        dyn = F.interpolate(dynamic, size=static.shape[-2:], mode="nearest")
        return self.map_net(torch.cat([static, dyn], dim=1))

    def crops(self, fmap: torch.Tensor, pose: torch.Tensor, local: bool) -> torch.Tensor:
        """fmap [B, Cm, h, w], pose [B, A, 3] -> sampled features [B * A, Cm, P, P]."""
        B, A = pose.shape[:2]
        P = self.cfg.crop_points
        xy = crop_points_world(pose, self.geo, P, local)                  # [B, A, P, P, 2]
        grid = torch.stack([xy[..., 0] / self.geo.world_w * 2 - 1,        # grid_sample: x = width (columns)
                            xy[..., 1] / self.geo.world_h * 2 - 1], -1)   #              y = height (rows)
        grid = grid.reshape(B, A * P, P, 2)
        out = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="zeros", align_corners=False)  # [B,Cm,A*P,P]
        return out.reshape(B, -1, A, P, P).permute(0, 2, 1, 3, 4).reshape(B * A, -1, P, P)

    def relative(self, ent_rows: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        """ent_rows [N, K, F_ent], pose [N, 3] -> [N, K, 5]: (u, v) / 100 m, distance / 100 m, cos/sin of rel heading."""
        ex = ent_rows[..., EF_POS] * self.geo.world_w
        ey = ent_rows[..., EF_POS + 1] * self.geo.world_h
        dx, dy = ex - pose[:, None, 0], ey - pose[:, None, 1]
        c, s = torch.cos(pose[:, None, 2]), torch.sin(pose[:, None, 2])
        u, v = (dx * c + dy * s) * 0.01, (-dx * s + dy * c) * 0.01
        ec, es = ent_rows[..., EF_HEADING], ent_rows[..., EF_HEADING + 1]
        rc, rs = ec * c + es * s, es * c - ec * s           # cos/sin of (entity heading - agent heading)
        return torch.stack([u, v, torch.sqrt(u * u + v * v), rc, rs], dim=-1)

    # ---------------------------------------------------------------- forward

    def forward(self, obs: dict[str, torch.Tensor], static: torch.Tensor) -> dict[str, torch.Tensor]:
        """obs: tensors shaped like BattleEnv.obs ([B, S, ...]); static [B, Cs, H, W] (or [Cs, H, W]).

        Returns emb [B, A, D], idx [B, A] (slot of each packed agent), valid [B, A], and for the target pointer
        enemy_keys [B, A, K, D] / enemy_present [B, A, K] (row k = the agent's enemy_idx[k]).
        """
        B, S = obs["agent"].shape
        if static.dim() == 3:
            static = static.unsqueeze(0).expand(B, -1, -1, -1)
        idx, valid = pack_agents(obs["agent"])
        A = idx.shape[1]
        pose = gather_rows(obs["pose"], idx)                                # [B, A, 3]

        fmap = self.map_features(static, obs["dynamic"])
        local = self.local_net(self.crops(fmap, pose, local=True)).reshape(B, A, -1)
        context = self.context_net(self.crops(fmap, pose, local=False)).reshape(B, A, -1)

        st = gather_rows(obs["self_type"], idx).long().clamp(min=-1) + 1
        me = self.self_net(torch.cat([gather_rows(obs["self"], idx), self.self_type(st)], -1))   # [B, A, D]

        et = obs["ent_type"].long().clamp(min=-1) + 1
        tokens = self.ent_net(torch.cat([obs["entities"], self.ent_type(et)], -1))           # [B, S, D]

        def neighbours(key: str, attn: NeighbourAttention) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            nidx = gather_rows(obs[key], idx).long()                         # [B, A, K]
            present = nidx >= 0
            safe = nidx.clamp(min=0)
            tok = gather_rows(tokens, safe.reshape(B, -1)).reshape(B, A, -1, tokens.shape[-1])
            rows = gather_rows(obs["entities"], safe.reshape(B, -1)).reshape(B, A, nidx.shape[-1], -1)
            rel = self.relative(rows.reshape(B * A, nidx.shape[-1], -1), pose.reshape(B * A, 3))
            summary, keys = attn(me.reshape(B * A, -1), tok.reshape(B * A, nidx.shape[-1], -1), rel,
                                 present.reshape(B * A, -1))
            return summary.reshape(B, A, -1), keys.reshape(B, A, nidx.shape[-1], -1), present

        enemies, enemy_keys, enemy_present = neighbours("enemy_idx", self.enemy_attn)
        allies, _, _ = neighbours("ally_idx", self.ally_attn)
        emb = self.fuse(torch.cat([me, local, context, enemies, allies], -1))
        emb = emb * valid.unsqueeze(-1)
        return {"emb": emb, "idx": idx, "valid": valid,
                "enemy_keys": enemy_keys, "enemy_present": enemy_present & valid.unsqueeze(-1)}


def obs_to_torch(obs: dict, static, device: str | torch.device = "cpu") -> tuple[dict, torch.Tensor]:
    """BattleEnv.obs (NumPy views) -> torch tensors on `device` (copies, so the env can step on)."""
    out = {k: torch.from_numpy(v.copy()).to(device) for k, v in obs.items()}
    for k in ("agent", "needs_decision", "agent_reset", "action_mask"):
        out[k] = out[k].bool()
    return out, torch.from_numpy(static.copy()).to(device)


def parameter_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

