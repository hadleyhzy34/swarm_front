"""Belief-token policy (M3 §7, E6, run px8; user decisions 2026-12-01).

    belief (recurrent state, per agent): 168 tokens of d   100 fine (10 x 10 patches of 8 m), 64 coarse (8 x 8 of 32 m),
                                                           4 global; grids north-up in the episode frame (belief_map)
    step:   tokens shift with the agent's patch (odometry) ─► evidence c = cross-attention (tokens -> this step's
            inputs: its own view encoder's tokens placed on the ground by depth, instruction, body + odometry, unit
            type; teammates: none shared for now; biased to inputs on the token's patch; plus, per head, the offset of the
            attention-weighted ground point of what it attended to from the token's centre) + self-attention + FF
            ─► per token z, r = σ(W[h, c]); ĥ = tanh(W[r ⊙ h, c]); h = (1 - z) h + z ĥ   (z: the Kalman-style gain)
    decode (training only): per token, 4 x 4 cells x belief_map.N_OUT (terrain, height, teammates, enemies, task)
    policy: 3 learned action queries cross-attend to [belief tokens (agent-frame positions; no gradient into the
            belief), its own view tokens (px6's view CNN), instruction, unit type, body + odometry] (2 layers) ─► MLP
            ─► ActorCritic heads; no memory of its own. Critic: privileged map + the policy's features.

Unit slots (px9, user decision 2026-12-02; M3 §7.1 #12; `slots` > 0): K extra belief tokens, each one hypothesised
unit with an explicit position, velocity, uncertainties, existence and side. Each step: a held slot (existence > 0.5)
predicts p + v DT; unit points of this step's view tokens that no held slot explains start new slots (at most BIRTHS
per step, nearest first: tracking by detection); each slot associates with the unit points near its prediction (one
softmax over them + a learned "none" option, width its sigma) and moves toward them by a learned gain (the
Kalman-style correction) plus a learned residual; its content attends to this step's inputs around its place.
(First version, 2026-12-02: free slots looked 32 m wide and moved toward the per-head mean of the attended unit
points; they landed on group centroids, sigma grew to ~20 m and nothing was learned in 30 iterations.) Training keeps a slot
on the same unit (sim unit index as a label only) for as long as the unit is seen-this-episode and in the window, so
the loss on its position while the unit is out of view teaches the motion (belief_map.MapTargets.slot_targets,
slot_loss).

The belief is trained by its map loss only (belief_map.map_loss; ppo.belief_update), the policy by PPO (+ a KL to a
teacher's actions early on). The state carried between steps is flat [R, N_TOK * d + TAIL]: tokens, then the episode
frame (spawn x, y, heading), the previous pose (for odometry), the grids' patches and a valid flag (0 after a reset:
h * keep zeroes it, as for a GRU state).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .belief_map import COARSE, FINE, N_OUT, SLOT_WINDOW, patch_index, to_frame, token_centres, wrap
from .fusion import N_FREQ, N_VERBS, FusionPolicy, ViewTokens, fourier
from .obs import EMB_F, SELF_F
from .policy import mlp
from .render import CH, N_CH, ViewConfig

N_FINE, N_COARSE, N_GLOBAL = FINE.patches ** 2, COARSE.patches ** 2, 4
N_TOK = N_FINE + N_COARSE + N_GLOBAL
TAIL = 11                    # spawn x, y, heading | previous x, y, heading | fine patch x, y | coarse patch x, y | valid
SLOT_F = 9                   # per unit slot: x, y (episode frame, m), vx, vy (m/s), log sigma pos, log sigma vel,
                             # existence logit, enemy logit, started this step (a birth; the labels follow it)
DT = 0.1                     # s per control step (a slot's predicted move: p + v DT)
S_HELD_MAX = 8.0             # m: a slot's association / attention width is its sigma, within [0.5, 8]
BIRTHS = 2                   # new slots per step at most (each at the nearest unit point no slot explains)
BIRTH_NMS = 2.0              # m: unit points this close to a new slot's are its unit too (no second slot)
REACQUIRE = 4.0              # m: an unexplained unit point this close to a free slot's prediction is that slot's again
DUPLICATE = 1.0              # m: of two held slots this close, the one with the lower existence is freed (track NMS:
                             # soft association pulls two slots onto one unit; 2026-12-02 diagnostic: 95% of the held
                             # slots without a label sat on a unit another slot already had)
K_MATES, MATE_RADIUS = 0, 128.0     # shared teammates given to the belief: none for now (user decision 2026-12-01:
                                    # no teammate information shared until the belief is trained well; px8pre-3: 16)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, kv, bias=None):
        n, L, d = x.shape
        S = kv.shape[1]
        sp = lambda t, m: t.view(n, m, self.h, d // self.h).transpose(1, 2)
        y = F.scaled_dot_product_attention(sp(self.q(x), L), sp(self.k(kv), S), sp(self.v(kv), S),
                                           attn_mask=None if bias is None else bias.to(x.dtype))
        return self.o(y.transpose(1, 2).reshape(n, L, d))


class XBlock(nn.Module):
    """Pre-norm: cross-attention to kv (optional additive bias [n, heads, L, S]), self-attention, feed-forward."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.nq, self.nk, self.ns = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ca, self.sa = Attention(d, heads), Attention(d, heads)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

    def forward(self, q, kv, bias=None):
        x = q + self.ca(self.nq(q), self.nk(kv), bias)
        y = self.ns(x)
        x = x + self.sa(y, y)
        return x + self.ff(x)


def rotate(xy: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Rotate [n, ..., 2] by angle a [n] (counter-clockwise)."""
    shape = (-1,) + (1,) * (xy.dim() - 2)
    c, s = torch.cos(a).view(shape), torch.sin(a).view(shape)
    return torch.stack([xy[..., 0] * c - xy[..., 1] * s, xy[..., 0] * s + xy[..., 1] * c], -1)


UNIT_COVER = 1e-3            # a view token "shows a unit" above this share of unit pixels (one pixel = 1/64)


def view_ground(view: torch.Tensor, ads: torch.Tensor, cfg: ViewConfig = ViewConfig()):
    """Per 8 x 8-pixel view token, in the agent frame: its ground point [n, 72, 2] (m; mean depth of its pixels along
    its column's bearing), whether it shows any surface [n, 72] (sky only: no point), its unit point [n, 72, 2]
    (depth and pixel column weighted by the unit pixels' coverage, friend + enemy) and its unit coverage [n, 72].
    Why both (2026-12-01, px8pre3 views): a soldier fills a few of a token's 64 pixels, so the ground point placed the
    units it shows 4.2 m off (median; 8.7 m at 80%), the unit point 1.4 m (4.1 m)."""
    d = view[:, CH["depth"]].float()
    m = (d > 0).float()
    dist = torch.expm1(d * math.log1p(cfg.depth_scale)) * m
    s = F.avg_pool2d(dist[:, None], 8)[:, 0]
    c = F.avg_pool2d(m[:, None], 8)[:, 0]
    r = s / c.clamp(min=1e-6)                                                     # [n, 6, 12]
    cols = r.shape[-1]
    hh = torch.where(ads, cfg.ads_half_h, cfg.hip_half_h)
    colc = (torch.arange(cols, device=view.device) + 0.5) / cols
    az = hh[:, None] * (1 - 2 * colc)[None]                                       # [n, 12], left +
    gp = torch.stack([r * torch.cos(az)[:, None], r * torch.sin(az)[:, None]], -1)
    cov = (view[:, CH["friend"]].float() + view[:, CH["enemy"]].float()).clamp(max=1.0)
    cw = F.avg_pool2d(cov[:, None], 8)[:, 0]
    ud = F.avg_pool2d((cov * dist)[:, None], 8)[:, 0] / cw.clamp(min=1e-6)
    W = view.shape[-1]
    px = torch.arange(W, device=view.device, dtype=torch.float32)
    ucol = F.avg_pool2d((cov * px)[:, None], 8)[:, 0] / cw.clamp(min=1e-6)         # coverage-weighted pixel column
    uaz = hh[:, None, None] * (1 - 2 * (ucol + 0.5) / W)
    up = torch.stack([ud * torch.cos(uaz), ud * torch.sin(uaz)], -1)
    return gp.flatten(1, 2), (c > 0).flatten(1), up.flatten(1, 2), cw.flatten(1)


@torch.no_grad()
def nearest_mates(pose_all, valid_all, self_all, rows, k: int = K_MATES, radius: float = MATE_RADIUS):
    """The k nearest live agents of each queried row's side (shared, user decision 2026-12-01) -> world xy [n, k, 2],
    world heading [n, k], stance one-hot [n, k, 3], present [n, k]."""
    R = pose_all.shape[0]
    if k == 0:
        n = rows.numel()
        return (torch.zeros(n, 0, 2, device=rows.device), torch.zeros(n, 0, device=rows.device),
                torch.zeros(n, 0, 3, device=rows.device), torch.zeros(n, 0, dtype=torch.bool, device=rows.device))
    side = torch.arange(R, device=rows.device) >= R // 2
    q = pose_all[rows]
    d2 = (pose_all[None, :, 0] - q[:, None, 0]) ** 2 + (pose_all[None, :, 1] - q[:, None, 1]) ** 2
    ok = valid_all[None] & (side[None] == side[rows][:, None]) & (torch.arange(R, device=rows.device)[None]
                                                                   != rows[:, None]) & (d2 <= radius ** 2)
    k = min(k, R)
    v, j = torch.topk(torch.where(ok, -d2, torch.full_like(d2, -1e18)), k, dim=1)
    present = v > -1e17
    return pose_all[j][..., :2], pose_all[j][..., 2], self_all[j][..., 3:6], present


def attend_points(attn: Attention, q, kv, bias, pts, has, unit=None):
    """Cross-attention that also returns, per query and head, the attention-weighted mean of the inputs' ground points
    (over the inputs that have one) and the attention mass on them: the values carry (x, y, 1) * has next to the
    features, so one attention pass gives both. -> (output [n, L, d], mean point [n, L, H, 2], mass [n, L, H], and
    with unit [n, S] (inputs that show a unit): the same over those inputs only, (mean [n, L, H, 2], mass) or None)."""
    n, L, d = q.shape
    S, H = kv.shape[1], attn.h
    sp = lambda t, m: t.view(n, m, H, d // H).transpose(1, 2)
    hv = has.to(q.dtype)
    cols = [pts[..., 0] * hv, pts[..., 1] * hv, hv]
    if unit is not None:
        uv = unit.to(q.dtype)
        cols += [pts[..., 0] * uv, pts[..., 1] * uv, uv]
    g = torch.stack(cols, -1)                                                     # [n, S, 3 or 6]
    v = torch.cat([sp(attn.v(kv), S), g[:, None].expand(n, H, S, g.shape[-1]).to(q.dtype)], -1)
    y = F.scaled_dot_product_attention(sp(attn.q(q), L), sp(attn.k(kv), S), v, attn_mask=bias.to(q.dtype))
    out = attn.o(y[..., :d // H].transpose(1, 2).reshape(n, L, d))
    geo = y[..., d // H:].transpose(1, 2).float()                                # [n, L, H, 3 or 6]
    mass = geo[..., 2]
    upt = None
    if unit is not None:
        um = geo[..., 5]
        upt = (geo[..., 3:5] / um.clamp(min=1e-6)[..., None], um)
    return out, geo[..., :2] / mass.clamp(min=1e-6)[..., None], mass, upt


class BeliefBlock(XBlock):
    """XBlock for the belief tokens with the point summary (option B, user decision 2026-12-01; like the offset from
    the voxel centre in point-cloud encoders): after the cross-attention each token also gets, per head, the offset
    of the attention-weighted ground point of what it attended to from its own centre, and the attention mass on
    inputs with a point; so a unit's position reaches the token below its patch's 8 m (2 m cells)."""

    def __init__(self, d: int, heads: int):
        super().__init__(d, heads)
        self.geo = nn.Linear(heads * (4 * N_FREQ + 1), d)
        nn.init.zeros_(self.geo.weight)
        nn.init.zeros_(self.geo.bias)

    def forward(self, q, kv, bias, pts, has, centres, unit=None):
        """-> new q; with unit (inputs showing a unit [n, S]) also (unit mean point, unit mass) per query and head."""
        out, mean_pt, mass, upt = attend_points(self.ca, self.nq(q), self.nk(kv), bias, pts, has, unit)
        off = (mean_pt - centres[:, :, None]) * (mass[..., None] > 1e-3)            # [n, L, H, 2]
        geo = torch.cat([fourier(off), mass[..., None]], -1).flatten(2)
        x = q + out + self.geo(geo.to(q.dtype))
        y = self.ns(x)
        x = x + self.sa(y, y)
        x = x + self.ff(x)
        return x if unit is None else (x, upt)


class BeliefNet(nn.Module):
    """The belief: input encoders, the token step, the per-token decoders. Trained by the map loss only."""

    def __init__(self, d: int = 128, heads: int = 4, slots: int = 0):
        super().__init__()
        self.d, self.heads, self.n_slots = d, heads, slots
        nf = 4 * N_FREQ
        self.view = ViewTokens(d, in_ch=N_CH - 1)
        self.geo = nn.Linear(nf + 1, d)
        self.ugeo = nn.Linear(nf + 1, d)                      # the unit point of view tokens that show a unit
        nn.init.zeros_(self.ugeo.weight)
        nn.init.zeros_(self.ugeo.bias)
        self.task = mlp(N_VERBS + nf + 4, d, d)
        self.body = mlp(SELF_F + 5, d, d)
        self.embod = mlp(EMB_F, d, d)
        self.mate = mlp(nf + 5, d, d)
        self.kind = nn.Parameter(torch.zeros(5, d))           # view, task, body, unit type, teammate
        self.pos = nn.Linear(nf, d)
        self.scale = nn.Parameter(torch.zeros(3, d))          # fine, coarse, global
        self.glob = nn.Parameter(torch.zeros(N_GLOBAL, d))
        for p in (self.kind, self.scale, self.glob):
            nn.init.normal_(p, std=0.02)
        self.block = BeliefBlock(d, heads)
        self.bias_w = nn.Parameter(torch.full((heads,), math.log(math.e - 1.0)))    # softplus -> 1 at start
        self.gate = nn.Linear(2 * d, 2 * d)
        self.cand = nn.Linear(2 * d, d)
        self.dec = nn.ModuleDict({g: nn.Linear(d, 16 * N_OUT[g]) for g in ("fine", "coarse")})
        if slots:                                             # unit slots (px9)
            self.slot_emb = nn.Parameter(torch.randn(slots, d) * 0.02)          # identity (breaks the symmetry)
            self.slot_state = nn.Linear(nf + 8, d)            # place, velocity, sigma, existence, association -> query
            self.slot_bias_w = nn.Parameter(torch.full((heads,), math.log(math.e - 1.0)))
            self.slot_gate = nn.Linear(2 * d, 2 * d)
            self.slot_cand = nn.Linear(2 * d, d)
            self.slot_gain = nn.Linear(d, 1)                  # how far to move toward the associated unit points
            self.slot_null = nn.Parameter(torch.tensor(-4.5))  # logit of "none of these is my unit" (~3 sigma)
            # existence logit = head + e_mass x association this step + e_keep x previous logit (learned; at the start
            # a slot that associates stays held and one that doesn't fades over ~1-2 s)
            self.slot_e_mass = nn.Parameter(torch.tensor(4.0))
            self.slot_e_keep = nn.Parameter(torch.tensor(0.9))
            self.slot_head = nn.Linear(d, 8)                  # residual move (2), velocity (2), log sigma pos, vel,
            for m in (self.slot_gain, self.slot_head):       # existence, enemy
                nn.init.zeros_(m.weight)
            with torch.no_grad():
                self.slot_gain.bias.fill_(1.0)
                self.slot_head.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, math.log(2.0), 0.0, -0.5, 0.0]))

    def inputs(self, ob, view, mates, frame, rel, relh, odo):
        """This step's input tokens [n, S, d], their ground points (north-up, relative to the agent) [n, S, 2], whether
        they have one [n, S], whether they exist [n, S], whether they show a unit [n, S]."""
        n, dev = view.shape[0], view.device
        gp, has_v, up, ucov = view_ground(view, ob["arm"][:, 1] > 0.5)
        gp, up = rotate(gp, relh), rotate(up, relh)
        unit = ucov > UNIT_COVER
        vt = (self.view(view) + self.geo(torch.cat([fourier(gp), has_v[..., None].float()], -1))
              + self.ugeo(torch.cat([fourier(up) * unit[..., None], ucov[..., None]], -1)) + self.kind[0])
        gp = torch.where(unit[..., None], up, gp)                 # a token showing a unit is placed at the unit
        has_v = has_v | unit
        t = ob["task"]
        anc = rotate(t[:, 0:2], relh)
        verb = F.one_hot(ob["task_verb"].clamp(0, N_VERBS - 1), N_VERBS).float()
        tt = self.task(torch.cat([verb, fourier(anc), t[:, 2:4], t[:, 4:6]], -1))[:, None] + self.kind[1]
        body = self.body(torch.cat([ob["self"], odo, torch.cos(relh)[:, None], torch.sin(relh)[:, None]], -1))
        bt = body[:, None] + self.kind[2]
        et = self.embod(ob["embod"])[:, None] + self.kind[3]
        mxy, mh, mst, mpres = mates
        mrel = to_frame(frame, mxy) - rel[:, None]
        mhd = mh - frame[:, 2:3]
        mt = self.mate(torch.cat([fourier(mrel), mst, torch.cos(mhd)[..., None], torch.sin(mhd)[..., None]], -1))
        mt = mt + self.kind[4]
        x = torch.cat([vt, tt, bt, et, mt], 1)
        z2 = lambda k: torch.zeros(n, k, 2, device=dev)
        pts = torch.cat([gp, anc[:, None], z2(2), mrel], 1)
        has = torch.cat([has_v, torch.ones(n, 1, dtype=torch.bool, device=dev),
                         torch.zeros(n, 2, dtype=torch.bool, device=dev), mpres], 1)
        exists = torch.cat([torch.ones(n, vt.shape[1] + 3, dtype=torch.bool, device=dev), mpres], 1)
        isunit = torch.cat([unit, torch.zeros(n, 3 + mpres.shape[1], dtype=torch.bool, device=dev)], 1)
        return x, pts, has, exists, isunit

    def queries(self, tok, centres):
        """Token content [n, N_TOK, d] + positions (centres north-up, relative to the agent [n, N_FINE + N_COARSE, 2])."""
        n = tok.shape[0]
        pos = torch.cat([self.pos(fourier(centres[:, :N_FINE])) + self.scale[0],
                         self.pos(fourier(centres[:, N_FINE:])) + self.scale[1],
                         (self.glob + self.scale[2]).expand(n, -1, -1)], 1)
        return tok + pos

    def step(self, tok, centres, x, pts, has, exists, isunit=None, slots=None):
        """One belief update -> new token content [n, N_TOK, d]. With slots ({"tok" [n, K, d], "c" predicted place
        relative to the agent [n, K, 2], "s" attention width [n, K] (m), "q" state query [n, K, d]}): -> (tokens, new
        slot content [n, K, d])."""
        q = self.queries(tok, centres)
        s = torch.cat([torch.full((N_FINE,), FINE.patch_m, device=tok.device),
                       torch.full((N_COARSE,), COARSE.patch_m, device=tok.device)])
        d2 = ((centres[:, :, None] - pts[:, None]) ** 2).sum(-1)                  # [n, N_FINE + N_COARSE, S]
        b = torch.where(has[:, None], -d2 / (2 * s[None, :, None] ** 2), torch.zeros_like(d2))
        b = torch.cat([b, torch.zeros(b.shape[0], N_GLOBAL, b.shape[2], device=b.device)], 1)
        b = torch.where(exists[:, None], b, torch.full_like(b, -1e4))
        bias = b[:, None] * F.softplus(self.bias_w)[None, :, None, None]
        cen = torch.cat([centres, torch.zeros(centres.shape[0], N_GLOBAL, 2, device=centres.device)], 1)
        if slots is None:
            c = self.block(q, x, bias, pts, has, cen)
        else:
            qs = slots["tok"] + slots["q"] + self.slot_emb
            ds = ((slots["c"][:, :, None] - pts[:, None]) ** 2).sum(-1)              # [n, K, S]
            bs = torch.where(has[:, None], -ds / (2 * slots["s"][:, :, None] ** 2), torch.zeros_like(ds))
            bs = torch.where(exists[:, None], bs, torch.full_like(bs, -1e4))
            bias = torch.cat([bias, bs[:, None] * F.softplus(self.slot_bias_w)[None, :, None, None]], 2)
            c = self.block(torch.cat([q, qs.to(q.dtype)], 1), x, bias, pts, has, torch.cat([cen, slots["c"]], 1))
            c, cs = c[:, :N_TOK], c[:, N_TOK:]
        z, r = torch.sigmoid(self.gate(torch.cat([tok, c], -1))).chunk(2, -1)
        cand = torch.tanh(self.cand(torch.cat([r * tok, c], -1)))
        new = (1 - z) * tok + z * cand
        if slots is None:
            return new
        st = slots["tok"].to(cs.dtype)
        z, r = torch.sigmoid(self.slot_gate(torch.cat([st, cs], -1))).chunk(2, -1)
        cand = torch.tanh(self.slot_cand(torch.cat([r * st, cs], -1)))
        return new, (1 - z) * st + z * cand

    @staticmethod
    def births(c, held, s, u, um, n_births: int = BIRTHS):
        """Unit points within SLOT_WINDOW (the labels' reach) that no held slot explains (within max(sigma, 1.5 m) of
        it), at most n_births per step, nearest to the
        agent first: a free slot predicted within REACQUIRE of it takes it back (keeps its identity), otherwise the first
        free slot starts there; unit points within BIRTH_NMS of it are taken with it. c [n, K, 2] predicted places,
        held [n, K], s [n, K] widths, u [n, S, 2] input points, um [n, S] those showing a unit (all relative to the agent)
        -> (places [n, K, 2], born [n, K], taken back [n, K])."""
        n, K = held.shape
        c = c.detach()
        dist2 = ((c[:, :, None] - u[:, None]) ** 2).sum(-1)                            # [n, K, S]
        rad = torch.clamp(s, min=1.5)
        cand = um & ~(held[:, :, None] & (dist2 < rad[..., None] ** 2)).any(1) & (u.abs().amax(-1) <= SLOT_WINDOW)
        free = ~held
        born, back = torch.zeros_like(held), torch.zeros_like(held)
        du = (u ** 2).sum(-1)
        rr = torch.arange(n, device=c.device)
        for _ in range(n_births):
            v, j = torch.where(cand, du, torch.full_like(du, float("inf"))).min(1)
            kf = free & ~born & ~back
            ok = torch.isfinite(v) & kf.any(1)
            pos = u[rr, j]                                                               # [n, 2]
            dk = torch.where(kf, ((c - pos[:, None]) ** 2).sum(-1), torch.full_like(du[:, :K], float("inf")))
            dmin, knear = dk.min(1)
            near = ok & (dmin < REACQUIRE ** 2)
            kb = F.one_hot(knear, K).bool() & near[:, None]
            kn = F.one_hot(kf.float().argmax(1), K).bool() & (ok & ~near)[:, None]
            c = torch.where(kn[..., None], pos[:, None].expand_as(c), c)
            born, back = born | kn, back | kb
            cand = cand & ~((((u - pos[:, None]) ** 2).sum(-1) < BIRTH_NMS ** 2) & ok[:, None])
        return c, born, back

    def associate(self, c, s, u, um):
        """Each slot's association with this step's unit points: softmax over them (logit -d^2 / 2 s^2) and a learned
        "none" -> innovation (weighted unit point - c) [n, K, 2], associated mass [n, K]."""
        d2 = ((c[:, :, None] - u[:, None]) ** 2).sum(-1)
        lg = torch.where(um[:, None], -d2 / (2 * s[..., None] ** 2), torch.full_like(d2, float("-inf")))
        w = torch.softmax(torch.cat([lg, self.slot_null.expand(*lg.shape[:2], 1)], -1), -1)[..., :-1]
        w = torch.nan_to_num(w)
        return (w[..., None] * (u[:, None] - c[:, :, None])).sum(2), w.sum(-1)

    def slot_update(self, hs, c, innov, mass, e_prev):
        """New slot content hs [n, K, d], predicted place c (relative to the agent), innovation [n, K, 2], associated
        mass [n, K], previous existence logit [n, K] -> explicit outputs [n, K, 8] with the place still relative to the
        agent: c + sigmoid(gain) x innovation + residual; existence as in __init__ (clamped to +-8)."""
        o = self.slot_head(hs.float())
        ex = (o[..., 6] + self.slot_e_mass * mass + self.slot_e_keep * e_prev).clamp(-8.0, 8.0)[..., None]
        p = c + torch.sigmoid(self.slot_gain(hs.float())) * innov + o[..., 0:2]
        lsp = o[..., 4:5].clamp(math.log(0.25), math.log(64.0))
        lsv = o[..., 5:6].clamp(math.log(0.25), math.log(16.0))
        return torch.cat([p, o[..., 2:4], lsp, lsv, ex, o[..., 7:8]], -1)

    def decode(self, tok) -> dict:
        """Token content [n, N_TOK, d] -> {"fine": [n, N_OUT["fine"], 40, 40], "coarse": [n, N_OUT["coarse"], 32, 32]}
        (training)."""
        out = {}
        for name, g, sl in (("fine", FINE, slice(0, N_FINE)), ("coarse", COARSE, slice(N_FINE, N_FINE + N_COARSE))):
            n, P = tok.shape[0], g.patches
            k = N_OUT[name]
            y = self.dec[name](tok[:, sl]).view(n, P, P, 4, 4, k)                  # token (i, j), cell (a, b)
            out[name] = y.permute(0, 5, 1, 3, 2, 4).reshape(n, k, P * 4, P * 4)
        return out


def grow_decoder(key: str, old: torch.Tensor | None, new: torch.Tensor) -> torch.Tensor:
    """A checkpoint's per-token decoder (Linear d -> 16 cells x k channels) into one with more channels per cell: the
    old channels keep their weights at their place in each cell, the new ones keep their initial weights. Any other
    changed tensor: the new one."""
    if old is None or not key.startswith("bel.dec.") or old.shape[1:] != new.shape[1:] or old.shape[0] % 16 \
            or new.shape[0] % 16 or old.shape[0] > new.shape[0]:
        return new
    k_old, k_new = old.shape[0] // 16, new.shape[0] // 16
    out = new.clone().view(16, k_new, *new.shape[1:])
    out[:, :k_old] = old.view(16, k_old, *old.shape[1:])
    return out.view_as(new)


def load_compat(policy, sd: dict) -> list:
    """Load a belief-token checkpoint into a possibly newer BeliefPolicy: new or reshaped tensors keep their initial
    weights, except decoders with more channels per cell (grow_decoder). -> the keys that were not loaded as they are."""
    sd, cur = dict(sd), policy.state_dict()
    redone = [k for k in cur if k not in sd or sd[k].shape != cur[k].shape]
    for k in redone:
        sd[k] = grow_decoder(k, sd.get(k), cur[k])
        if k.startswith("std_ads.") and k.replace("std_ads.", "std_head.") in sd:   # the sights-up noise head
            sd[k] = sd[k.replace("std_ads.", "std_head.")].clone()
    policy.load_state_dict({k: sd[k] for k in cur})
    return redone


def shift_tokens(tok: torch.Tensor, P: int, delta: torch.Tensor) -> torch.Tensor:
    """[n, P * P, d] patch tokens (row-major y, x); the agent's patch moved by delta [n, 2] (x, y) -> new[i, j] =
    old[i + dy, j + dx], zero where that falls outside."""
    n, dev = tok.shape[0], tok.device
    a = torch.arange(P, device=dev)
    i = a[None, :, None] + delta[:, 1, None, None]
    j = a[None, None, :] + delta[:, 0, None, None]
    ok = (i >= 0) & (i < P) & (j >= 0) & (j < P)
    src = (i.clamp(0, P - 1) * P + j.clamp(0, P - 1)).flatten(1)
    out = torch.gather(tok, 1, src[..., None].expand(-1, -1, tok.shape[-1]))
    return out * ok.flatten(1)[..., None]


class BeliefPolicy(FusionPolicy):
    """FusionPolicy's encoders (instruction, unit type, body, view CNN; px6's weights fit them) + the belief + action
    queries. Constructor arguments as FusionPolicy's, plus queries / policy_layers / feat; the others are ignored."""

    def __init__(self, n_types: int, d: int = 128, heads: int = 4, queries: int = 3, policy_layers: int = 2,
                 feat: int = 512, slots: int = 0, **kw):
        for k in ("hidden", "layers", "summary", "minimap", "task_channel", "belief", "view", "task_pointer"):
            kw.pop(k, None)
        super().__init__(n_types, d=d, hidden=feat, layers=1, heads=heads, view=True, minimap=False,
                         task_channel=False, **kw)
        del self.fusion, self.norm, self.out, self.gru
        self.bel = BeliefNet(d, heads, slots)
        self.n_slots = slots
        if slots:                                              # the policy reads the slots as tokens (px9)
            self.pslot = nn.Linear(4 * N_FREQ + 3, d)
            self.pkind_slot = nn.Parameter(torch.randn(d) * 0.02)
            # per head, added to the action queries' attention logits on the slot tokens: starts low (-2: the 48
            # new keys take ~2.5% of the attention), so slots joining a trained policy barely move it at first
            self.pslot_bias = nn.Parameter(torch.full((heads,), -2.0))
        self.odo = nn.Linear(5, d)
        nn.init.zeros_(self.odo.weight)
        nn.init.zeros_(self.odo.bias)
        self.q = nn.Parameter(torch.randn(queries, d) * 0.02)
        self.pblocks = nn.ModuleList(XBlock(d, heads) for _ in range(policy_layers))
        self.ppos = nn.Linear(4 * N_FREQ, d)
        self.pkind = nn.Parameter(torch.zeros(3, d))           # belief fine, coarse, global (policy side)
        nn.init.normal_(self.pkind, std=0.02)
        self.feat = nn.Sequential(nn.Linear(queries * d, feat), nn.ReLU())
        self.state_size = N_TOK * d + slots * (d + SLOT_F) + TAIL

    def initial_state(self, n: int, device) -> torch.Tensor:
        return torch.zeros(n, self.state_size, device=device)

    # ---- the episode frame, odometry and the grids (from the pose and the carried tail) ----
    def frame_of(self, pose: torch.Tensor, h: torch.Tensor) -> dict:
        tail = h[:, -TAIL:]
        new = tail[:, 10] < 0.5
        frame = torch.where(new[:, None], pose[:, :3], tail[:, 0:3])
        prev = torch.where(new[:, None], pose[:, :3], tail[:, 3:6])
        rel = to_frame(frame, pose[:, None, :2])[:, 0]
        relh = wrap(pose[:, 2] - frame[:, 2])
        dxy = rotate(pose[:, None, :2] - prev[:, None, :2], -pose[:, 2])[:, 0]       # own movement, own frame
        odo = torch.cat([dxy, wrap(pose[:, 2] - prev[:, 2])[:, None]], -1)
        pf, pc = patch_index(FINE, rel), patch_index(COARSE, rel)
        opf = torch.where(new[:, None], pf, tail[:, 6:8].round().long())
        opc = torch.where(new[:, None], pc, tail[:, 8:10].round().long())
        return {"new": new, "frame": frame, "rel": rel, "relh": relh, "odo": odo, "pf": pf, "pc": pc,
                "opf": opf, "opc": opc, "pose": pose[:, :3]}

    def centres(self, fr: dict) -> torch.Tensor:
        """Token centres, north-up, relative to the agent [n, N_FINE + N_COARSE, 2]."""
        return torch.cat([token_centres(FINE, fr["pf"]), token_centres(COARSE, fr["pc"])], 1) - fr["rel"][:, None]

    def belief_step(self, ob: dict, view, mates, h: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """One step of the belief for n rows -> (new state [n, state_size], frame info for the policy)."""
        n, d = h.shape[0], self.d
        fr = self.frame_of(ob["pose"], h)
        tok = h[:, :N_TOK * d].view(n, N_TOK, d) * (~fr["new"]).float()[:, None, None]
        tok = torch.cat([shift_tokens(tok[:, :N_FINE], FINE.patches, fr["pf"] - fr["opf"]),
                         shift_tokens(tok[:, N_FINE:N_FINE + N_COARSE], COARSE.patches, fr["pc"] - fr["opc"]),
                         tok[:, N_FINE + N_COARSE:]], 1)
        cen = self.centres(fr)
        with self._autocast(view):
            x, pts, has, exists, isunit = self.bel.inputs(ob, view, mates, fr["frame"], fr["rel"], fr["relh"],
                                                          fr["odo"])
        slots = None
        if self.n_slots:                                       # predict, start new slots, associate
            st, sx = self.slots_of(h)
            keepf = (~fr["new"]).float()[:, None, None]
            st, sx = st * keepf, sx * keepf
            e_logit = torch.where(fr["new"][:, None], torch.full_like(sx[..., 6], -4.0), sx[..., 6])
            held = e_logit > 0
            c = sx[..., 0:2] + sx[..., 2:4] * DT - fr["rel"][:, None]
            s = torch.where(held, torch.exp(sx[..., 4].detach()).clamp(0.5, S_HELD_MAX),     # width: no gradient
                            torch.full_like(c[..., 0], S_HELD_MAX))
            u = pts.float()
            cb, born, back = self.bel.births(c, held, s, u, isunit)
            c = torch.where(born[..., None], cb, c)            # (keeps the gradient through kept predictions)
            b_ = born[..., None]
            s = torch.where(born, torch.ones_like(s), torch.where(back, torch.full_like(s, 2.0), s))
            st = torch.where(b_, torch.zeros_like(st), st)
            v = torch.where(b_, torch.zeros_like(sx[..., 2:4]), sx[..., 2:4])
            lsp = torch.where(b_, torch.zeros_like(sx[..., 4:5]), sx[..., 4:5])
            e = torch.where(born, torch.full_like(e_logit, 0.5), torch.sigmoid(e_logit))
            innov, mass = self.bel.associate(c, s, u, isunit)
            act = (held | born | back)[..., None].float()      # other free slots don't associate (they wait)
            innov, mass = innov * act, mass * act[..., 0]
            qst = self.bel.slot_state(torch.cat([fourier(c), v / 5.0, lsp, e[..., None], innov / 4.0, mass[..., None],
                                                 b_.float()], -1))
            slots = {"tok": st, "c": c, "s": s, "q": qst}
        with self._autocast(view):
            if slots is None:
                tok = self.bel.step(tok, cen, x, pts, has, exists)
            else:
                tok, stn = self.bel.step(tok, cen, x, pts, has, exists, slots=slots)
        parts = [tok.float().flatten(1)]
        if slots is not None:
            out = self.bel.slot_update(stn.float(), slots["c"], innov, mass,
                                       torch.where(born, torch.zeros_like(e_logit), e_logit))
            out = torch.cat([out[..., 0:2] + fr["rel"][:, None], out[..., 2:], born[..., None].float()], -1)
            out = self.suppress_duplicates(out)
            parts += [stn.float().flatten(1), out.flatten(1)]
        tail = torch.cat([fr["frame"], fr["pose"], fr["pf"].float(), fr["pc"].float(),
                          torch.ones(n, 1, device=h.device)], -1)
        fr["centres"] = cen
        return torch.cat(parts + [tail], -1), fr

    @staticmethod
    def suppress_duplicates(out: torch.Tensor) -> torch.Tensor:
        """Track NMS on the explicit outputs [n, K, SLOT_F]: a held slot (existence logit > 0) within DUPLICATE of a
        held slot with a higher existence (ties: the lower index) is freed (existence logit -4)."""
        e = out[..., 6]
        held = e > 0
        d2 = ((out[:, :, None, 0:2] - out[:, None, :, 0:2]) ** 2).sum(-1)               # [n, K, K]
        K = e.shape[1]
        idx = torch.arange(K, device=e.device)
        stronger = (e[:, None, :] > e[:, :, None]) | ((e[:, None, :] == e[:, :, None]) & (idx[None, None] < idx[None, :, None]))
        dom = (held[:, :, None] & held[:, None, :] & (d2 < DUPLICATE ** 2) & stronger
               & (idx[None, :, None] != idx[None, None])).any(-1)
        return torch.cat([out[..., :6], torch.where(dom, torch.full_like(e, -4.0), e)[..., None], out[..., 7:]], -1)

    def slots_of(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> slot content [n, K, d], explicit outputs [n, K, SLOT_F] (x, y in the episode frame, vx, vy, log sigma pos,
        log sigma vel, existence logit, enemy logit, born this step)."""
        n, d, K = h.shape[0], self.d, self.n_slots
        o = N_TOK * d
        return h[:, o:o + K * d].view(n, K, d), h[:, o + K * d:o + K * (d + SLOT_F)].view(n, K, SLOT_F)

    def tokens_of(self, h: torch.Tensor) -> torch.Tensor:
        return h[:, :N_TOK * self.d].view(h.shape[0], N_TOK, self.d)

    def readout(self, ob: dict, view, h: torch.Tensor, fr: dict) -> torch.Tensor:
        """Policy features [n, feat] from the belief (no gradient into it) and this step's inputs."""
        n = h.shape[0]
        with self._autocast(view):
            tok = self.tokens_of(h).detach()
            ca = rotate(fr["centres"], -fr["relh"])                                  # agent frame
            pos = torch.cat([self.ppos(fourier(ca[:, :N_FINE])) + self.pkind[0],
                             self.ppos(fourier(ca[:, N_FINE:])) + self.pkind[1],
                             self.pkind[2].expand(n, N_GLOBAL, -1)], 1)
            bt = tok + pos
            vt = self.view_cnn(view) + self._s("unit")
            task = self.task_tokens(ob["task_verb"], ob["task"])
            emb = (self.embod(ob["embod"]) + self.own_type(ob["type"]))[:, None] + self._s("embodiment")
            rh = fr["relh"][:, None]
            body = (self.body(self.body_input(ob, ob["self"], ob["self_rel"]))
                    + self.odo(torch.cat([fr["odo"], torch.cos(rh), torch.sin(rh)], -1)))[:, None] + self._s("body")
            kv = [bt, vt, task, emb, body]
            if self.n_slots:                                   # one token per hypothesised unit (agent frame)
                st, sx = self.slots_of(h)
                sx = sx.detach()
                pa = rotate(sx[..., 0:2] - fr["rel"][:, None], -fr["relh"])
                va = rotate(sx[..., 2:4], -fr["relh"])
                sf = torch.cat([fourier(pa), va / 5.0, torch.sigmoid(sx[..., 6:7])], -1)
                kv.append(st.detach() + self.pslot(sf) + self.pkind_slot)
            nk = sum(t.shape[1] for t in kv)
            kv = torch.cat(kv, 1)
            q = self.q.expand(n, -1, -1)
            bias = None
            if self.n_slots:
                bias = torch.zeros(1, self.pslot_bias.shape[0], q.shape[1], nk, device=kv.device, dtype=kv.dtype)
                bias[..., nk - self.n_slots:] = self.pslot_bias[None, :, None, None].to(kv.dtype)
                bias = bias.expand(n, -1, -1, -1)
            for blk in self.pblocks:
                q = blk(q, kv, bias)
            f = self.feat(q.flatten(1))
        return f.float()

    @torch.no_grad()
    def act(self, ob: dict, crops, h: torch.Tensor, greedy: bool = False, priv: torch.Tensor | None = None):
        h, fr = self.belief_step(ob, crops["view"], crops["mates"], h)
        f = self.readout(ob, crops["view"], h, fr)
        mu, std, logits, v = self.heads(f, priv, ob)
        logits = self.adjust_logits(logits, ob)
        self.last_dist = (mu, std, logits)
        cont, disc, masks = self.actions.sample(mu, std, logits, ob, greedy)
        return cont, disc, self.log_prob(mu, std, logits, cont, disc, masks), v, h

    @torch.no_grad()
    def act_live(self, ob: dict, static: torch.Tensor, h: torch.Tensor, world_wh, geo, greedy: bool = False):
        from .obs import critic_maps
        from .view import render_view
        R = ob["agent"].shape[0]
        idx = ob["agent"].nonzero().squeeze(-1)
        sub = {k: v[idx] for k, v in ob.items() if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == R}
        priv = (critic_maps(static, ob["pose"], ob["self"], ob["agent"], idx, world_wh)
                if self.critic == "priv" else None)
        view = render_view(static, sub, world_wh)
        mates = nearest_mates(ob["pose"], ob["agent"], ob["self"], idx)
        c, d, lp, v, hn = self.act(sub, {"view": view, "mates": mates}, h[idx], greedy, priv)
        self.last_view, self.last_idx = (idx, view), idx
        cont = torch.zeros(R, c.shape[1], device=c.device, dtype=c.dtype)
        disc = torch.zeros(R, d.shape[1], device=d.device, dtype=d.dtype)
        logp, value, h = torch.zeros(R, device=c.device), torch.zeros(R, device=c.device), h.clone()
        cont[idx], disc[idx], logp[idx], value[idx], h[idx] = c, d, lp, v, hn
        return cont, disc, logp, value, h

    # ---- training: replay a rollout's rows ----
    def replay(self, ob: dict, views, mates: list, keep, h0, T: int, n: int, grad: bool):
        """ob: [T * n] rows, views [T * n, ...], mates: per step tuples, keep [T, n], h0 [n, state_size] -> states
        [T * n, state_size] and the frame info per step (dicts of [T * n] tensors)."""
        h, hs, frs = h0, [], []
        with torch.set_grad_enabled(grad):
            for t in range(T):
                sl = slice(t * n, (t + 1) * n)
                h = h * keep[t, :, None]
                h, fr = self.belief_step({k: v[sl] for k, v in ob.items()}, views[sl], mates[t], h)
                hs.append(h)
                frs.append({k: fr[k] for k in ("relh", "odo", "centres", "rel")})
        return torch.cat(hs), {k: torch.cat([f[k] for f in frs]) for k in frs[0]}
