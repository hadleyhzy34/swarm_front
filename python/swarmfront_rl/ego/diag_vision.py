"""Diagnostic C, vision variant (2026-11-28): does a frozen, generic pretrained image encoder (DINOv2) carry the
KILL_AT target's direction precisely enough to aim (~1 deg), from a picture of what the agent sees in its 120 deg view?

Same states as diag_aim (mix3 checkpoint driving KILL_AT agents on new maps, rows with the target in sight and inside
the aim range). Each row is rendered from the agent's own observation only (its seen units, the target in red, and its
map crop), two ways:
- "eye": a first-person view, 120 deg wide x 60 deg high (columns = bearing, rows = elevation): sky, ground, each seen
  unit as a box of its real angular size (posture height), nearest in front, anti-aliased;
- "top": the agent's top-down view cone (45 m ahead, +-40 m to the sides; terrain, buildings, canopy from the map crop),
  each seen unit a 0.5 m disc, anti-aliased. Elevation is not in this picture, so its probes predict yaw only.
Probes, fitted on all maps but the last and tested on the last:
- frozen DINOv2 ViT-S/14: linear on [CLS, mean patch]; attentive probe (one learned query over the patch tokens);
- a small CNN trained from scratch on the same pictures, supervised (what the picture itself allows);
- the policy's own features (fusion output, GRU state), MLP (the representation diag_aim measured).
The error reported is the yaw error (both views) and, for "eye", the full angle (yaw + pitch).

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.diag_vision --ckpt runs/mix3/latest.pt
"""
from __future__ import annotations

import argparse
import math
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .diag_aim import DEG, PITCH_MAX, YAW_MAX, ang, collect
from .eval_tasks import load
from .fusion import BlindMlpPolicy, FusionPolicy
from .policy import EgoPolicy
from .train import make_env, pick_device

VIEW_H, VIEW_V = math.radians(60), math.radians(30)     # eye view: half width (= the field of view), half height
HEIGHT = (1.8, 1.15, 0.45)                               # m, top of a standing / crouching / prone soldier
RADIUS = 0.5                                             # m (rifleman)
TOP_SCALE = 448 / 80.0                                   # px per m in the top view (80 m across)
SKY, GROUND = (0.62, 0.75, 0.90), (0.55, 0.50, 0.36)
C_TARGET, C_ENEMY, C_FRIEND, C_STRUCT = (0.90, 0.08, 0.08), (0.12, 0.12, 0.12), (0.10, 0.30, 0.90), (0.45, 0.30, 0.15)
TERRAIN = ((0.60, 0.56, 0.40), (0.45, 0.55, 0.30), (0.35, 0.50, 0.25), (0.70, 0.65, 0.45), (0.30, 0.40, 0.60),
           (0.50, 0.45, 0.35), (0.55, 0.55, 0.50))       # 7 terrain kinds (fixed palette, the kinds only differ)


def _unit_colours(e, tgt, dev):
    col = torch.tensor([C_ENEMY, C_FRIEND, C_STRUCT, C_TARGET], device=dev)
    k = torch.where(e[..., 10] > 0.5, 2, torch.where(e[..., 9] > 0.5, 0, 1))
    k = torch.where(tgt > 0.5, 3, k)
    return col[k]                                                        # [B, K, 3]


def _order(e, mask):
    """Token order, farthest first (painter's algorithm); padding first (it paints nothing)."""
    d = torch.where(mask, e[..., 2], torch.full_like(e[..., 2], 1e3))
    return torch.argsort(d, -1, descending=True)


def _cover(lo, hi, n, dev):
    """Box coverage of pixel cells [0, n) by the interval [lo, hi] (px), per row: [B, n]."""
    c = torch.arange(n, device=dev, dtype=torch.float32)
    return (torch.minimum(c + 1, hi[:, None]) - torch.maximum(c, lo[:, None])).clamp(0, 1)


def render_eye(e, mask, tgt, me, W=448, H=224):
    dev = e.device
    B, K, _ = e.shape
    elev = VIEW_V - (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) / H * 2 * VIEW_V
    img = torch.where(elev[None, :, None] > 0, torch.tensor(SKY, device=dev)[:, None, None],
                      torch.tensor(GROUND, device=dev)[:, None, None]).expand(B, 3, H, W).clone()
    eye = me[:, 0] * 1.5
    cols = _unit_colours(e, tgt, dev)
    for k in _order(e, mask).unbind(-1):
        g = lambda t: t.gather(1, k[:, None]).squeeze(1)                   # noqa: E731
        fx, fy, dz = g(e[..., 0]) * 40.0, g(e[..., 1]) * 40.0, g(e[..., 3]) * 3.0
        st = torch.stack([g(e[..., 6]), g(e[..., 7]), g(e[..., 8])], -1)
        hgt = (st * torch.tensor(HEIGHT, device=dev)).sum(-1)
        dh = torch.hypot(fx, fy).clamp(min=0.3)
        b, half = torch.atan2(fy, fx), torch.atan(RADIUS / dh)
        x0 = (VIEW_H - (b + half)) / (2 * VIEW_H) * W
        x1 = (VIEW_H - (b - half)) / (2 * VIEW_H) * W
        top, bot = torch.atan2(dz + hgt - eye, dh), torch.atan2(dz - eye, dh)
        y0, y1 = (VIEW_V - top) / (2 * VIEW_V) * H, (VIEW_V - bot) / (2 * VIEW_V) * H
        a = _cover(y0, y1, H, dev)[:, :, None] * _cover(x0, x1, W, dev)[:, None, :]
        a = a * (g(mask.float()) * (fx > 0).float())[:, None, None]
        c = cols.gather(1, k[:, None, None].expand(B, 1, 3)).squeeze(1)
        img = img * (1 - a[:, None]) + c[:, :, None, None] * a[:, None]
    return img


def render_top(e, mask, tgt, crop, W=448, H=266):
    dev = e.device
    B = e.shape[0]
    full = F.interpolate(crop.float(), size=(round(48 * TOP_SCALE), W), mode="bilinear", align_corners=False)[:, :, :H]
    pal = torch.tensor(TERRAIN, device=dev)
    base = torch.einsum("bkhw,kc->bchw", full[:, 1:8], pal)
    base = base * (1 + 0.15 * full[:, 0:1].clamp(-2, 2))
    for ch, c in ((9, (0.10, 0.35, 0.10)), (11, (0.20, 0.45, 0.15)), (10, (0.50, 0.30, 0.20)), (8, (0.30, 0.30, 0.30))):
        a = full[:, ch:ch + 1].clamp(0, 1)
        base = base * (1 - a) + torch.tensor(c, device=dev)[:, None, None] * a
    img = base * full[:, 12:13].clamp(0, 1)                               # outside the view: black
    rows = (torch.arange(H, device=dev, dtype=torch.float32) + 0.5)[None, :, None]
    colsx = (torch.arange(W, device=dev, dtype=torch.float32) + 0.5)[None, None, :]
    r_px = RADIUS * TOP_SCALE
    cols = _unit_colours(e, tgt, dev)

    def disc(img, fx, fy, c, on):
        rc, cc = (45.0 - fx) * TOP_SCALE, (40.0 - fy) * TOP_SCALE
        d = torch.sqrt((rows - rc[:, None, None]) ** 2 + (colsx - cc[:, None, None]) ** 2)
        a = ((r_px - d + 0.5).clamp(0, 1) * on[:, None, None])[:, None]
        return img * (1 - a) + c[:, :, None, None] * a
    for k in _order(e, mask).unbind(-1):
        g = lambda t: t.gather(1, k[:, None]).squeeze(1)                   # noqa: E731
        c = cols.gather(1, k[:, None, None].expand(B, 1, 3)).squeeze(1)
        img = disc(img, g(e[..., 0]) * 40.0, g(e[..., 1]) * 40.0, c, g(mask.float()))
    z = torch.zeros(B, device=dev)
    return disc(img, z, z, torch.ones(B, 3, device=dev), torch.ones(B, device=dev))   # the agent itself, white


def write_png(path: Path, img: torch.Tensor) -> None:
    """[3, H, W] in [0, 1] -> 8-bit RGB PNG (no image library needed)."""
    a = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)  # noqa: E731
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class AttnProbe(nn.Module):
    """One learned query attending over frozen patch tokens (+ a learned position embedding), then an MLP."""

    def __init__(self, dim: int, n_tok: int, out: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, dim))
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Linear(512, out))

    def forward(self, tok):
        t = self.norm(tok) + self.pos
        o, _ = self.attn(self.q.expand(t.shape[0], -1, -1), t, t)
        return self.head(o.squeeze(1))


class SmallCnn(nn.Module):
    """CNN from scratch (with coordinate channels, so position is easy to read out)."""

    def __init__(self, H: int, W: int, out: int = 2, in_ch: int = 3):
        super().__init__()
        ch = [in_ch + 2, 32, 64, 96, 128]
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(ch[i], ch[i + 1], 3, stride=2, padding=1), nn.ReLU()]
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            n = self.conv(torch.zeros(1, in_ch + 2, H, W)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n, 256), nn.ReLU(), nn.Linear(256, out))

    def forward(self, img):
        B, _, H, W = img.shape
        yy = torch.linspace(-1, 1, H, device=img.device)[None, None, :, None].expand(B, 1, H, W)
        xx = torch.linspace(-1, 1, W, device=img.device)[None, None, None, :].expand(B, 1, H, W)
        return self.head(self.conv(torch.cat([img, yy, xx], 1)))


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def errors(P, Y, pitch: bool):
    """Prediction [N, 2] (normalised yaw, pitch) vs target [N, 2] (rad) -> (yaw error, full angle or None)."""
    yaw, pit = P[:, 0] * YAW_MAX, P[:, 1] * PITCH_MAX
    e_yaw = (yaw - Y[:, 0]).abs()
    return e_yaw.cpu(), (ang(yaw, pit, Y[:, 0], Y[:, 1]).cpu() if pitch else None)


def show(label, e_yaw, e_full=None):
    def s(e):
        e = e * DEG
        return (f"median {float(e.median()):.2f} deg, 90% {float(torch.quantile(e, 0.9)):.2f}, "
                f"under 1 deg {float((e < 1).float().mean()):.1%}")
    print(f"   {label:44s} yaw: {s(e_yaw)}" + (f" | full: {s(e_full)}" if e_full is not None else ""), flush=True)


def run_view(view, data, Y, ep, device, dino, args, size=None):
    """size (W, H): picture size (default 448 x 224 eye, 448 x 266 top). dino None: the CNN only."""
    tr = (ep != ep.max()).nonzero().squeeze(-1)
    te = (ep == ep.max()).nonzero().squeeze(-1)
    pitch = view == "eye"
    W, H = size or ((448, 224) if view == "eye" else (448, 266))

    def render(idx):
        e = data["ent"][idx].to(device)
        m = data["ent_mask"][idx].to(device)
        t = data["ent_target"][idx].to(device)
        if view == "eye":
            return render_eye(e, m, t, data["self_raw"][idx].to(device), W, H)
        return render_top(e, m, t, data["crop"][idx].to(device), W, H)

    out = Path(args.examples)
    for j in range(4):
        write_png(out.with_name(f"{out.stem}_{view}{W}x{H}_{j}.png"), render(te[j * 997 % len(te):][:1])[0])
    mean, std = torch.tensor(MEAN, device=device)[:, None, None], torch.tensor(STD, device=device)[:, None, None]
    n_tok = (H // 14) * (W // 14)

    def feats(img):
        if dino is None:
            return None, None
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f = dino.forward_features((img[:, :, :H // 14 * 14, :W // 14 * 14] - mean) / std)
        return f["x_norm_clstoken"].float(), f["x_norm_patchtokens"].float()

    w = torch.tensor([1.0, 1.0 if pitch else 0.0], device=device)
    Yd = Y.to(device)
    Yn = Yd / torch.tensor([YAW_MAX, PITCH_MAX], device=device)
    cnn = SmallCnn(H, W).to(device)
    models = {"small CNN from scratch (supervised)": cnn}
    lin = attn = None
    if dino is not None:
        lin = nn.Linear(2 * dino.embed_dim, 2).to(device)
        attn = AttnProbe(dino.embed_dim, n_tok).to(device)
        models = {"DINOv2 ViT-S/14 frozen, linear": lin, "DINOv2 ViT-S/14 frozen, attentive probe": attn, **models}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=1e-3 if m is lin else 3e-4) for k, m in models.items()}
    scheds = {k: torch.optim.lr_scheduler.CosineAnnealingLR(o, args.steps) for k, o in opts.items()}
    for step in range(args.steps):
        b = tr[torch.randint(len(tr), (args.batch,))]
        img = render(b)
        cls, pt = feats(img)
        preds = {"small CNN from scratch (supervised)": cnn(img)}
        if dino is not None:
            preds["DINOv2 ViT-S/14 frozen, linear"] = lin(torch.cat([cls, pt.mean(1)], -1))
            preds["DINOv2 ViT-S/14 frozen, attentive probe"] = attn(pt)
        for k, p in preds.items():
            loss = ((p - Yn[b.to(device)]) ** 2 * w).mean()
            opts[k].zero_grad()
            loss.backward()
            opts[k].step()
            scheds[k].step()
        if (step + 1) % max(1, args.steps // 4) == 0:
            print(f"   ... step {step + 1}/{args.steps}", flush=True)
    P = {k: [] for k in models}
    with torch.no_grad():
        for c in te.split(256):
            img = render(c)
            cls, pt = feats(img)
            if dino is not None:
                P["DINOv2 ViT-S/14 frozen, linear"].append(lin(torch.cat([cls, pt.mean(1)], -1)))
                P["DINOv2 ViT-S/14 frozen, attentive probe"].append(attn(pt))
            P["small CNN from scratch (supervised)"].append(cnn(img))
    for k in models:
        show(k, *errors(torch.cat(P[k]), Yd[te.to(device)], pitch))


def feature_probe(X, Y, ep, device, steps):
    """MLP probe from the policy's own features (as diag_aim), yaw + pitch."""
    X, Y, ep = X.to(device), Y.to(device), ep.to(device)
    tr, te = (ep != ep.max()).nonzero().squeeze(-1), (ep == ep.max()).nonzero().squeeze(-1)
    m, s = X[tr].mean(0), X[tr].std(0).clamp(min=1e-6)
    X = (X - m) / s
    Yn = Y / torch.tensor([YAW_MAX, PITCH_MAX], device=device)
    net = nn.Sequential(nn.Linear(X.shape[1], 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 2)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        b = tr[torch.randint(len(tr), (4096,), device=device)]
        loss = (net(X[b]) - Yn[b]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    with torch.no_grad():
        return errors(net(X[te]), Y[te], True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=3, help="the last one is the test map")
    ap.add_argument("--per-side", type=int, default=256)
    ap.add_argument("--every", type=int, default=4, help="rows every N control steps")
    ap.add_argument("--steps", type=int, default=3000, help="probe / CNN fitting steps")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--views", default="eye,top")
    ap.add_argument("--eye-sizes", default="448x224", help="first-person picture sizes WxH, comma-separated")
    ap.add_argument("--dino-probes", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--own-probes", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dino", default="dinov2_vits14")
    ap.add_argument("--examples", default="runs/diag_vision.png", help="example pictures: <stem>_<view>_<i>.png")
    ap.add_argument("--seed", type=int, default=20_000)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    ck, a, pkw = load(args.ckpt, args.per_side, "kill_at", device)
    env, _ = make_env(a, args.seed)
    Policy = {"fusion": FusionPolicy, "ego": EgoPolicy, "blind_mlp": BlindMlpPolicy}[a.arch]
    policy = Policy(env.layout["unit_types"], **pkw).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    cargs = SimpleNamespace(episodes=args.episodes, seed=args.seed, every=args.every)
    _, _, _, data, Y, ep = collect(policy, env, a, cargs, device, amp=True, keep_raw=True)
    n_te = int((ep == ep.max()).sum())
    print(f"{args.ckpt} (iteration {ck['iter']}) | KILL_AT, {args.per_side} agents | {len(Y) - n_te} fit rows, "
          f"{n_te} test rows (an unseen map) | target in sight and inside the aim range", flush=True)
    if args.own_probes:
        print("policy's own features (reference, MLP probe):")
        for name, label in (("x", "fusion output (GRU input)"), ("h", "GRU state")):
            show(label, *feature_probe(data[name], Y, ep, device, 4000))
    del policy
    torch.cuda.empty_cache()
    dino = None
    if args.dino_probes:
        dino = torch.hub.load("facebookresearch/dinov2", args.dino, verbose=False).to(device).eval()
        for p in dino.parameters():
            p.requires_grad_(False)
    for view in args.views.split(","):
        sizes = [tuple(int(v) for v in z.split("x")) for z in args.eye_sizes.split(",")] if view == "eye" else [None]
        for size in sizes:
            what = f"first-person 120 x 60 deg, {size[0]} x {size[1]} px" if view == "eye" else "top-down view cone"
            print(f"view '{view}' ({what}):", flush=True)
            run_view(view, data, Y, ep, device, dino, args, size)


if __name__ == "__main__":
    main()
