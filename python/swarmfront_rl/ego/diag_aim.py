"""Diagnostic C (KILL_AT aiming, 2026-11-28): is slow aiming a representation limit or an RL-signal limit?

Runs a checkpoint on new maps, every agent a KILL_AT, sampled actions as in training, and reports:

1. The policy's own aim at the moment it chooses arm = aim with its target in sight: the angle between the commanded
   direction (mean, and the sampled one actually sent) and the target, by distance, plus the aim noise (std).
2. Probes on the frozen network: a fresh aim head fitted (supervised) from the fusion output (GRU input) or the GRU
   state to the target's direction (body frame), tested on a map it was not fitted on. Linear and 2-layer MLP.
   A sanity probe from the raw target token shows what the probe itself can reach.
   If the probes stay well above ~1 deg, the features do not carry the direction precisely enough (representation);
   if they get under it while the policy does not, the bottleneck is the RL signal / noise.
Both with bf16 encoders (training default) and fp32.

    PYTHONPATH=python .venv/bin/python -m swarmfront_rl.ego.diag_aim --ckpt runs/mix3/latest.pt
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from torch import nn

from .actions import ARM_AIM
from .eval_tasks import load
from .fusion import BlindMlpPolicy, FusionPolicy
from .obs import VERBS, CropGeometry, build, critic_maps, crop_maps, static_tensor, to_torch
from .policy import EgoPolicy
from .shaping import MUZZLE_BELOW_EYE, TORSO
from .train import make_env, pick_device

YAW_MAX, PITCH_MAX = 1.0472, 0.2618          # rad: the aim command's range (body frame)
DEG = 57.2958


def target_dir(ob: dict):
    """Per row: the KILL_AT target's direction from the muzzle in the body frame (yaw, pitch, rad), its distance (m),
    whether it is in sight, and the target token's raw features."""
    e, me = ob["ent"], ob["self"]
    sel = (ob["ent_target"] > 0.5) & ob["ent_mask"]
    fx, fy, dist, dz = e[..., 0] * 40.0, e[..., 1] * 40.0, e[..., 2] * 40.0, e[..., 3] * 3.0
    torso = e[..., 6] * TORSO[0] + e[..., 7] * TORSO[1] + e[..., 8] * TORSO[2]
    tz = dz + torso - (me[:, 0:1] * 1.5 - MUZZLE_BELOW_EYE)
    s = sel.float()
    pick = lambda v: (v * s).sum(-1)                                   # noqa: E731 (at most one flagged token)
    x, y, z = pick(fx), pick(fy), pick(tz)
    tok = (e * s[..., None]).sum(1)
    return torch.atan2(y, x), torch.atan2(z, torch.hypot(x, y)), pick(dist), sel.any(-1), tok


def ang(yaw_a, pitch_a, yaw_b, pitch_b):
    """Angle (rad) between two directions given as yaw / pitch."""
    va = torch.stack([torch.cos(pitch_a) * torch.cos(yaw_a), torch.cos(pitch_a) * torch.sin(yaw_a), torch.sin(pitch_a)], -1)
    vb = torch.stack([torch.cos(pitch_b) * torch.cos(yaw_b), torch.cos(pitch_b) * torch.sin(yaw_b), torch.sin(pitch_b)], -1)
    return torch.acos((va * vb).sum(-1).clamp(-1.0, 1.0))


def collect(policy, env, a, args, device, amp: bool, keep_raw: bool = False):
    """keep_raw: also keep the probe rows' seen-unit tokens and map crop (to render views from, diag_vision)."""
    policy.amp = amp
    L = env.layout
    S, R = L["slots"], 2 * L["slots"]
    wh, geo = (L["world_w"], L["world_h"]), CropGeometry()
    kill_v = VERBS.index("kill_at")
    feats = {"x": [], "h": [], "tok": [], "self": []}
    raw = {"ent": [], "ent_mask": [], "ent_target": [], "crop": []}
    tgt, ep_id = [], []
    dec = {k: [] for k in ("mu_err", "smp_err", "std_yaw", "dist", "in_range", "mu_yaw_err", "mu_pitch_err")}
    n_dec_all = n_dec_seen = 0
    for ep in range(args.episodes):
        env.reset(args.seed + ep)
        static = static_tensor(env, device)
        h = policy.initial_state(R, device)
        done = torch.zeros(R, dtype=torch.bool, device=device)
        step = 0
        while True:
            ob = build(to_torch(env.obs, device))
            h = h * (~done).float()[:, None]
            idx = ob["agent"].nonzero().squeeze(-1)
            sub = {k: v[idx] for k, v in ob.items() if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == R}
            with torch.no_grad():
                priv = critic_maps(static, ob["pose"], ob["self"], ob["agent"], idx, wh) if a.critic == "priv" else None
                crops = crop_maps(static, sub["pose"], wh, geo)
                x = policy.encode_amp(sub, crops)
                hn = policy.gru(x, h[idx])
                h = h.clone()
                h[idx] = hn                                                    # carry the memory forward
                mu, std, logits, _ = policy.heads(hn, priv, sub)
                logits = policy.adjust_logits(logits, sub)
                cont, disc, _ = policy.actions.sample(mu, std, logits, sub, greedy=False)
            yaw_t, pitch_t, dist, seen, tok = target_dir(sub)
            ka = (sub["task_verb"] == kill_v) & seen
            # 1. aim decisions (every step): arm = aim chosen now (not inside a commitment)
            d = (disc[:, 0] == ARM_AIM) & ~(sub["arm"][:, 0] > 0.5)
            n_dec_all += int((d & (sub["task_verb"] == kill_v)).sum())
            d = d & ka
            n_dec_seen += int(d.sum())
            if d.any():
                cy = lambda c: c.clamp(-1, 1) * YAW_MAX                           # noqa: E731
                cp = lambda c: c.clamp(-1, 1) * PITCH_MAX                         # noqa: E731
                dec["mu_err"].append(ang(cy(mu[d, 3]), cp(mu[d, 4]), yaw_t[d], pitch_t[d]).cpu())
                dec["smp_err"].append(ang(cy(cont[d, 3]), cp(cont[d, 4]), yaw_t[d], pitch_t[d]).cpu())
                dec["std_yaw"].append((std[d, 3] * YAW_MAX).cpu())
                dec["mu_yaw_err"].append((cy(mu[d, 3]) - yaw_t[d]).abs().cpu())
                dec["mu_pitch_err"].append((cp(mu[d, 4]) - pitch_t[d]).abs().cpu())
                dec["dist"].append(dist[d].cpu())
                dec["in_range"].append(((yaw_t[d].abs() < YAW_MAX) & (pitch_t[d].abs() < PITCH_MAX)).cpu())
            # 2. probe data (every few steps): KILL_AT agents with the target in sight and within the aim range
            r = ka & (yaw_t.abs() < YAW_MAX) & (pitch_t.abs() < PITCH_MAX)
            if step % args.every == 0 and r.any():
                feats["x"].append(x[r].float().cpu())
                feats["h"].append(hn[r].float().cpu())
                feats["tok"].append(tok[r].cpu())
                feats["self"].append(sub["self"][r].cpu())
                tgt.append(torch.stack([yaw_t[r], pitch_t[r]], -1).cpu())
                ep_id.append(torch.full((int(r.sum()),), ep))
                if keep_raw:
                    raw["ent"].append(sub["ent"][r].cpu())
                    raw["ent_mask"].append(sub["ent_mask"][r].cpu())
                    raw["ent_target"].append(sub["ent_target"][r].cpu())
                    raw["crop"].append(crops[r].half().cpu())
            cf = torch.zeros(R, cont.shape[1], device=device)
            dfull = torch.zeros(R, disc.shape[1], device=device, dtype=disc.dtype)
            cf[idx], dfull[idx] = cont, disc
            info = env.step(np.ascontiguousarray(cf.clamp(-1, 1).cpu().numpy().reshape(2, S, 5)),
                            np.ascontiguousarray(policy.actions.to_env(dfull, ob).cpu().numpy().reshape(2, S, 3)
                                                 .astype(np.int32)))
            done = torch.from_numpy(np.array(env.done).reshape(R).astype(bool)).to(device)
            step += 1
            if info["episode_over"]:
                break
    dec = {k: torch.cat(v) if v else torch.zeros(0) for k, v in dec.items()}
    data = {k: torch.cat(v) for k, v in feats.items()}
    data["self_raw"] = data["self"]
    data["tok+self"] = torch.cat([data.pop("tok"), data.pop("self")], -1)
    if keep_raw:
        data.update({k: torch.cat(v) for k, v in raw.items()})
    return dec, n_dec_all, n_dec_seen, data, torch.cat(tgt), torch.cat(ep_id)


def summarise(errs: torch.Tensor) -> str:
    e = errs * DEG
    if e.numel() == 0:
        return "none"
    q = torch.quantile(e, torch.tensor([0.25, 0.5, 0.9]))
    return (f"median {q[1]:.2f} deg (25% {q[0]:.2f}, 90% {q[2]:.2f}), under 1 deg {float((e < 1).float().mean()):.1%}, "
            f"under 2 deg {float((e < 2).float().mean()):.1%}")


def probe(X, Y, ep, device, kind: str, steps: int, seed: int = 0) -> torch.Tensor:
    """Fit on all episodes but the last, return the angular errors (rad) on the last."""
    torch.manual_seed(seed)
    X, Y, ep = X.to(device), Y.to(device), ep.to(device)
    tr, te = ep != ep.max(), ep == ep.max()
    m, s = X[tr].mean(0), X[tr].std(0).clamp(min=1e-6)
    X = (X - m) / s
    ys = torch.tensor([YAW_MAX, PITCH_MAX], device=device)
    Yn = Y / ys
    if kind == "linear":
        A = torch.cat([X, torch.ones_like(X[:, :1])], -1)
        lam = 1e-3 * A.shape[0]
        W = torch.linalg.solve(A[tr].T @ A[tr] + lam * torch.eye(A.shape[1], device=device), A[tr].T @ Yn[tr])
        P = A[te] @ W
    else:
        net = nn.Sequential(nn.Linear(X.shape[1], 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                            nn.Linear(512, 2)).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        itr = tr.nonzero().squeeze(-1)
        for _ in range(steps):
            b = itr[torch.randint(len(itr), (4096,), device=device)]
            loss = (net(X[b]) - Yn[b]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            P = net(X[te])
    P = P * ys
    return ang(P[:, 0], P[:, 1], Y[te, 0], Y[te, 1]).cpu()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=3, help="the last one is the probes' test map")
    ap.add_argument("--per-side", type=int, default=512)
    ap.add_argument("--every", type=int, default=3, help="probe data every N control steps")
    ap.add_argument("--probe-steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20_000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--probes", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--amp-modes", default="bf16,fp32")
    args = ap.parse_args()

    device = pick_device(args.device)
    ck, a, pkw = load(args.ckpt, args.per_side, "kill_at", device)
    env, _ = make_env(a, args.seed)
    Policy = {"fusion": FusionPolicy, "ego": EgoPolicy, "blind_mlp": BlindMlpPolicy}[a.arch]
    policy = Policy(env.layout["unit_types"], **pkw).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    print(f"{args.ckpt} (iteration {ck['iter']}) | KILL_AT only | {args.per_side} agents, {a.dummies} dummies | "
          f"{args.episodes} maps (seed {args.seed}+), sampled actions", flush=True)
    for amp in [m == "bf16" for m in args.amp_modes.split(",")]:
        dec, n_all, n_seen, data, Y, ep = collect(policy, env, a, args, device, amp)
        print(f"\n=== encoders {'bf16' if amp else 'fp32'} ===")
        print(f"1. aim decisions by KILL_AT agents: {n_all}; with the target in sight: {n_seen} "
              f"({n_seen / max(1, n_all):.0%}); of those inside the aim range (+-60 deg yaw, +-15 pitch): "
              f"{float(dec['in_range'].float().mean()) if n_seen else 0:.0%}")
        print(f"   commanded (mean) vs target: {summarise(dec['mu_err'])}")
        print(f"   sent (sampled)   vs target: {summarise(dec['smp_err'])}")
        if n_seen:
            ir = dec["in_range"]
            print(f"   target inside the aim range: commanded {summarise(dec['mu_err'][ir])}")
            print(f"   target outside (needs a turn first): commanded {summarise(dec['mu_err'][~ir])}")
            print(f"   in range, yaw only:   commanded {summarise(dec['mu_yaw_err'][ir])}")
            print(f"   in range, pitch only: commanded {summarise(dec['mu_pitch_err'][ir])}")
        if n_seen:
            print(f"   aim yaw noise (std): median {float(dec['std_yaw'].median()) * DEG:.2f} deg")
            for lo, hi in ((0, 15), (15, 25), (25, 34), (34, 99)):
                b = (dec["dist"] >= lo) & (dec["dist"] < hi)
                half = math.degrees(math.atan(0.5 / ((lo + min(hi, 45)) / 2)))
                print(f"   {lo:2d}-{hi:2d} m (n {int((b & dec['in_range']).sum()):5d}, target half-width ~{half:.1f} deg): "
                      f"commanded {summarise(dec['mu_err'][b & dec['in_range']])} (in range)")
        if not args.probes:
            continue
        n_te = int((ep == ep.max()).sum())
        print(f"2. probes: {len(Y) - n_te} fit rows, {n_te} test rows (an unseen map); target direction, body frame")
        for name in ("tok+self", "x", "h"):
            for kind in ("linear", "mlp"):
                if name == "tok+self" and kind == "linear":
                    continue
                err = probe(data[name], Y, ep, device, kind, args.probe_steps)
                label = {"tok+self": "raw target token + body (sanity)", "x": "fusion output (GRU input)",
                         "h": "GRU state (heads' input)"}[name]
                print(f"   {label:34s} {kind:6s}: {summarise(err)}", flush=True)


if __name__ == "__main__":
    main()
