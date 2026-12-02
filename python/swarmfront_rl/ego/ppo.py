"""Recurrent PPO for ego-centric body control (docs/01_milestones/03_EMBODIED_AGENTS.md E3).

A rollout is T control steps of one BodyEnv, both sides, stored per row (row = side * S + slot). Every row is an
ordinary per-agent trajectory with its own reward (ADR 0013). The GRU state of a row is kept while the row stays a
live agent and zeroed otherwise (death, episode reset), so a minibatch of rows replays the whole T-step sequence
from the stored start state h0 with the same resets.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import math

import torch

from .obs import MAP_C, UNIT_C, CRITIC_GEO, CropGeometry, critic_maps, crop_maps
from .policy import ActorCritic

OB_KEYS = ("self", "ent", "ent_type", "ent_mask", "pose", "mode", "arm")
TASK_KEYS = ("task_verb", "task", "embod", "self_rel", "type", "ent_target")   # task / embodiment streams (FusionPolicy, ADR 0015)


def ob_keys(ob: dict) -> tuple:
    """The observation entries a rollout stores: the perception and body ones, plus task and embodiment if built."""
    return OB_KEYS + tuple(k for k in TASK_KEYS if k in ob)


@dataclass
class PPOConfig:
    gamma: float = 0.99          # per control step (0.1 s): ~10 s horizon
    lam: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    ent_coef_cont: float = 0.001
    ent_coef_disc: float = 0.01
    ent_coef_body: float | None = None   # body_arm / crosshair body choice; None = ent_coef_disc (M3 E6, user 2026-11-29)
    lr: float = 3e-4
    epochs: int = 3
    minibatch_rows: int = 96
    max_grad_norm: float = 0.5


@dataclass
class Rollout:
    h0: torch.Tensor                                   # [R, H] GRU state before step 0 (after resets)
    statics: list = field(default_factory=list)        # map tensors used in this rollout
    ob: dict = field(default_factory=dict)              # key -> [T] tensors (ob_keys of the first step)
    static_id: list = field(default_factory=list)      # [T] index into statics
    valid: list = field(default_factory=list)          # [T][R] bool: row is a live agent at step t
    cont: list = field(default_factory=list)
    disc: list = field(default_factory=list)
    logp: list = field(default_factory=list)
    value: list = field(default_factory=list)
    reward: list = field(default_factory=list)
    done: list = field(default_factory=list)
    decision: list = field(default_factory=list)       # [T][R] bool: a head counted (False: a committed step)
    scripted: list = field(default_factory=list)       # [T][R] bool: the aim guide chose the action (guide.py)
    belief: list = field(default_factory=list)         # [T][R, 40, 40] uint8 packed belief targets (belief.py; px7)
    extra: dict = field(default_factory=dict)          # key -> [T][R, ...]: belief-token targets, teacher labels (px8)
    # unit-slot labels are made in the replay from the replayed slots (px9): the label state at the rollout start
    # (MapTargets last_ent / last_xy / assign) and per step the entity rows [E, 13], sight lists [R, K], step count
    slot0: dict = field(default_factory=dict)
    slot_steps: list = field(default_factory=list)

    def add(self, ob: dict, static_id: int, cont, disc, logp, value, reward, done, decision=None,
            scripted=None) -> None:
        for k in ob_keys(ob):
            self.ob.setdefault(k, []).append(ob[k])
        self.static_id.append(static_id)
        self.valid.append(ob["agent"])
        self.cont.append(cont)
        self.disc.append(disc)
        self.logp.append(logp)
        self.value.append(value)
        self.reward.append(reward)
        self.done.append(done)
        self.decision.append(torch.ones_like(done) if decision is None else decision)
        self.scripted.append(torch.zeros_like(done) if scripted is None else scripted)

    def stacked(self) -> dict:
        out = {k: torch.stack(v) for k, v in self.ob.items()}
        for k in ("valid", "cont", "disc", "logp", "value", "reward", "done", "decision", "scripted"):
            out[k] = torch.stack(getattr(self, k))
        if self.belief:
            out["belief"] = torch.stack(self.belief)
        for k, v in self.extra.items():
            out[k] = torch.stack(v)
        return out


def compute_gae(reward, done, value, valid, last_value, gamma, lam, decision=None):
    """[T, R] tensors (done/valid bool), last_value [R] -> advantages, returns. Zero where not an agent.

    decision [T, R] bool (optional): False on committed steps (no head counted). The trace is not decayed into such a
    step (lambda = 1), so the decision that started a commitment gets the whole commitment's outcome, as one step of a
    semi-MDP would; discounting still follows time (gamma per control step)."""
    T = reward.shape[0]
    adv = torch.zeros_like(reward)
    last = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        next_v = last_value if t == T - 1 else value[t + 1]
        nonterminal = (~done[t]).float()
        delta = reward[t] + gamma * next_v * nonterminal - value[t]
        lam_t = lam if decision is None or t == T - 1 else torch.where(decision[t + 1], lam, 1.0)
        last = (delta + gamma * lam_t * nonterminal * last) * valid[t].float()
        adv[t] = last
    return adv, adv + value


def keep_mask(valid: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
    """[T, R] -> [T, R] float: keep the GRU state into step t (row was a live agent at t-1 and didn't end)."""
    keep = torch.zeros_like(valid, dtype=torch.float32)
    keep[1:] = (valid[:-1] & ~done[:-1]).float()
    keep[0] = 1.0  # h0 is stored after its resets
    return keep


def evaluate_rows(policy: ActorCritic, d: dict, rows: torch.Tensor, h0: torch.Tensor, statics: list,
                  world_wh, geo: CropGeometry, heads: bool = False, disc_w=None, aux: bool = False,
                  belief: bool = False):
    """Replay T steps for `rows`. Returns per [T, n] tensors: logp, value, entropy (cont, disc); with heads, also
    (mu, logits, masks) flat over [T * n] (the imitation loss of guided steps); with aux, also the point-at-target
    side task's (prediction, labels) flat over [T * n] (guide.aim_labels); with belief, also the decoded map, its
    terrain targets and the packed seen / enemy targets flat over [T * n] (belief.py). disc_w: weight per discrete head
    in the discrete entropy (default 1 each)."""
    T = d["valid"].shape[0]
    n = rows.numel()
    ob = {k: d[k][:, rows].reshape(T * n, *d[k].shape[2:]) for k in OB_KEYS + TASK_KEYS if k in d}
    sid = torch.tensor(d["static_id"], device=rows.device).repeat_interleave(n)
    minimap = not getattr(policy, "view", False) or policy.minimap
    if minimap:
        crops = crops_m = torch.empty(T * n, MAP_C, geo.rows, geo.cols, device=rows.device)
        for i, st in enumerate(statics):
            sel = (sid == i).nonzero().squeeze(-1)
            if sel.numel():
                crops[sel] = crop_maps(st, ob["pose"][sel], world_wh, geo)
    if getattr(policy, "view", False):                     # first-person policy: re-render the views, add minimap units
        from .render import N_CH, ViewConfig
        from .view import minimap_units, render_view
        vc = ViewConfig()
        view = torch.empty(T * n, N_CH, vc.height, vc.width, dtype=torch.bfloat16, device=rows.device)
        for i, st in enumerate(statics):
            sel = (sid == i).nonzero().squeeze(-1)
            if sel.numel():
                view[sel] = render_view(st, {k: v[sel] for k, v in ob.items()}, world_wh, vc)
        crops = {"view": view}
        if minimap:
            mu = torch.stack([minimap_units(d["pose"][t], d["valid"][t], rows,
                                            {"ent": d["ent"][t, rows], "ent_mask": d["ent_mask"][t, rows]}, geo)
                              for t in range(T)]).reshape(T * n, -1, geo.rows, geo.cols)
            crops["map"] = torch.cat([crops_m, mu], 1)
    keep = keep_mask(d["valid"][:, rows], d["done"][:, rows])
    if hasattr(policy, "replay"):                          # belief tokens (px8): the belief without gradient (it is
        states, fr = policy.replay(ob, view, mates_of(d, rows), keep, h0[rows], T, n, grad=False)   # trained by
        hs = policy.readout(ob, view, states, fr)          # belief_update), the policy features with gradient
    else:
        x = policy.encode_amp(ob, crops).reshape(T, n, -1)
        h = h0[rows]
        outs = []
        for t in range(T):
            h = policy.gru(x[t], h * keep[t, :, None])
            outs.append(h)
        hs = torch.stack(outs).reshape(T * n, -1)
    priv = None
    if policy.critic == "priv":                                       # all-round map + all units, per step
        cg = CRITIC_GEO
        priv = torch.empty(T, n, MAP_C + UNIT_C, cg.rows, cg.cols, device=rows.device)
        for t in range(T):
            priv[t] = critic_maps(statics[d["static_id"][t]], d["pose"][t], d["self"][t], d["valid"][t], rows,
                                  world_wh, cg)
        priv = priv.reshape(T * n, *priv.shape[2:])
    mu, std, logits, v = policy.heads(hs, priv, ob)
    logits = policy.adjust_logits(logits, ob)                          # current-mode bonus (body_arm)
    cont = d["cont"][:, rows].reshape(T * n, -1)
    disc = d["disc"][:, rows].reshape(T * n, -1)
    masks = policy.actions.masks(ob, disc)                            # recomputed from the stored obs and actions
    lp = policy.log_prob(mu, std, logits, cont, disc, masks)
    ent_c, ent_d = policy.entropy(std, logits, masks, disc_w)
    shape = (T, n)
    out = lp.reshape(shape), v.reshape(shape), ent_c.reshape(shape), ent_d.reshape(shape)
    if heads:
        out = out + ((mu, logits, masks, std),)
    if aux:
        from .guide import aim_labels
        out = out + ((policy.aim_aux(hs), aim_labels(ob)),)
    if belief:
        from .belief import terrain_targets
        terr = torch.empty(T * n, CRITIC_GEO.rows, CRITIC_GEO.cols, dtype=torch.long, device=rows.device)
        for i, st in enumerate(statics):
            sel = (sid == i).nonzero().squeeze(-1)
            if sel.numel():
                terr[sel] = terrain_targets(st, ob["pose"][sel], world_wh)
        with policy._autocast(hs):
            pred = policy.belief_dec(hs)
        out = out + ((pred.float(), terr, d["belief"][:, rows].reshape(T * n, *d["belief"].shape[2:])),)
    return out


def mates_of(d: dict, rows: torch.Tensor) -> list:
    """Per step, the queried rows' nearest teammates (belief_policy.nearest_mates) from the stored rows of the step."""
    from .belief_policy import nearest_mates
    return [nearest_mates(d["pose"][t], d["valid"][t], d["self"][t], rows) for t in range(d["valid"].shape[0])]


def render_rows(d: dict, rows: torch.Tensor, statics: list, world_wh) -> tuple[dict, torch.Tensor]:
    """Flat [T * n] observation rows and their re-rendered views."""
    from .render import N_CH, ViewConfig
    from .view import render_view
    T, n = d["valid"].shape[0], rows.numel()
    ob = {k: d[k][:, rows].reshape(T * n, *d[k].shape[2:]) for k in OB_KEYS + TASK_KEYS if k in d}
    sid = torch.tensor(d["static_id"], device=rows.device).repeat_interleave(n)
    vc = ViewConfig()
    view = torch.empty(T * n, N_CH, vc.height, vc.width, dtype=torch.bfloat16, device=rows.device)
    for i, st in enumerate(statics):
        sel = (sid == i).nonzero().squeeze(-1)
        if sel.numel():
            view[sel] = render_view(st, {k: v[sel] for k, v in ob.items()}, world_wh, vc)
    return ob, view


@torch.no_grad()
def slot_labels(policy, pred, states, ob, d, rows, keep, slot0: dict, slot_steps: list) -> torch.Tensor:
    """Unit-slot labels for the replayed rows, made step by step from the replayed slots (pred [T * n, K, SLOT_F]) so
    they follow the model's current births (made in the rollout they pointed at other slots once the belief's weights
    had moved: 10 m label errors, 2026-12-02). -> [T * n, K, SLOT_T]."""
    from .belief_map import SLOT_T, MapTargets
    from .belief_policy import TAIL
    T, n = keep.shape
    K = pred.shape[1]
    mt = MapTargets(n, slot0["last_ent"].shape[1], rows.device, slots=K)
    mt.last_ent, mt.last_xy, mt.assign = (slot0["last_ent"][rows].clone(), slot0["last_xy"][rows].clone(),
                                          slot0["assign"][rows].clone())
    R = d["valid"].shape[1]
    side = rows >= R // 2
    out = torch.zeros(T * n, K, SLOT_T, device=rows.device)
    loc = torch.arange(n, device=rows.device)
    for t in range(T):
        reset = keep[t] < 0.5
        if bool(reset.any()):
            mt.reset_rows(loc[reset])
        ents, sight, tn = slot_steps[t]
        v = d["valid"][t, rows]
        if not bool(v.any()):
            continue
        li = loc[v]
        mt.see(li, sight[rows], tn, ents)
        sl = slice(t * n, (t + 1) * n)
        frame = states[sl][li, -TAIL:-TAIL + 3]
        out[sl][li] = mt.slot_targets(li, frame, pred[sl][li], ents, side[li], ob["pose"][sl][li, :2], tn)
    return out


def belief_update(policy, opt, d: dict, h0: torch.Tensor, statics: list, world_wh, rows_all: torch.Tensor,
                  chunk: int = 16, frac: float = 1.0, max_grad_norm: float = 1.0, slot0: dict | None = None,
                  slot_steps: list | None = None) -> dict:
    """The belief's own update (px8; user decision 2026-12-01): replay `frac` of the rows, `chunk` rows at a time,
    through the belief with gradient, decode every step and fit the map targets (belief_map.map_loss). Only the
    belief's parameters change (opt holds them). -> mean loss parts and readout counts."""
    from .belief_map import map_counts, map_loss, unit_counts
    T = d["valid"].shape[0]
    perm = rows_all[torch.randperm(rows_all.numel(), device=rows_all.device)]
    perm = perm[:max(chunk, int(round(perm.numel() * frac)))]
    sums: dict = {}
    n_up = 0
    for s in range(0, perm.numel(), chunk):
        rows = perm[s:s + chunk]
        n = rows.numel()
        ob, view = render_rows(d, rows, statics, world_wh)
        keep = keep_mask(d["valid"][:, rows], d["done"][:, rows])
        states, _ = policy.replay(ob, view, mates_of(d, rows), keep, h0[rows], T, n, grad=True)
        with policy._autocast(states):
            pred = policy.bel.decode(policy.tokens_of(states))
        valid = d["valid"][:, rows].reshape(-1).float()
        loss = 0.0
        for g in ("fine", "coarse"):
            a, b = d[f"{g}_a"][:, rows].reshape(T * n, *d[f"{g}_a"].shape[2:]), \
                d[f"{g}_b"][:, rows].reshape(T * n, *d[f"{g}_b"].shape[2:])
            vel = d["fine_v"][:, rows].reshape(T * n, *d["fine_v"].shape[2:]) if g == "fine" else None
            off = d["fine_o"][:, rows].reshape(T * n, *d["fine_o"].shape[2:]) if g == "fine" and "fine_o" in d else None
            lg, parts = map_loss(pred[g].float(), a, b, ob["task_verb"], g, vel, valid > 0, off)
            loss = loss + lg
            for k, v in parts.items():
                sums[f"belief_{g}_{k}"] = sums.get(f"belief_{g}_{k}", 0.0) + float(v.detach())
            m = valid > 0
            for k, v in map_counts(pred[g].detach()[m], a[m], b[m], ob["task_verb"][m], g).items():
                sums["n_" + k] = sums.get("n_" + k, 0.0) + v
            if g == "fine":
                for k, v in unit_counts(pred[g].detach().float()[m], a[m], b[m], vel[m],
                                        off[m] if off is not None else None).items():
                    sums["u_" + k] = sums.get("u_" + k, 0.0) + v
        if slot_steps and getattr(policy, "n_slots", 0):              # unit slots (px9)
            from .belief_map import slot_counts, slot_loss
            sp = policy.slots_of(states)[1]
            st_ = slot_labels(policy, sp.detach(), states, ob, d, rows, keep, slot0, slot_steps)
            ls, parts = slot_loss(sp.float(), st_, valid > 0)
            loss = loss + ls
            for k, v in parts.items():
                sums[f"belief_slot_{k}"] = sums.get(f"belief_slot_{k}", 0.0) + float(v.detach())
            for k, v in slot_counts(sp.detach().float(), st_, valid > 0).items():
                sums["s_" + k] = sums.get("s_" + k, 0.0) + v
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g_ in opt.param_groups for p in g_["params"]], max_grad_norm)
        opt.step()
        n_up += 1
    out = {k: v / max(1, n_up) for k, v in sums.items() if not k.startswith(("n_", "u_", "s_"))}
    return out, {k[2:]: v for k, v in sums.items() if k.startswith(("n_", "u_", "s_"))}


def distill_kl(policy, mu, std, logits, masks, t_mu, t_std, t_logits) -> torch.Tensor:
    """[N] KL(teacher || student) over the heads that count on each step (Gaussian per continuous head; categorical
    per discrete head over the distribution actually sampled: allowed options, entropy floor). Teacher labels are its
    means, noise levels and (mode-bonus adjusted) logits."""
    fc, fd, allowed = policy._masks(masks, logits)
    kl = ((torch.log(std / t_std) + (t_std ** 2 + (t_mu - mu) ** 2) / (2 * std ** 2) - 0.5) * fc).sum(-1)
    off = 0
    for i, lg in enumerate(logits):
        k = lg.shape[-1]
        tl = t_logits[:, off:off + k]
        off += k
        ls = torch.log_softmax(policy.actions.dist_logits(lg, allowed[i]), -1)
        lt = torch.log_softmax(policy.actions.dist_logits(tl, allowed[i]), -1)
        kl = kl + (lt.exp() * (lt - ls)).sum(-1) * fd[:, i]
    return kl


def imitation_loss(policy: ActorCritic, mu, logits, masks, cont, disc) -> torch.Tensor:
    """[T * n] per-step copy loss of the guide's actions (guide.py, B): cross-entropy on the arm and body choices
    (with the current-mode bonus, over the allowed options), squared error on the turn and look-pitch means. Only the
    heads that count on the step; the noise level is left to RL."""
    fc, fd, allowed = masks
    loss = torch.zeros(cont.shape[0], device=cont.device)
    for i, lg in enumerate(logits):
        if allowed[i] is not None:
            lg = lg.masked_fill(~allowed[i].bool(), -1e9)
        loss = loss + torch.nn.functional.cross_entropy(lg, disc[:, i].long(), reduction="none") * fd[:, i]
    for j in (2, 4):                                                  # turn, look pitch (crosshair actions)
        loss = loss + (mu[:, j] - cont[:, j]) ** 2 * fc[:, j]
    return loss


def ppo_update(policy: ActorCritic, opt, ro: Rollout, last_value: torch.Tensor, cfg: PPOConfig, world_wh,
               geo: CropGeometry, bc_coef: float = 0.0, imitate_all: bool = False, trigger_w: float = 1.0,
               aux_coef: float = 0.0, belief_coef: float = 0.0, pg_coef: float = 1.0, distill_coef: float = 0.0,
               belief_opt=None, belief_frac: float = 1.0, distill_sights: float = 0.0) -> dict:
    """bc_coef: weight of the copy loss on guided steps that led to a hit (guide.py, B), per imitated step relative
    to one PPO step. Guided steps never enter the PPO policy loss; GAE runs through them with lambda = 1 (A).
    aux_coef: weight of the point-at-target side task (guide.aim_aux_loss), per live step (px6).
    belief_coef: weight of the decodable-belief loss (belief.belief_loss: terrain over the cells seen this episode +
    remembered enemies, each per cell, averaged over cells; px7).
    pg_coef: 0 = no policy-gradient or entropy loss (pre-training: a teacher acted). distill_coef: weight of the KL to the
    teacher's stored action distributions (d["t_mu"], d["t_std"], d["t_logits"]), per live step (px8). belief_opt: the
    belief-token policy's belief optimiser; after the PPO epochs, one belief_update pass over belief_frac of the rows."""
    from .belief import belief_loss, belief_readout
    from .guide import AIM_SCALE, aim_aux_loss, imitate_mask
    d = ro.stacked()
    d["static_id"] = ro.static_id
    sc = d["scripted"] & d["valid"]
    adv, ret = compute_gae(d["reward"], d["done"], d["value"], d["valid"], last_value, cfg.gamma, cfg.lam,
                           d["decision"] & ~sc)
    vm = d["valid"].float()
    pm = (d["valid"] & d["decision"] & ~sc).float()          # the policy loss counts the policy's own decisions only
    if bc_coef > 0 and bool(sc.any()):
        im = (sc if imitate_all else imitate_mask(sc, d["reward"], d["valid"])).float()
        if trigger_w != 1.0:                                  # the guide's trigger steps weigh more in the copy loss
            from .actions import ARM_TRIGGER
            im = im * torch.where(d["disc"][..., 0] == ARM_TRIGGER, trigger_w, 1.0)
    else:
        im = torch.zeros_like(sc, dtype=torch.float32)
    nv = vm.sum().clamp(min=1.0)
    npm = pm.sum().clamp(min=1.0)
    mean = (adv * pm).sum() / npm
    std = (((adv - mean) ** 2 * pm).sum() / npm).sqrt().clamp(min=1e-6)
    adv_n = (adv - mean) / std
    rows_all = d["valid"].any(0).nonzero().squeeze(-1)          # rows that were agents at some step
    disc_w = None                                               # the body choice's own entropy coefficient
    if cfg.ent_coef_body is not None and policy.actions.name in ("body_arm", "crosshair"):
        disc_w = (1.0, cfg.ent_coef_body / cfg.ent_coef_disc)    # heads: arm, body
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy_cont": 0.0, "entropy_disc": 0.0, "approx_kl": 0.0,
             "clip_frac": 0.0, "bc_loss": 0.0}
    use_aux = aux_coef > 0 and getattr(policy, "aim_aux", None) is not None
    if use_aux:
        stats.update(aux_loss=0.0, aux_yaw_err_deg=0.0, aux_side_near=0.0, aux_on_acc=0.0)
    use_distill = (distill_coef > 0 or distill_sights > 0) and "t_mu" in d
    if use_distill:
        stats["distill_kl"] = 0.0
    use_belief = belief_coef > 0 and getattr(policy, "belief_dec", None) is not None and "belief" in d
    bel_stats: dict = {}
    if use_belief:
        stats.update(belief_class_loss=0.0, belief_enemy_loss=0.0)
    n_bc = 0
    n_up = 0
    for _ in range(cfg.epochs):
        perm = rows_all[torch.randperm(rows_all.numel(), device=rows_all.device)]
        for s in range(0, perm.numel(), cfg.minibatch_rows):
            rows = perm[s:s + cfg.minibatch_rows]
            mi = im[:, rows]
            use_bc = bool(mi.any())
            res = evaluate_rows(policy, d, rows, ro.h0, ro.statics, world_wh, geo, heads=use_bc or use_distill,
                                disc_w=disc_w, aux=use_aux, belief=use_belief)
            lp, v, ec, ed = res[:4]
            m = vm[:, rows]                                       # value: every live step
            n = m.sum().clamp(min=1.0)
            mp = pm[:, rows]                                      # policy, entropy: decision steps
            n_p = mp.sum().clamp(min=1.0)
            a = adv_n[:, rows]
            ratio = (lp - d["logp"][:, rows]).exp()
            pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
            policy_loss = (pg * mp).sum() / n_p
            value_loss = (((v - ret[:, rows]) ** 2) * m).sum() / n
            ent_c = (ec * mp).sum() / n_p
            ent_d = (ed * mp).sum() / n_p
            loss = (pg_coef * (policy_loss - cfg.ent_coef_cont * ent_c - cfg.ent_coef_disc * ent_d)
                    + cfg.value_coef * value_loss)
            if use_distill:
                mu, logits, masks, std_ = res[4]
                T_ = m.shape[0]
                tk = lambda k: d[k][:, rows].reshape(T_ * rows.numel(), -1)
                kl = distill_kl(policy, mu, std_, logits, masks, tk("t_mu"), tk("t_std"), tk("t_logits"))
                mf_ = m.reshape(-1)
                if distill_sights > 0 and "t_sights" in d:            # + a permanent KL with the sights up (px8b)
                    mf_ = mf_ * (distill_coef + distill_sights * tk("t_sights").squeeze(-1))
                else:
                    mf_ = mf_ * distill_coef
                loss = loss + (kl * mf_).sum() / n
                stats["distill_kl"] += float((kl.detach() * m.reshape(-1)).sum() / n)
                if "t_sights" in d:                                 # the KL on the steps with the sights up
                    su = tk("t_sights").squeeze(-1) * m.reshape(-1)
                    stats["distill_kl_sights"] = stats.get("distill_kl_sights", 0.0) + float(
                        (kl.detach() * su).sum() / su.sum().clamp(min=1.0))
            if use_bc:
                mu, logits, masks = res[4][:3]
                T_ = mi.shape[0]
                bc = imitation_loss(policy, mu, logits, masks, d["cont"][:, rows].reshape(T_ * rows.numel(), -1),
                                    d["disc"][:, rows].reshape(T_ * rows.numel(), -1)).reshape(T_, -1)
                loss = loss + bc_coef * (bc * mi).sum() / n_p
                stats["bc_loss"] += float((bc.detach() * mi).sum() / mi.sum())
                n_bc += 1
            if use_belief:
                bpred, terr, packed = res[-1]
                mf = m.reshape(-1)
                lc, le = belief_loss(bpred, terr, packed)
                cells = float(terr[0].numel())
                loss = loss + belief_coef * ((lc + le) * mf).sum() / (n * cells)
                stats["belief_class_loss"] += float((lc.detach() * mf).sum() / (n * cells))
                stats["belief_enemy_loss"] += float((le.detach() * mf).sum() / (n * cells))
                for k, v in belief_readout(bpred.detach(), terr, packed, mf > 0).items():
                    bel_stats[k] = bel_stats.get(k, 0.0) + v
            if use_aux:
                pred, lbl = res[-2] if use_belief else res[-1]
                mf = m.reshape(-1)
                al = aim_aux_loss(pred, lbl)
                loss = loss + aux_coef * (al * mf).sum() / n
                with torch.no_grad():                             # readouts: does the state know where the target is?
                    vis = (lbl[:, 2] > 0.5) & (mf > 0)
                    near = vis & (lbl[:, 0].abs() * AIM_SCALE < math.radians(5)) & (lbl[:, 0] != 0)
                    stats["aux_loss"] += float((al * mf).sum() / n)
                    stats["aux_yaw_err_deg"] += float(((pred[:, 0] - lbl[:, 0]).abs()[vis].mean() * 10.0)
                                                      if vis.any() else 0.0)
                    stats["aux_side_near"] += float((torch.sign(pred[:, 0]) == torch.sign(lbl[:, 0]))[near].float()
                                                    .mean() if near.any() else 0.0)
                    stats["aux_on_acc"] += float(((pred[:, 3] > 0) == (lbl[:, 3] > 0.5))[vis].float().mean()
                                                 if vis.any() else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                lr_ = lp - d["logp"][:, rows]
                stats["approx_kl"] += float((((ratio - 1) - lr_) * mp).sum() / n_p)
                stats["clip_frac"] += float((((ratio - 1).abs() > cfg.clip).float() * mp).sum() / n_p)
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy_cont"] += ent_c.item()
            stats["entropy_disc"] += ent_d.item()
            n_up += 1
    out = {k: v / max(1, n_bc if k == "bc_loss" else n_up) for k, v in stats.items()}
    out.update({f"belief_{k}": v / max(1, n_up) for k, v in bel_stats.items()})
    if belief_opt is not None and "fine_a" in d:
        from .belief_map import readout, unit_readout
        parts, counts = belief_update(policy, belief_opt, d, ro.h0, ro.statics, world_wh, rows_all, frac=belief_frac,
                                      slot0=ro.slot0, slot_steps=ro.slot_steps)
        out.update(parts)
        out.update({f"map_{k}": v for k, v in readout(counts).items()})
        out.update({f"units_{k}": v for k, v in unit_readout(counts).items()})
        from .belief_map import slot_readout
        out.update({f"slots_{k}": v for k, v in slot_readout(counts).items()})
    out["guided"] = float(sc.float().sum() / nv)
    out["imitated"] = float((im > 0).float().sum() / nv)
    out["mean_return"] = float((ret * vm).sum() / nv)
    # explained variance of the rollout values (1 = the critic predicts the returns, 0 = no better than their mean)
    rm = (ret * vm).sum() / nv
    var_r = (((ret - rm) ** 2) * vm).sum() / nv
    res = ret - d["value"]
    res_m = (res * vm).sum() / nv
    var_res = (((res - res_m) ** 2) * vm).sum() / nv
    out["explained_var"] = float(1.0 - var_res / var_r.clamp(min=1e-12))
    out["samples"] = int(vm.sum())
    return out
