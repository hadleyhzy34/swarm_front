"""Generalist task policy: four input streams joined in a fusion transformer (ADR 0015, M3 §5).

    perception   seen units  ─► token MLP (+ type embedding) ─► K unit tokens ─┐
                 map crop    ─► CNN ─► 3 × 5 patch tokens (+ position)       ─┤
    task         verb, anchor in the agent frame, age ─► verb / place / status ┤  + stream embedding
    embodiment   unit-type descriptor (+ type id, may be dropped) ─► 1 token   ─┼─► fusion transformer ─► [CLS]
    body state   body features + speed / cooldown vs the type's limits ─► 1    ─┘        ─► GRU ─► heads / value

No encoder reads another stream's input: perception is built from what the agent perceives only (no body or task
query), so a different perception (pixels, M3 §7) can replace `perceive` alone. Streams meet only in fusion.
Heads, value (own or privileged critic), sampling and held heads are those of ActorCritic (policy.py).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .obs import CRITIC_GEO, EMB_F, ENT_F, MAP_C, REL_F, SELF_F, TASK_F, CropGeometry
from .policy import INIT_MOVE, INIT_STD, ActorCritic, mlp
from .render import N_CH, ViewConfig
from .view import MINIMAP_UNIT_C

N_VERBS = 8        # room for the planned verbs (ADR 0015 §2) without changing the weights' shapes
TASK_ARGS = 2      # argument tokens per task: place (anchor + radius), status (age)
N_FREQ = 8         # Fourier features of the anchor: wavelengths 2 m .. 256 m
STREAMS = ("cls", "task", "embodiment", "body", "unit", "map")


def fourier(uv: torch.Tensor, n: int = N_FREQ) -> torch.Tensor:
    """[N, 2] metres -> [N, 4n] sin/cos at wavelengths 2 .. 2^n m."""
    w = 2.0 * math.pi / (2.0 ** torch.arange(1, n + 1, device=uv.device, dtype=uv.dtype))   # [n]
    a = uv[..., None] * w                                                                   # [N, 2, n]
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class MapTokens(nn.Module):
    """Field-of-view map crop [N, MAP_C (+ minimap unit channels), rows, cols] -> patch tokens [N, P, d] with learned
    positions."""

    def __init__(self, crop: CropGeometry, d: int, in_ch: int = MAP_C):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, d, 3, 2, 1), nn.ReLU())
        with torch.no_grad():
            p = self.conv(torch.zeros(1, in_ch, crop.rows, crop.cols)).flatten(2).shape[2]
        self.pos = nn.Parameter(torch.zeros(1, p, d))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        return self.conv(crops).flatten(2).transpose(1, 2) + self.pos


class ViewTokens(nn.Module):
    """First-person view [N, N_CH, 48, 96] (view.render_view) -> 6 x 12 patch tokens [N, 72, d] with learned positions.
    Stride-2 convolutions from the first layer (as the supervised direction probe, E6: 0.65 deg)."""

    def __init__(self, d: int, cfg: ViewConfig = ViewConfig(), in_ch: int = N_CH):
        super().__init__()
        self.in_ch = in_ch                  # N_CH - 1: without the task-area channel (the last one; px7)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, d, 3, 2, 1), nn.ReLU())
        with torch.no_grad():
            p = self.conv(torch.zeros(1, in_ch, cfg.height, cfg.width)).flatten(2).shape[2]
        self.pos = nn.Parameter(torch.zeros(1, p, d))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, view: torch.Tensor) -> torch.Tensor:
        if not torch.is_autocast_enabled(view.device.type):
            view = view.float()
        return self.conv(view[:, :self.in_ch]).flatten(2).transpose(1, 2) + self.pos


class BeliefDecoder(nn.Module):
    """GRU state [N, hidden] -> the local all-round map [N, N_CLASSES + 1, 40, 40] (terrain class logits, remembered
    enemy logit; belief.py). Training only (px7): makes the belief decodable; the actor never reads its output."""

    def __init__(self, hidden: int, rows: int = 40, cols: int = 40):
        super().__init__()
        from .belief import N_CLASSES
        assert rows % 8 == 0 and cols % 8 == 0
        self.r0, self.c0 = rows // 8, cols // 8
        self.fc = nn.Linear(hidden, 64 * self.r0 * self.c0)
        self.up = nn.Sequential(
            nn.ReLU(), nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, N_CLASSES + 1, 4, 2, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.up(self.fc(h).view(-1, 64, self.r0, self.c0))


class FusionPolicy(ActorCritic):
    def __init__(self, n_types: int, d: int = 128, hidden: int = 256, layers: int = 2, heads: int = 4,
                 crop: CropGeometry = CropGeometry(), init_std: tuple = INIT_STD, critic: str = "priv",
                 critic_geo: CropGeometry = CRITIC_GEO, init_move: float = INIT_MOVE, actions: str = "legacy",
                 disc_floor: float = 0.0, task_pointer: bool = False, mode_bonus: float = 0.0,
                 aim_command: bool = False, state_std: bool = False, view: bool = False, simple_sights: bool = False,
                 crouch_walk: bool = False, run_steer: bool = False, aim_aux: bool = False, minimap: bool = True,
                 task_channel: bool = True, summary: int = 1, belief: bool = False, ads_std: bool = False):
        super().__init__()
        n_mode = self._set_actions(actions, disc_floor, mode_bonus, aim_command, crouch_walk, run_steer)
        self.actions.simple_sights = simple_sights          # crosshair: no trigger while the sights are rising
        self.d = d
        # perception; task_pointer: each seen-unit token also carries "this is my task's target" (the unit argument)
        self.task_pointer = task_pointer
        # view (M3 §7, user decisions 2026-11-28): the first-person view replaces the seen-unit tokens; the map crop
        # becomes a minimap with teammates and the enemies in view (view.minimap_units)
        self.view = view
        # px7 (user decision 2026-12-01): view only; the minimap is no input and the view drops its task-area channel
        self.minimap = minimap or not view
        if view:
            self.view_cnn = ViewTokens(d, in_ch=N_CH if task_channel else N_CH - 1)
            if self.minimap:
                self.map = MapTokens(crop, d, MAP_C + MINIMAP_UNIT_C)
        else:
            self.type_emb = nn.Embedding(n_types + 1, 16)
            self.ent = mlp(ENT_F + 16 + int(task_pointer), d, d)
            self.map = MapTokens(crop, d)
        # task: a verb token and one token per argument; each argument has a role per (verb, slot)
        self.verb_emb = nn.Embedding(N_VERBS, d)
        self.role_emb = nn.Embedding(N_VERBS * TASK_ARGS, d)
        self.place = mlp(4 * N_FREQ + 4, d, d)           # Fourier(ahead, left) + log distance, radius, inside, 1
        self.status = mlp(1, d, d)                       # age
        # embodiment and body state, separate streams (ADR 0015 §4)
        self.embod = mlp(EMB_F, d, d)
        self.own_type = nn.Embedding(n_types + 1, d)     # 0 = unknown (dropped): the descriptor has to carry it
        nn.init.zeros_(self.own_type.weight)
        self.body = mlp(SELF_F + REL_F + n_mode, d, d)
        # fusion
        self.stream = nn.Parameter(torch.zeros(len(STREAMS), d))
        nn.init.normal_(self.stream, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        # summary tokens read out of fusion into the GRU: [CLS] (+ summary - 1 more; px7), concatenated; the extra ones
        # are read-only queries (masked as keys), so [CLS] and the rest attend as before
        self.summary = summary
        if summary > 1:
            self.summary_tok = nn.Parameter(torch.zeros(summary - 1, d))
            nn.init.normal_(self.summary_tok, std=0.02)
        self.out = nn.Sequential(nn.Linear(summary * d, hidden), nn.ReLU())
        self._init_heads(d, hidden, init_std, critic, critic_geo, init_move, state_std, ads_std)
        # point-at-target side task (user decision 2026-11-29, px6; training only): from the GRU state the actor's
        # heads read, predict the nearest seen enemy's offset from the crosshair, in view, lined up (guide.aim_labels)
        if aim_aux:
            self.aim_aux = nn.Linear(hidden, 4)
        # decodable belief (user decision 2026-12-01, px7; training only): the map around the agent from its GRU state
        if belief:
            self.belief_dec = BeliefDecoder(hidden)

    def _s(self, name: str) -> torch.Tensor:
        return self.stream[STREAMS.index(name)]

    def perceive(self, ob: dict, crops) -> tuple[torch.Tensor, torch.Tensor]:
        """What the agent perceives -> tokens [N, K + P, d] and their padding mask [N, K + P] (True = empty).
        crops: the map crops [N, MAP_C, rows, cols], or with view {"map": minimap, "view": first-person view}."""
        if self.view:
            x = self.view_cnn(crops["view"]) + self._s("unit")
            if self.minimap:
                x = torch.cat([x, self.map(crops["map"]) + self._s("map")], 1)
            return x, torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        parts = [ob["ent"], self.type_emb(ob["ent_type"])]
        if self.task_pointer:
            parts.append(ob["ent_target"][..., None])
        e = self.ent(torch.cat(parts, -1)) + self._s("unit")
        m = self.map(crops) + self._s("map")
        pad = torch.cat([~ob["ent_mask"], torch.zeros(m.shape[:2], dtype=torch.bool, device=m.device)], 1)
        return torch.cat([e, m], 1), pad

    def task_tokens(self, verb: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        """verb [N] long, task [N, TASK_F] (obs.task_features) -> [N, 1 + TASK_ARGS, d]."""
        v = verb.clamp(0, N_VERBS - 1)
        # task columns: ahead, left (m), log distance, radius, age, inside
        place_in = torch.cat([fourier(task[:, 0:2]), task[:, 2:4], task[:, 5:6], torch.ones_like(task[:, :1])], -1)
        place = self.place(place_in) + self.role_emb(v * TASK_ARGS)
        status = self.status(task[:, 4:5]) + self.role_emb(v * TASK_ARGS + 1)
        return torch.stack([self.verb_emb(v), place, status], 1) + self._s("task")

    def encode(self, ob: dict, crops: torch.Tensor) -> torch.Tensor:
        """Rows of obs.build() (with task, embod, self_rel, type) + crops (or the view dict) -> [N, hidden]."""
        n = ob["self"].shape[0]
        per, per_pad = self.perceive(ob, crops)
        task = self.task_tokens(ob["task_verb"], ob["task"])
        emb = (self.embod(ob["embod"]) + self.own_type(ob["type"]))[:, None] + self._s("embodiment")
        body = self.body(self.body_input(ob, ob["self"], ob["self_rel"]))[:, None] + self._s("body")
        cls = self._s("cls").expand(n, 1, self.d)
        if self.summary > 1:
            cls = torch.cat([cls, (self.summary_tok + self._s("cls")).expand(n, -1, -1)], 1)
        x = torch.cat([cls, task, emb, body, per], 1)
        head = torch.zeros(n, x.shape[1] - per.shape[1], dtype=torch.bool, device=x.device)
        head[:, 1:self.summary] = True        # extra summary tokens read every token, but no token reads them
        x = self.fusion(x, src_key_padding_mask=torch.cat([head, per_pad], 1))
        return self.out(self.norm(x[:, :self.summary]).flatten(1))


class BlindMlpPolicy(ActorCritic):
    """Ablation only (M3 E5 P1a, 2026-11-28): the same task, embodiment and body inputs as FusionPolicy, through a
    plain MLP, with no perception (blind to walls, hedges and other units). Measures what the fusion stack costs on a
    task whose answer is in the task and body features alone. Not a candidate policy: ADR 0015 needs perception."""

    def __init__(self, n_types: int, d: int = 128, hidden: int = 256, init_std: tuple = INIT_STD,
                 critic: str = "priv", critic_geo: CropGeometry = CRITIC_GEO, init_move: float = INIT_MOVE,
                 actions: str = "legacy", disc_floor: float = 0.0, mode_bonus: float = 0.0,
                 aim_command: bool = False, state_std: bool = False, **_):
        super().__init__()
        n_in = (N_VERBS + 4 * N_FREQ + 4 + 1 + EMB_F + SELF_F + REL_F +
                self._set_actions(actions, disc_floor, mode_bonus, aim_command))
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self._init_heads(d, hidden, init_std, critic, critic_geo, init_move, state_std)

    def encode(self, ob: dict, crops: torch.Tensor) -> torch.Tensor:
        task = ob["task"]
        verb = nn.functional.one_hot(ob["task_verb"].clamp(0, N_VERBS - 1), N_VERBS).float()
        x = self.body_input(ob, verb, fourier(task[:, 0:2]), task[:, 2:4], task[:, 5:6], torch.ones_like(task[:, :1]),
                            task[:, 4:5], ob["embod"], ob["self"], ob["self_rel"])
        return self.net(x)


def grow_state(policy: FusionPolicy, old: dict) -> tuple[dict, list]:
    """A smaller FusionPolicy checkpoint for a larger or view-only policy (px7 from px6), acting as the checkpoint did
    apart from the inputs that were removed (minimap, the view's task-area channel; user decision 2026-12-01):
    - the view CNN keeps its weights for the channels it still reads;
    - extra fusion layers start as identities (attention / feed-forward outputs zero: pre-norm residual);
    - extra summary tokens feed the GRU through zero weights; a wider GRU keeps the old units and their weights, the
      old units ignore the new ones (zero weights), and every head and the value read the new units through zeros;
    - new modules (belief decoder, point-at-target head, summary tokens) keep their initial weights.
    -> (state dict, notes on what changed; empty = a plain load)."""
    import re
    new = policy.state_dict()
    if "gru.weight_hh" not in old:
        return old, []
    Ho, H = old["gru.weight_hh"].shape[1], policy.hidden
    out, notes = {}, []
    for k, v in new.items():
        o = old.get(k)
        if o is not None and o.shape == v.shape:
            out[k] = o
            continue
        if o is None:
            if re.match(r"fusion\.layers\.\d+\.(self_attn\.out_proj|linear2)\.(weight|bias)$", k):
                out[k] = torch.zeros_like(v)
                notes.append(f"{k}: new layer, identity")
            else:
                out[k] = v
                notes.append(f"{k}: new")
            continue
        w = v.clone()
        if k == "view_cnn.conv.0.weight":                              # fewer input channels: drop the last ones
            w = o[:, :v.shape[1]].clone()
        elif k == "out.0.weight":                                      # [H, summary * d]: CLS columns first
            w[:Ho] = 0.0
            w[:Ho, :o.shape[1]] = o
        elif k == "out.0.bias" or k == "value.0.bias":
            w[:Ho] = o
        elif k in ("gru.weight_ih", "gru.weight_hh", "gru.bias_ih", "gru.bias_hh"):
            for g in range(3):                                         # gates r, z, n
                if w.dim() == 2:
                    w[g * H:g * H + Ho] = 0.0
                    w[g * H:g * H + Ho, :Ho] = o[g * Ho:(g + 1) * Ho, :Ho]
                else:
                    w[g * H:g * H + Ho] = o[g * Ho:(g + 1) * Ho]
        elif k in ("mu.weight", "std_head.weight", "logits.weight", "aim_aux.weight", "value.weight", "value.2.weight"):
            w = torch.zeros_like(v)
            w[:, :Ho] = o
        elif k == "value.0.weight":                                    # [H, H + d] from [Ho, Ho + d]: (state, map)
            w[:Ho] = 0.0
            w[:Ho, :Ho] = o[:, :Ho]
            w[:Ho, H:] = o[:, Ho:]
        else:
            raise ValueError(f"grow_state: can't map {k} {tuple(o.shape)} -> {tuple(v.shape)}")
        out[k] = w
        notes.append(f"{k}: {tuple(o.shape)} -> {tuple(v.shape)}")
    dropped = sorted({k.split(".")[0] for k in old if k not in new})
    if dropped:
        notes.append(f"dropped: {', '.join(dropped)}")
    return out, notes
