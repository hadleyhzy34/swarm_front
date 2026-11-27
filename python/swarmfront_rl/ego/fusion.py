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
    """Field-of-view map crop [N, MAP_C, rows, cols] -> patch tokens [N, P, d] with learned positions."""

    def __init__(self, crop: CropGeometry, d: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(MAP_C, 32, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, d, 3, 2, 1), nn.ReLU())
        with torch.no_grad():
            p = self.conv(torch.zeros(1, MAP_C, crop.rows, crop.cols)).flatten(2).shape[2]
        self.pos = nn.Parameter(torch.zeros(1, p, d))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        return self.conv(crops).flatten(2).transpose(1, 2) + self.pos


class FusionPolicy(ActorCritic):
    def __init__(self, n_types: int, d: int = 128, hidden: int = 256, layers: int = 2, heads: int = 4,
                 crop: CropGeometry = CropGeometry(), init_std: tuple = INIT_STD, critic: str = "priv",
                 critic_geo: CropGeometry = CRITIC_GEO, init_move: float = INIT_MOVE, actions: str = "legacy",
                 disc_floor: float = 0.0, task_pointer: bool = False, mode_bonus: float = 0.0,
                 aim_command: bool = False, state_std: bool = False):
        super().__init__()
        n_mode = self._set_actions(actions, disc_floor, mode_bonus, aim_command)
        self.d = d
        # perception; task_pointer: each seen-unit token also carries "this is my task's target" (the unit argument)
        self.task_pointer = task_pointer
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
        self.out = nn.Sequential(nn.Linear(d, hidden), nn.ReLU())
        self._init_heads(d, hidden, init_std, critic, critic_geo, init_move, state_std)

    def _s(self, name: str) -> torch.Tensor:
        return self.stream[STREAMS.index(name)]

    def perceive(self, ob: dict, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What the agent perceives -> tokens [N, K + P, d] and their padding mask [N, K + P] (True = empty)."""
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
        """Rows of obs.build() (with task, embod, self_rel, type) + crops -> [N, hidden]."""
        n = crops.shape[0]
        per, per_pad = self.perceive(ob, crops)
        task = self.task_tokens(ob["task_verb"], ob["task"])
        emb = (self.embod(ob["embod"]) + self.own_type(ob["type"]))[:, None] + self._s("embodiment")
        body = self.body(self.body_input(ob, ob["self"], ob["self_rel"]))[:, None] + self._s("body")
        cls = self._s("cls").expand(n, 1, self.d)
        x = torch.cat([cls, task, emb, body, per], 1)
        head = torch.zeros(n, x.shape[1] - per.shape[1], dtype=torch.bool, device=x.device)
        x = self.fusion(x, src_key_padding_mask=torch.cat([head, per_pad], 1))
        return self.out(self.norm(x[:, 0]))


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
