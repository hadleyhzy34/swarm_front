"""Ego-centric recurrent policy for body control (docs/01_milestones/03_EMBODIED_AGENTS.md §5, E3).

    seen units  ─► token MLP (+ type embedding) ─┐ attention, queried by the body embedding (+ a null token)
    body state  ─► MLP ──────────────────────────┤
    map crop    ─► CNN ──────────────────────────┴─► fuse ─► GRU (memory) ─► heads
                                                                             ├─ Gaussian: move_fwd, move_left, turn,
                                                                             │            aim_yaw, aim_pitch
                                                                             ├─ categorical: trigger, speed, stance
                                                                             └─ value (this agent's own return)

Critic: "own" = a linear value head on the GRU state (the agent's own observation and memory); "priv" = the GRU state
plus a CNN over a privileged all-round map (obs.critic_maps: the map and every live unit within 40 m, seen or not),
used only to compute advantages during training. The actor never reads it, so the deployed policy still acts from its
own perception. The GRU state stays in the critic's input: a value of the state alone is biased under partial
observability (Baisero & Amato 2022, unbiased asymmetric actor-critic); V(history, state) is not.

One set of weights for every agent of both sides. Continuous actions are sampled unbounded and clipped to [-1, 1]
by the env (the log-probability is of the unclipped sample, as usual for PPO).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .obs import CRITIC_GEO, ENT_F, MAP_C, SELF_F, UNIT_C, CropGeometry

from .actions import (ACTION_SETS, CONT_HELD_VALUE, N_CONT, ActionSet, free_masks,  # noqa: F401 (re-exported)
                      make_actions, to_env_disc)

# Initial action noise (std) per continuous action: move fwd, move left, turn, aim yaw, aim pitch. Small on turn and
# aim so that, with the env's deadzone, a sampled action can still hold the body and the weapon steady (aim settles).
INIT_STD = (0.3, 0.3, 0.2, 0.15, 0.15)
# Initial mean of move fwd (E5 P1a, user decision 2026-11-27). With a zero mean the noise points the move vector in a
# new random direction every 0.1 s, so an untrained agent jitters in place and the MOVE_TO progress term rarely fires
# (runs/nav_m1_smoke: no arrivals). A forward mean makes it walk and progress then follows its heading, so turning
# towards the goal is what gets rewarded. 0 = the E4 behaviour.
INIT_MOVE = 0.0


# Held (masked) heads, action sets and the env mapping live in actions.py; free_masks and to_env_disc are the
# legacy set's, re-exported here.


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o), nn.ReLU())


def conv_encoder(c: int, rows: int, cols: int, d: int) -> nn.Sequential:
    conv = nn.Sequential(
        nn.Conv2d(c, 32, 5, 2, 2), nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten())
    with torch.no_grad():
        flat = conv(torch.zeros(1, c, rows, cols)).shape[1]
    return nn.Sequential(*conv, nn.Linear(flat, d), nn.ReLU())


class ActorCritic(nn.Module):
    """What every body-control policy shares: GRU memory, action heads, value (own or privileged critic), sampling,
    log-probabilities and entropies. A subclass builds its encoders, calls _init_heads, and implements
    encode(ob, crops) -> [N, hidden] (the GRU input)."""

    def _init_heads(self, d: int, hidden: int, init_std: tuple, critic: str, critic_geo: CropGeometry,
                    init_move: float = INIT_MOVE, state_std: bool = False, ads_std: bool = False) -> None:
        """Call after _set_actions (the action set fixes the discrete heads).

        state_std (user decision 2026-11-28): the action noise comes from a head on the GRU state, so the policy can be
        calm when it wants to hold still and loose when it explores; off: one global noise level per action.
        ads_std (user decision 2026-12-02, px9): with the sights up the noise comes from its own head (std_ads), so the
        noise that navigation and search want can't leak into fine aim (px8: turn noise with the sights up 0.1 -> 0.5-0.7
        once the KL to px6 ended; M3 E6). Needs state_std. Loading a checkpoint without it copies std_head."""
        assert critic in ("own", "priv")
        self.hidden = hidden
        self.critic = critic
        self.gru = nn.GRUCell(hidden, hidden)
        self.mu = nn.Linear(hidden, N_CONT)
        self.state_std = state_std
        if state_std:
            self.std_head = nn.Linear(hidden, N_CONT)
            nn.init.zeros_(self.std_head.weight)
            with torch.no_grad():
                self.std_head.bias.copy_(torch.tensor(init_std, dtype=torch.float32).log())
            if ads_std:
                self.std_ads = nn.Linear(hidden, N_CONT)
                with torch.no_grad():
                    self.std_ads.weight.copy_(self.std_head.weight)
                    self.std_ads.bias.copy_(self.std_head.bias)
        else:
            self.log_std = nn.Parameter(torch.tensor(init_std, dtype=torch.float32).log())
        self.logits = nn.Linear(hidden, sum(self.actions.disc))
        if critic == "own":
            self.value = nn.Linear(hidden, 1)
        else:
            self.critic_cnn = conv_encoder(MAP_C + UNIT_C, critic_geo.rows, critic_geo.cols, d)
            self.value = nn.Sequential(nn.Linear(hidden + d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.orthogonal_(self.mu.weight, 0.01)
        nn.init.zeros_(self.mu.bias)
        assert -1.0 < init_move < 1.0
        with torch.no_grad():
            self.mu.bias[0] = math.atanh(init_move)              # mu = tanh(...): initial mean move fwd = init_move
        nn.init.orthogonal_(self.logits.weight, 0.01)
        nn.init.zeros_(self.logits.bias)
        with torch.no_grad():
            off = 0
            for i, n in enumerate(self.actions.disc):
                if i in self.actions.init_bias:
                    self.logits.bias[off:off + n] = torch.tensor(self.actions.init_bias[i])
                off += n

    def _set_actions(self, actions: str, disc_floor: float = 0.0, mode_bonus: float = 0.0,
                     aim_command: bool = False, crouch_walk: bool = False, run_steer: bool = False) -> int:
        """Pick the action set (actions.py); returns the number of body-mode features the body stream reads.

        mode_bonus (body_arm): a learnable scalar added to the logit of the body option equal to the current mode, so
        the mode persists unless the policy prefers a change (no separate "keep" option). 0 = off."""
        self.actions: ActionSet = make_actions(actions, disc_floor, aim_command, crouch_walk, run_steer)
        self.mode_bonus = (nn.Parameter(torch.tensor(float(mode_bonus)))
                           if mode_bonus and self.actions.n_mode else None)
        return self.actions.n_mode

    def adjust_logits(self, logits: tuple, ob: dict) -> tuple:
        """The current-mode bonus on the body choice (the last discrete head of body_arm)."""
        if self.mode_bonus is None:
            return logits
        return logits[:-1] + (logits[-1] + self.mode_bonus * ob["mode"][:, :logits[-1].shape[-1]],)

    def body_input(self, ob: dict, *parts: torch.Tensor) -> torch.Tensor:
        """Body-stream input: the given body features, plus the body-mode one-hot if the action set has modes."""
        extra = self.actions.body_extra(ob)
        if extra is not None:
            parts = parts + (extra,)
        return torch.cat(parts, -1) if len(parts) > 1 else parts[0]

    def encode(self, ob: dict, crops: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    amp = False   # bf16 autocast for the encoders (perception, fusion, critic CNN) on CUDA; heads stay fp32

    def _autocast(self, x: torch.Tensor):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp and x.is_cuda)

    def encode_amp(self, ob: dict, crops) -> torch.Tensor:
        with self._autocast(crops["view"] if isinstance(crops, dict) else crops):
            x = self.encode(ob, crops)
        return x.float()

    def heads(self, h: torch.Tensor, priv: torch.Tensor | None = None, ob: dict | None = None):
        """Actor heads and the value. priv: critic_maps rows (needed by the "priv" critic, ignored by "own").
        ob: the rows' observations (the sights-up noise head reads ob["arm"]; required when it exists)."""
        mu = torch.tanh(self.mu(h))
        if not self.state_std:
            std = self.log_std.exp().expand_as(mu)
        elif getattr(self, "std_ads", None) is not None:
            assert ob is not None, "the sights-up noise head needs ob"
            up = (ob["arm"][:, 1] > 0.5)[:, None]
            std = torch.where(up, self.std_ads(h), self.std_head(h)).clamp(-4.0, 0.5).exp()
        else:
            std = self.std_head(h).clamp(-4.0, 0.5).exp()
        logits = torch.split(self.logits(h), self.actions.disc, -1)
        if self.critic == "own":
            v = self.value(h)
        else:
            with self._autocast(priv):
                z = self.critic_cnn(priv)
            v = self.value(torch.cat([h, z.float()], -1))
        return mu, std, logits, v.squeeze(-1)

    def _masks(self, masks, logits):
        if masks is None:
            return None
        if len(masks) == 2:                                   # (cont, disc) free masks: no option masked
            return masks[0].float(), masks[1].float(), [None] * len(logits)
        return masks

    def log_prob(self, mu, std, logits, cont, disc, masks) -> torch.Tensor:
        """Joint log-probability of the heads that count (masks = actions.masks(ob, disc), or legacy (cont, disc))."""
        return self.actions.log_prob(mu, std, logits, cont, disc, self._masks(masks, logits))

    def entropy(self, std, logits, masks, head_w=None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actions.entropy(std, logits, self._masks(masks, logits), head_w)

    @torch.no_grad()
    def act(self, ob: dict, crops: torch.Tensor, h: torch.Tensor, greedy: bool = False,
            priv: torch.Tensor | None = None):
        """One control step for N rows. Returns (cont [N,5], disc [N,H], logprob [N], value [N], new h).
        priv: the privileged critic's input (only for the value; the actions never depend on it).

        Masked heads get their fixed no-op value instead of a sample and add nothing to the log-prob (actions.py)."""
        h = self.gru(self.encode_amp(ob, crops), h)
        mu, std, logits, v = self.heads(h, priv, ob)
        logits = self.adjust_logits(logits, ob)
        self.last_dist = (mu, std, logits)                    # the action distribution (teacher labels, diagnostics)
        cont, disc, masks = self.actions.sample(mu, std, logits, ob, greedy)
        return cont, disc, self.log_prob(mu, std, logits, cont, disc, masks), v, h

    @torch.no_grad()
    def act_live(self, ob: dict, static: torch.Tensor, h: torch.Tensor, world_wh, geo, greedy: bool = False):
        """act() on the live agent rows only (ob["agent"]); other rows get zero actions, log-prob and value and keep
        their GRU state. Same results for the agents as act() on every row, at a fraction of the cost when most rows
        are empty or dummies (one-side runs: 1024 agents in 4224 rows)."""
        from .obs import critic_maps, crop_maps                                # local: obs imports nothing from here
        R = ob["agent"].shape[0]
        idx = ob["agent"].nonzero().squeeze(-1)
        sub = {k: v[idx] for k, v in ob.items() if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == R}
        priv = (critic_maps(static, ob["pose"], ob["self"], ob["agent"], idx, world_wh)
                if self.critic == "priv" else None)
        if getattr(self, "view", False):                                       # first-person policy (M3 §7)
            from .view import minimap_units, render_view
            crops = {"view": render_view(static, sub, world_wh)}
            if self.minimap:
                crops["map"] = torch.cat([crop_maps(static, sub["pose"], world_wh, geo),
                                          minimap_units(ob["pose"], ob["agent"], idx, sub, geo)], 1)
            self.last_view = (idx, crops["view"])                              # for belief.BeliefTracker (training)
        else:
            crops = crop_maps(static, sub["pose"], world_wh, geo)
        c, d, lp, v, hn = self.act(sub, crops, h[idx], greedy, priv)
        self.last_idx = idx
        cont = torch.zeros(R, c.shape[1], device=c.device, dtype=c.dtype)
        disc = torch.zeros(R, d.shape[1], device=d.device, dtype=d.dtype)
        logp, value, h = torch.zeros(R, device=c.device), torch.zeros(R, device=c.device), h.clone()
        cont[idx], disc[idx], logp[idx], value[idx], h[idx] = c, d, lp, v, hn
        return cont, disc, logp, value, h

    def initial_state(self, n: int, device) -> torch.Tensor:
        return torch.zeros(n, self.hidden, device=device)


class EgoPolicy(ActorCritic):
    """The E3/E4 policy (runs ego1-ego4): body embedding + perception, MLP fusion. No task or embodiment input."""

    def __init__(self, n_types: int, d: int = 128, hidden: int = 256, crop: CropGeometry = CropGeometry(),
                 init_std: tuple = INIT_STD, critic: str = "own", critic_geo: CropGeometry = CRITIC_GEO,
                 init_move: float = INIT_MOVE, actions: str = "legacy", disc_floor: float = 0.0,
                 mode_bonus: float = 0.0, aim_command: bool = False, state_std: bool = False):
        super().__init__()
        n_mode = self._set_actions(actions, disc_floor, mode_bonus, aim_command)
        self.type_emb = nn.Embedding(n_types + 1, 16)
        self.ent = mlp(ENT_F + 16, d, d)
        self.body = mlp(SELF_F + n_mode, d, d)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.cnn = conv_encoder(MAP_C, crop.rows, crop.cols, d)
        self.fuse = mlp(3 * d, hidden, hidden)
        self._init_heads(d, hidden, init_std, critic, critic_geo, init_move, state_std)

    # The encoder has two parts so that perception can later be swapped (a student trained to reproduce the
    # perception latent from another input, with the rest of the policy frozen; M3 E6):
    #   body(self) -> b                         proprioception
    #   perceive(ob, crops, b) -> z_percept     what the agent perceives: seen units + map crop
    #   fuse([b, z_percept]) -> GRU -> heads
    def perceive(self, ob: dict, crops: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Seen-unit tokens (attention queried by the body embedding b) + map crop -> [N, 2d]."""
        e = self.ent(torch.cat([ob["ent"], self.type_emb(ob["ent_type"])], -1))      # [N, K, d]
        keys = torch.cat([self.null.expand(e.shape[0], 1, -1), e], 1)
        pad = torch.cat([torch.zeros_like(ob["ent_mask"][:, :1]), ~ob["ent_mask"]], 1)
        seen, _ = self.attn(b[:, None], keys, keys, key_padding_mask=pad, need_weights=False)
        return torch.cat([seen[:, 0], self.cnn(crops)], -1)

    def encode(self, ob: dict, crops: torch.Tensor) -> torch.Tensor:
        """ob: rows of build() (self, ent, ent_type, ent_mask), crops [N, MAP_C, k, k] -> [N, hidden]."""
        b = self.body(self.body_input(ob, ob["self"]))                              # [N, d]
        return self.fuse(torch.cat([b, self.perceive(ob, crops, b)], -1))

