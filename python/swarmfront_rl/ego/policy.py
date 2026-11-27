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

import torch
import torch.nn as nn

from .obs import CRITIC_GEO, ENT_F, MAP_C, SELF_F, UNIT_C, CropGeometry

N_CONT = 5
# trigger (0/1), speed (walk/run/crawl), stance change (keep / stand / crouch / prone). "Keep" holds the current
# stance: an absolute stance head sampled at 10 Hz would restart a transition almost every step at initialisation,
# and a soldier in transition can neither move nor fire.
DISC = (2, 3, 4)
# Stance: mostly keep. With +3 an untrained policy started a change about once a second and spent ~59% of the time
# changing stance (no moving, no firing); with +6 it starts one about every 15 s (P = 3 / (e^6 + 3) per free step).
INIT_BIAS = {2: [6.0, 0.0, 0.0, 0.0]}  # head index -> initial logit bias
# Initial action noise (std) per continuous action: move fwd, move left, turn, aim yaw, aim pitch. Small on turn and
# aim so that, with the env's deadzone, a sampled action can still hold the body and the weapon steady (aim settles).
INIT_STD = (0.3, 0.3, 0.2, 0.15, 0.15)


# Committed (held) heads. A timed mechanic, once started, commits part of the action until it is over: during a stance
# change the soldier can't move or fire (but can turn and aim); during a reload or while raising the weapon the
# trigger does nothing. Those heads are *held* on such steps: not sampled (a fixed no-op action is sent), and they
# add no log-probability and no entropy, so the decision that started the commitment is counted once and gets the
# credit of the whole window through the advantage (semi-MDP / options view). Held masks come from the body state
# alone, so a rollout replay recomputes them exactly.
CONT_HELD_VALUE = 0.0   # move fwd/left while held: no move
DISC_HELD_VALUE = (0, 0, 0)  # trigger off, walk, keep stance
_CONTROL_DT = 0.1       # s per control step: a timer ending within the step counts as over


def free_masks(self_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Body features [N, SELF_F] -> (cont [N, 5], disc [N, 3]) bool: True = the head decides this step."""
    changing = self_feats[:, 6] > 0.0                          # stance change under way
    cooldown = self_feats[:, 10] * 2.0                         # s until the weapon can fire
    ready = self_feats[:, 22] >= 0.999                         # weapon up (not raising it after running)
    can_fire = ~changing & ready & (cooldown <= _CONTROL_DT)
    free = ~changing
    one = torch.ones_like(free)
    cont = torch.stack([free, free, one, one, one], -1)        # move fwd, move left held; turn, aim free
    disc = torch.stack([can_fire, free, free], -1)             # trigger, speed, stance
    return cont, disc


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

    def _init_heads(self, d: int, hidden: int, init_std: tuple, critic: str, critic_geo: CropGeometry) -> None:
        assert critic in ("own", "priv")
        self.hidden = hidden
        self.critic = critic
        self.gru = nn.GRUCell(hidden, hidden)
        self.mu = nn.Linear(hidden, N_CONT)
        self.log_std = nn.Parameter(torch.tensor(init_std, dtype=torch.float32).log())
        self.logits = nn.Linear(hidden, sum(DISC))
        if critic == "own":
            self.value = nn.Linear(hidden, 1)
        else:
            self.critic_cnn = conv_encoder(MAP_C + UNIT_C, critic_geo.rows, critic_geo.cols, d)
            self.value = nn.Sequential(nn.Linear(hidden + d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.orthogonal_(self.mu.weight, 0.01)
        nn.init.zeros_(self.mu.bias)
        nn.init.orthogonal_(self.logits.weight, 0.01)
        nn.init.zeros_(self.logits.bias)
        with torch.no_grad():
            off = 0
            for i, n in enumerate(DISC):
                if i in INIT_BIAS:
                    self.logits.bias[off:off + n] = torch.tensor(INIT_BIAS[i])
                off += n

    def encode(self, ob: dict, crops: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def heads(self, h: torch.Tensor, priv: torch.Tensor | None = None):
        """Actor heads and the value. priv: critic_maps rows (needed by the "priv" critic, ignored by "own")."""
        mu = torch.tanh(self.mu(h))
        std = self.log_std.exp().expand_as(mu)
        logits = torch.split(self.logits(h), DISC, -1)
        if self.critic == "own":
            v = self.value(h)
        else:
            v = self.value(torch.cat([h, self.critic_cnn(priv)], -1))
        return mu, std, logits, v.squeeze(-1)

    @staticmethod
    def log_prob(mu, std, logits, cont, disc, free=None) -> torch.Tensor:
        """Joint log-probability of the free heads (free = free_masks(...), None = all free)."""
        fc, fd = free if free is not None else (None, None)
        lpc = torch.distributions.Normal(mu, std).log_prob(cont)
        lp = (lpc * fc).sum(-1) if fc is not None else lpc.sum(-1)
        for i, lg in enumerate(logits):
            l = torch.distributions.Categorical(logits=lg).log_prob(disc[..., i])
            lp = lp + (l * fd[..., i] if fd is not None else l)
        return lp

    @staticmethod
    def entropy(std, logits, free=None) -> tuple[torch.Tensor, torch.Tensor]:
        fc, fd = free if free is not None else (None, None)
        ec = torch.distributions.Normal(torch.zeros_like(std), std).entropy()
        ent_c = (ec * fc).sum(-1) if fc is not None else ec.sum(-1)
        ent_d = 0
        for i, lg in enumerate(logits):
            e = torch.distributions.Categorical(logits=lg).entropy()
            ent_d = ent_d + (e * fd[..., i] if fd is not None else e)
        return ent_c, ent_d

    @torch.no_grad()
    def act(self, ob: dict, crops: torch.Tensor, h: torch.Tensor, greedy: bool = False,
            priv: torch.Tensor | None = None):
        """One control step for N rows. Returns (cont [N,5], disc [N,3], logprob [N], value [N], new h).
        priv: the privileged critic's input (only for the value; the actions never depend on it).

        Held heads (free_masks) get their fixed no-op value instead of a sample and add nothing to the log-prob."""
        h = self.gru(self.encode(ob, crops), h)
        mu, std, logits, v = self.heads(h, priv)
        cont = mu if greedy else mu + std * torch.randn_like(mu)
        if greedy:
            disc = torch.stack([lg.argmax(-1) for lg in logits], -1)
        else:
            disc = torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in logits], -1)
        free = free_masks(ob["self"])
        cont = torch.where(free[0], cont, torch.full_like(cont, CONT_HELD_VALUE))
        disc = torch.where(free[1], disc, torch.tensor(DISC_HELD_VALUE, device=disc.device).expand_as(disc))
        return cont, disc, self.log_prob(mu, std, logits, cont, disc, free), v, h

    def initial_state(self, n: int, device) -> torch.Tensor:
        return torch.zeros(n, self.hidden, device=device)


class EgoPolicy(ActorCritic):
    """The E3/E4 policy (runs ego1-ego4): body embedding + perception, MLP fusion. No task or embodiment input."""

    def __init__(self, n_types: int, d: int = 128, hidden: int = 256, crop: CropGeometry = CropGeometry(),
                 init_std: tuple = INIT_STD, critic: str = "own", critic_geo: CropGeometry = CRITIC_GEO):
        super().__init__()
        self.type_emb = nn.Embedding(n_types + 1, 16)
        self.ent = mlp(ENT_F + 16, d, d)
        self.body = mlp(SELF_F, d, d)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.cnn = conv_encoder(MAP_C, crop.rows, crop.cols, d)
        self.fuse = mlp(3 * d, hidden, hidden)
        self._init_heads(d, hidden, init_std, critic, critic_geo)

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
        b = self.body(ob["self"])                                                   # [N, d]
        return self.fuse(torch.cat([b, self.perceive(ob, crops, b)], -1))


def to_env_disc(disc: torch.Tensor, self_feats: torch.Tensor | None = None) -> torch.Tensor:
    """Policy discrete actions [N, 3] -> BodyEnv discrete actions [N, 3] (trigger, speed, stance).

    Stance choice 0 = keep: BodyEnv's STANCE_KEEP (3), which holds the current stance or finishes the change under way.
    (Mapping keep to the current stance one-hot was wrong during a change: the stance flips only when the change is
    done, so the old stance became the new target and the soldier changed straight back.) 1..3 = stand/crouch/prone."""
    stance = torch.where(disc[:, 2] == 0, torch.full_like(disc[:, 2], 3), disc[:, 2] - 1)
    return torch.stack([disc[:, 0], disc[:, 1], stance], -1).int()
