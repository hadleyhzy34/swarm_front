"""Action sets of the body-control policies: which heads exist, which of them count on a step, and how a sample maps
to BodyEnv actions (M3 §3.1).

Both sets have the same five continuous heads (move fwd, move left, turn, aim yaw rate, aim pitch rate). A head that
does not count on a step is *masked*: it is not sampled (a fixed no-op is sent) and adds no log-probability and no
entropy, so it gets no gradient from a step on which it had no effect; the choice that masked it gets the credit
through the advantage. A discrete option that is not allowed on a step gets probability 0 (its logit is masked).
Masks are recomputed from the stored observation and actions, so a rollout replay reproduces the log-probabilities.

Entropy floor (`floor`, user decision 2026-11-28): each discrete choice samples from (1 - floor) * softmax + floor *
uniform over the allowed options, so no option a later task needs collapses to probability ~0 while training on others.
It applies to sampling and to the log-probability; greedy actions are unaffected.

- "legacy" (E3/E4, runs before 2026-11-28): trigger / speed (walk, run, crawl) / stance (keep, stand, crouch, prone).
  The continuous heads always count; the env's deadzone makes "hold still" reachable. Masks come only from timed
  mechanics in the body state (free_masks: stance change, reload, raising the weapon).
- "body_arm" (user decision 2026-11-28): two choices decide which continuous heads count, so no deadzone is needed.
    body: walk / run / crawl (move fwd/left count) / stand / crouch / prone (no translation): the mode to be in;
          choosing the current mode again keeps it (no separate "keep" option, user decision 2026-11-28)
    arm:  nothing (weapon held; turn counts) / aim (aim yaw/pitch count; only in a stationary mode) / trigger
  Turn counts only with arm = nothing: aiming or firing leaves the body still, so the aim can settle.
  The body choice is sampled first; the arm's options depend on it (no aim on the move) and on the body state (no
  trigger while it can't fire). During a stance change the body choice is held at the current mode, and the move is
  held.
- body_arm with aim_command (user decision 2026-11-28): arm = aim is an aim *command* (the aim values are a
  direction) that the env carries out as one committed action, swinging and holding until the aim has settled; while
  it runs ("aiming" in ob["arm"]) every head is held, so the step is not a decision. Such non-decision steps are
  credited to the decision that started them (decision(): GAE uses lambda = 1 across them, ppo.compute_gae).
- Movement rules (user decisions 2026-11-29; BodyEnvConfig.crouch_walk / run_steer / strafe_speed, M3 §3.1):
    crouch_walk: a 7th body option, crouch walk (move crouched; moves like walk/run/crawl: no sights, hip fire ok).
    run_steer: running is forward only, steered by turning (a two-wheeled robot): move left doesn't count in run; the
      env treats a negative move fwd as 0. strafe_speed is env-only (sideways / backwards slower).
"""
from __future__ import annotations

import torch
from torch.distributions import Categorical, Normal

N_CONT = 5
CONT_HELD_VALUE = 0.0
_CONTROL_DT = 0.1        # s per control step: a timer ending within the step counts as over
_NEG = -1e9              # logit of a disallowed option


def _timers(self_feats: torch.Tensor):
    changing = self_feats[:, 6] > 0.0                          # stance change under way
    cooldown = self_feats[:, 10] * 2.0                         # s until the weapon can fire
    ready = self_feats[:, 22] >= 0.999                         # weapon up (not raising it after running)
    return changing, ~changing & ready & (cooldown <= _CONTROL_DT)


def free_masks(self_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Legacy set. Body features [N, SELF_F] -> (cont [N, 5], disc [N, 3]) bool: True = the head decides this step."""
    changing, can_fire = _timers(self_feats)
    free = ~changing
    one = torch.ones_like(free)
    cont = torch.stack([free, free, one, one, one], -1)        # move fwd, move left held; turn, aim free
    disc = torch.stack([can_fire, free, free], -1)             # trigger, speed, stance
    return cont, disc


def to_env_disc(disc: torch.Tensor, self_feats: torch.Tensor | None = None) -> torch.Tensor:
    """Legacy set. Policy discrete actions [N, 3] -> BodyEnv discrete actions [N, 3] (trigger, speed, stance).

    Stance choice 0 = keep: BodyEnv's STANCE_KEEP (3), which holds the current stance or finishes the change under way.
    (Mapping keep to the current stance one-hot was wrong during a change: the stance flips only when the change is
    done, so the old stance became the new target and the soldier changed straight back.) 1..3 = stand/crouch/prone."""
    stance = torch.where(disc[:, 2] == 0, torch.full_like(disc[:, 2], 3), disc[:, 2] - 1)
    return torch.stack([disc[:, 0], disc[:, 1], stance], -1).int()


def _pick(logits: torch.Tensor, greedy: bool) -> torch.Tensor:
    return logits.argmax(-1) if greedy else Categorical(logits=logits).sample()


class ActionSet:
    name: str
    disc: tuple                 # options per discrete head
    init_bias: dict             # head index -> initial logit bias
    n_mode: int = 0             # body-mode features the policy reads (ob["mode"])

    def __init__(self, floor: float = 0.0, aim_command: bool = False, crouch_walk: bool = False,
                 run_steer: bool = False):
        assert 0.0 <= floor < 1.0
        self.floor = floor
        self.aim_command = aim_command
        self.crouch_walk = crouch_walk
        self.run_steer = run_steer

    def body_extra(self, ob: dict) -> torch.Tensor | None:
        """Extra body-state features this action set needs the policy to read (None = none)."""
        return None

    def decision(self, ob: dict, disc: torch.Tensor) -> torch.Tensor:
        """[N] bool: the step has at least one head that counts (False: a committed step, not a decision)."""
        fc, fd, _ = self.masks(ob, disc)
        return (fc.sum(-1) + fd.sum(-1)) > 0

    def dist_logits(self, lg: torch.Tensor, allowed: torch.Tensor | None = None) -> torch.Tensor:
        """Logits of the distribution actually sampled: disallowed options masked, then the entropy floor."""
        if allowed is not None:
            lg = lg.masked_fill(~allowed, _NEG)
        if self.floor > 0.0:
            p = torch.softmax(lg, -1)
            u = (allowed.float() / allowed.sum(-1, keepdim=True).clamp(min=1) if allowed is not None
                 else torch.full_like(p, 1.0 / p.shape[-1]))
            lg = torch.log(((1.0 - self.floor) * p + self.floor * u).clamp(min=1e-12))
        return lg

    def masks(self, ob: dict, disc: torch.Tensor):
        """(cont free [N, 5], disc free [N, H], per-head allowed options [N, n] or None) for the given actions."""
        raise NotImplementedError

    def sample(self, mu, std, logits, ob: dict, greedy: bool = False):
        """-> cont [N, 5], disc [N, H], masks (as masks())."""
        raise NotImplementedError

    def to_env(self, disc: torch.Tensor, ob: dict) -> torch.Tensor:
        raise NotImplementedError

    def stats(self, disc: torch.Tensor, ob: dict) -> dict:
        """Behaviour flags per row (bool): trigger, run, crawl, stance_change."""
        raise NotImplementedError

    def log_prob(self, mu, std, logits, cont, disc, masks) -> torch.Tensor:
        fc, fd, allowed = masks
        lp = (Normal(mu, std).log_prob(cont) * fc).sum(-1)
        for i, lg in enumerate(logits):
            lp = lp + Categorical(logits=self.dist_logits(lg, allowed[i])).log_prob(disc[:, i]) * fd[:, i]
        return lp

    def entropy(self, std, logits, masks, head_w=None) -> tuple[torch.Tensor, torch.Tensor]:
        """(continuous, discrete) entropy of the heads that count; head_w: optional weight per discrete head."""
        fc, fd, allowed = masks
        ent_c = (Normal(torch.zeros_like(std), std).entropy() * fc).sum(-1)
        ent_d = 0
        for i, lg in enumerate(logits):
            w = 1.0 if head_w is None else head_w[i]
            ent_d = ent_d + w * Categorical(logits=self.dist_logits(lg, allowed[i])).entropy() * fd[:, i]
        return ent_c, ent_d


class LegacyActions(ActionSet):
    name = "legacy"
    disc = (2, 3, 4)
    # Stance: mostly keep. With +3 an untrained policy started a change about once a second and spent ~59% of the time
    # changing stance (no moving, no firing); with +6 it starts one about every 15 s (P = 3 / (e^6 + 3) per free step).
    init_bias = {2: [6.0, 0.0, 0.0, 0.0]}
    HELD = (0, 0, 0)            # trigger off, walk, keep stance

    def masks(self, ob, disc):
        fc, fd = free_masks(ob["self"])
        return fc.float(), fd.float(), [None] * len(self.disc)

    def sample(self, mu, std, logits, ob, greedy=False):
        cont = mu if greedy else mu + std * torch.randn_like(mu)
        disc = torch.stack([_pick(lg if greedy else self.dist_logits(lg), greedy) for lg in logits], -1)
        fc, fd = free_masks(ob["self"])
        cont = torch.where(fc, cont, torch.full_like(cont, CONT_HELD_VALUE))
        disc = torch.where(fd, disc, torch.tensor(self.HELD, device=disc.device).expand_as(disc))
        return cont, disc, (fc.float(), fd.float(), [None] * len(self.disc))

    def to_env(self, disc, ob):
        return to_env_disc(disc)

    def stats(self, disc, ob):
        return {"trigger": disc[:, 0] == 1, "run": disc[:, 1] == 1, "crawl": disc[:, 1] == 2,
                "stance_change": disc[:, 2] != 0}


# body_arm option indices (= BodyEnv ArmAction / BodyAction; the body choice is the BodyMode itself)
ARM_NOTHING, ARM_AIM, ARM_TRIGGER = 0, 1, 2
BODY_WALK, BODY_RUN, BODY_CRAWL, BODY_STAND, BODY_CROUCH, BODY_PRONE, BODY_CROUCH_WALK = range(7)
MODE_WALK, MODE_RUN, MODE_CRAWL, MODE_STAND, MODE_CROUCH, MODE_PRONE, MODE_CROUCH_WALK = range(7)
POSTURE_OF_MODE = (0, 0, 2, 0, 1, 2, 1)          # stand / crouch / prone per mode
STATIONARY_OF_MODE = (MODE_STAND, MODE_STAND, MODE_PRONE, MODE_STAND, MODE_CROUCH, MODE_PRONE, MODE_CROUCH)


def mode_moves(body: torch.Tensor) -> torch.Tensor:
    """[N] body mode / choice -> [N] bool: a moving mode (walk, run, crawl, crouch walk)."""
    return (body <= MODE_CRAWL) | (body == MODE_CROUCH_WALK)


class BodyArmActions(ActionSet):
    name = "body_arm"
    # disc: arm, body (BodyEnv disc slots 0 and 1); the body has 7 options with crouch_walk
    # Body, together with the policy's current-mode bonus (ActorCritic.mode_bonus, +4 at the start; user decision
    # 2026-11-28): the current mode persists, so the biases only set where an untrained agent goes next. With these
    # values a walker keeps walking ~5 s, a stander stands ~2.5 s (long enough for the weapon to settle and fire), a
    # runner runs ~1.5 s (running stows the weapon), and a posture change (crawl / crouch / prone) is rare. Without
    # the bonus (mix1_nopersist), walk and run alternated every step, so the weapon was almost never up, and holding a
    # crouch meant choosing it every step: 49% of steps in a stance change. Arm: mostly nothing (turn counts only then).
    # Crouch walk (crouch_walk) starts as rare as the other posture changes.
    @property
    def n_body(self) -> int:
        return 7 if self.crouch_walk else 6

    @property
    def disc(self) -> tuple:
        return (3, self.n_body)

    @property
    def init_bias(self) -> dict:
        return {0: [2.0, 0.0, 0.0], 1: [1.0, 0.0, -3.0, 0.5, -3.0, -3.0, -3.0][:self.n_body]}

    def mode_onehot(self, ob):
        """[N, n_body] the current body mode one-hot (ob["mode"] has room for every mode)."""
        return ob["mode"][:, :self.n_body]

    @property
    def n_mode(self) -> int:
        return self.n_body + (2 if self.aim_command else 0)

    def body_extra(self, ob):
        m = self.mode_onehot(ob)
        return torch.cat([m, ob["arm"]], -1) if self.aim_command else m

    def _committing(self, ob):
        if not self.aim_command:
            return torch.zeros(ob["mode"].shape[0], dtype=torch.bool, device=ob["mode"].device)
        return ob["arm"][:, 0] > 0.5

    def _mode(self, ob):
        m = self.mode_onehot(ob)
        return torch.where(m.sum(-1) > 0.5, m.argmax(-1), torch.full_like(m[:, 0], MODE_STAND, dtype=torch.long))

    def _masks_given(self, ob, body, arm, changing, can_fire):
        moving = mode_moves(body)
        one = torch.ones_like(moving)
        allowed_arm = torch.stack([one, ~moving, can_fire], -1)
        move = moving & ~changing
        left = move & (body != MODE_RUN) if self.run_steer else move
        fc = torch.stack([move, left, arm == ARM_NOTHING, arm == ARM_AIM, arm == ARM_AIM], -1)
        fd = torch.stack([one, ~changing], -1)
        return fc, fd, allowed_arm

    def masks(self, ob, disc):
        changing, can_fire = _timers(ob["self"])
        fc, fd, allowed_arm = self._masks_given(ob, disc[:, 1], disc[:, 0], changing, can_fire)
        busy = self._committing(ob)[:, None]                  # an aim commitment: nothing counts
        return (fc & ~busy).float(), (fd & ~busy).float(), [allowed_arm, None]

    def sample(self, mu, std, logits, ob, greedy=False):
        changing, can_fire = _timers(ob["self"])
        body_lg = logits[1] if greedy else self.dist_logits(logits[1])
        body = torch.where(changing, self._mode(ob), _pick(body_lg, greedy))       # held: stay in the current mode
        _, _, allowed_arm = self._masks_given(ob, body, torch.zeros_like(body), changing, can_fire)
        arm_lg = logits[0].masked_fill(~allowed_arm, _NEG) if greedy else self.dist_logits(logits[0], allowed_arm)
        arm = _pick(arm_lg, greedy)
        busy = self._committing(ob)
        body = torch.where(busy, self._mode(ob), body)
        arm = torch.where(busy, torch.full_like(arm, ARM_NOTHING), arm)   # ignored by the env while committed
        fc, fd, allowed_arm = self._masks_given(ob, body, arm, changing, can_fire)
        fc, fd = fc & ~busy[:, None], fd & ~busy[:, None]
        cont = mu if greedy else mu + std * torch.randn_like(mu)
        cont = torch.where(fc, cont, torch.full_like(cont, CONT_HELD_VALUE))
        disc = torch.stack([arm, body], -1)
        return cont, disc, (fc.float(), fd.float(), [allowed_arm, None])

    def to_env(self, disc, ob):
        return torch.stack([disc[:, 0], disc[:, 1], torch.zeros_like(disc[:, 0])], -1).int()

    def stats(self, disc, ob):
        mode, body = self._mode(ob), disc[:, 1]
        posture = torch.tensor(POSTURE_OF_MODE, device=disc.device)
        return {"trigger": disc[:, 0] == ARM_TRIGGER, "run": body == MODE_RUN, "crawl": body == MODE_CRAWL,
                "stance_change": posture[body] != posture[mode]}


class CrosshairActions(BodyArmActions):
    """body_arm for the first-person view (BodyEnvConfig.crosshair; user decisions 2026-11-28, M3 §3.1): the weapon
    points along the body, so turn and look pitch (the aim-pitch head, a rate) count in every mode, aiming included;
    the aim-yaw head never counts. Arm = aim (raise the sights) only in a stationary mode; trigger whenever the
    weapon can fire (hip fire without the sights). No commitments: every step is a decision. The body stream reads
    the mode plus the sights state (raise progress, up)."""
    name = "crosshair"

    @property
    def n_mode(self) -> int:
        return self.n_body + 2

    def body_extra(self, ob):
        return torch.cat([self.mode_onehot(ob), ob["arm"]], -1)

    def _committing(self, ob):
        return torch.zeros(ob["mode"].shape[0], dtype=torch.bool, device=ob["mode"].device)

    simple_sights = False       # BodyEnvConfig.simple_sights (user decision 2026-11-29): no trigger while raising

    def _masks_given(self, ob, body, arm, changing, can_fire):
        moving = mode_moves(body)
        one = torch.ones_like(moving)
        if self.simple_sights:                                # sights rising (0 < progress, not up): no trigger
            can_fire = can_fire & ~((ob["arm"][:, 0] > 0) & (ob["arm"][:, 1] < 0.5))
        allowed_arm = torch.stack([one, ~moving, can_fire], -1)
        move = moving & ~changing
        left = move & (body != MODE_RUN) if self.run_steer else move
        fc = torch.stack([move, left, one, torch.zeros_like(one), one], -1)
        fd = torch.stack([one, ~changing], -1)
        return fc, fd, allowed_arm


ACTION_SETS = {"legacy": LegacyActions, "body_arm": BodyArmActions, "crosshair": CrosshairActions}


def make_actions(name: str, floor: float = 0.0, aim_command: bool = False, crouch_walk: bool = False,
                 run_steer: bool = False) -> ActionSet:
    if crouch_walk or run_steer:
        assert name in ("body_arm", "crosshair"), "crouch walk / run steer need the body_arm or crosshair action set"
    return ACTION_SETS[name](floor, aim_command, crouch_walk, run_steer)
