"""Decodable belief targets (ego/belief.py; M3 E6, px7) and growing a checkpoint into the px7 policy."""
import math

import torch

import swarmfront as sf
from swarmfront_rl.ego.belief import (AGE_NEVER, CLASSES, ENEMY_HORIZON, N_CLASSES, BeliefTracker, belief_loss,
                                      belief_readout, class_grid, terrain_targets, unpack)
from swarmfront_rl.ego.render import CH, N_CH, ViewConfig

WH = (320.0, 320.0)
NAMES = sf.body_static_layer_names()


def _static():
    st = torch.zeros(len(NAMES), 160, 160)
    st[1] = 1.0                                                    # grass everywhere
    return st


def _ob(x=100.0, y=100.0, heading=0.0, enemy=None):
    """One row at (x, y); enemy: (ahead, left) m of a seen enemy, or None."""
    ent = torch.zeros(1, 4, 16)
    mask = torch.zeros(1, 4, dtype=torch.bool)
    if enemy is not None:
        ent[0, 0, 0], ent[0, 0, 1], ent[0, 0, 9] = enemy[0] / 40.0, enemy[1] / 40.0, 1.0
        mask[0, 0] = True
    return {"pose": torch.tensor([[x, y, heading, 0.0]]), "arm": torch.zeros(1, 2), "ent": ent, "ent_mask": mask}


def _view(depth_m=10.0):
    v = torch.zeros(1, N_CH, 48, 96)
    v[:, CH["depth"]] = math.log1p(depth_m) / math.log1p(ViewConfig().depth_scale)
    return v


def _at(t, ahead, left):
    """Packed target of the cell `ahead` / `left` m of the agent (CRITIC_GEO: row 0 = 40 m ahead, column 0 = left)."""
    r, c = int((40.0 - ahead) // 2), int(round(19.5 - left / 2.0))
    return t[0, r, c]


def test_terrain_classes_follow_the_sim_layers():
    st = _static()
    st[1:8, 0, 0] = torch.eye(7)[2]                                # road
    st[1:8, 0, 1] = torch.eye(7)[4]                                # water
    st[1:8, 0, 2] = torch.eye(7)[3]                                # forest
    st[NAMES.index("canopy_height"), 0, 3] = 0.8                   # a tree on grass
    st[NAMES.index("hedge_height"), 0, 4] = 0.6                    # a hedge
    st[1:8, 0, 5] = torch.eye(7)[5]                                # building
    st[NAMES.index("wall_height"), 0, 0] = 0.5                     # a wall along the road: obstacle wins
    g = class_grid(st)
    names = [CLASSES[i] for i in g[0, :7].tolist()]
    assert names == ["obstacle", "water", "trees", "trees", "obstacle", "obstacle", "open"]


def test_tracker_marks_what_the_view_shows_and_ages_it():
    tr = BeliefTracker(1, (160, 160), WH, "cpu")
    rows = torch.tensor([0])
    tr.update(rows, _ob(), _view(10.0))                            # facing +x, every column sees 10 m
    t = tr.targets(rows, _ob()["pose"])
    age, _ = unpack(t)
    assert _at(age, 7, 1) == 0                                     # ahead, within 10 m
    assert _at(age, 21, 1) == AGE_NEVER                            # beyond the farthest surface
    assert _at(age, -3, 1) == 0                                    # 5 m all-round awareness
    assert _at(age, -9, 1) == AGE_NEVER                            # behind, beyond 5 m
    assert _at(age, 5, 5) == 0 and _at(age, 1, 9) == AGE_NEVER     # 45 deg left: in view; 84 deg: outside the 60
    for _ in range(3):                                             # turned around: the old view ages
        tr.update(rows, _ob(heading=math.pi), _view(10.0))
    age, _ = unpack(tr.targets(rows, _ob(heading=math.pi)["pose"]))
    assert _at(age, -7, -1) == 3 and _at(age, 7, -1) == 0
    tr.reset_rows(torch.tensor([True]))
    assert (unpack(tr.targets(rows, _ob()["pose"]))[0] == AGE_NEVER).all()


def test_remembered_enemy_clears_when_its_cell_is_seen_empty_or_too_old():
    tr = BeliefTracker(1, (160, 160), WH, "cpu")
    rows = torch.tensor([0])
    tr.update(rows, _ob(enemy=(7.0, 1.0)), _view(10.0))
    assert _at(unpack(tr.targets(rows, _ob()["pose"]))[1], 7, 1)
    tr.update(rows, _ob(heading=math.pi), _view(10.0))            # looked away: still remembered
    assert _at(unpack(tr.targets(rows, _ob(heading=math.pi)["pose"]))[1], -7, -1)
    tr.update(rows, _ob(), _view(10.0))                            # looked again, nobody there: gone
    assert not unpack(tr.targets(rows, _ob()["pose"]))[1].any()
    tr2 = BeliefTracker(1, (160, 160), WH, "cpu")
    tr2.update(rows, _ob(enemy=(7.0, 1.0)), _view(10.0))
    for _ in range(ENEMY_HORIZON + 1):
        tr2.update(rows, _ob(heading=math.pi), _view(10.0))
    assert not unpack(tr2.targets(rows, _ob(heading=math.pi)["pose"]))[1].any()


def test_belief_loss_is_low_for_a_perfect_map_and_ignores_unseen_cells():
    tr = BeliefTracker(1, (160, 160), WH, "cpu")
    rows = torch.tensor([0])
    tr.update(rows, _ob(enemy=(7.0, 1.0)), _view(10.0))
    packed = tr.targets(rows, _ob()["pose"])
    terr = terrain_targets(_static(), _ob()["pose"], WH)
    age, enemy = unpack(packed)
    good = torch.cat([torch.nn.functional.one_hot(terr, N_CLASSES).permute(0, 3, 1, 2).float() * 20 - 10,
                      (enemy.float() * 20 - 10)[:, None]], 1)
    lc, le = belief_loss(good, terr, packed)
    assert lc.item() < 1e-3 and le.item() / 1600 < 1e-4                  # sums over the 40 x 40 cells
    wrong_unseen = good.clone()
    wrong_unseen[:, :N_CLASSES] = torch.where((age == AGE_NEVER)[:, None], -good[:, :N_CLASSES], good[:, :N_CLASSES])
    assert belief_loss(wrong_unseen, terr, packed)[0].item() < 1e-3    # unseen cells don't count
    r = belief_readout(good, terr, packed, torch.tensor([True]))
    assert r["acc_0_0"] == 1.0 and r["enemy_recall"] == 1.0 and r["enemy_precision"] == 1.0


def test_grown_policy_acts_as_the_checkpoint():
    """grow_state: a wider GRU, an extra fusion layer, extra summary tokens, new heads and no task-area channel act
    exactly like the checkpoint fed a view whose task-area channel is empty."""
    from swarmfront_rl.ego.fusion import FusionPolicy, grow_state
    from swarmfront_rl.ego.obs import CRITIC_GEO, EMB_F, MAP_C, REL_F, SELF_F, TASK_F, UNIT_C
    torch.manual_seed(0)
    kw = dict(critic="priv", actions="crosshair", mode_bonus=4.0, state_std=True, view=True, minimap=False,
              simple_sights=True)
    old = FusionPolicy(3, hidden=32, layers=1, aim_aux=True, **kw)
    new = FusionPolicy(3, hidden=48, layers=2, summary=3, aim_aux=True, belief=True, task_channel=False, **kw)
    sd, notes = grow_state(new, old.state_dict())
    new.load_state_dict(sd)
    assert any("identity" in n for n in notes) and any("belief_dec" in n for n in notes)
    N = 5
    ob = {"self": torch.rand(N, SELF_F), "self_rel": torch.rand(N, REL_F), "embod": torch.rand(N, EMB_F),
          "type": torch.ones(N, dtype=torch.long), "task_verb": torch.randint(0, 3, (N,)),
          "task": torch.randn(N, TASK_F), "mode": torch.nn.functional.one_hot(torch.full((N,), 3), 6).float(),
          "arm": torch.zeros(N, 2)}
    priv = torch.rand(N, MAP_C + UNIT_C, CRITIC_GEO.rows, CRITIC_GEO.cols)
    ho, hn = old.initial_state(N, "cpu"), new.initial_state(N, "cpu")
    with torch.no_grad():
        for _ in range(3):
            view = torch.rand(N, N_CH, 48, 96)
            view[:, -1] = 0.0                                      # task-area channel empty
            ho = old.gru(old.encode(ob, {"view": view}), ho)
            hn = new.gru(new.encode(ob, {"view": view}), hn)
            for a, b in zip(old.heads(ho, priv), new.heads(hn, priv)):
                if isinstance(a, tuple):
                    for x, y in zip(a, b):
                        assert torch.allclose(x, y, atol=1e-5)
                else:
                    assert torch.allclose(a, b, atol=1e-5)
            assert torch.allclose(old.aim_aux(ho), new.aim_aux(hn), atol=1e-5)
            assert torch.allclose(hn[:, :32], ho, atol=1e-5) and hn[:, 32:].abs().sum() > 0
    with_map = FusionPolicy(3, hidden=32, layers=1, **dict(kw, minimap=True))
    assert any(n.startswith("dropped: map") for n in grow_state(old, with_map.state_dict())[1])
