"""Guided aim exploration (ego/guide.py; M3 E6, run px2)."""
import math

import torch

from swarmfront_rl.ego.actions import ARM_AIM, ARM_TRIGGER, MODE_STAND, MODE_WALK
from swarmfront_rl.ego.guide import AimGuide, area_targets, imitate_mask
from swarmfront_rl.ego.obs import SELF_F, VERBS


def _ob(n=2, ahead=20.0, left=5.0, mode=MODE_WALK, sights=0.0, still_s=0.0):
    """n ATTACK_AREA agents, each seeing one standing enemy at (ahead, left) m inside a 10 m area around it."""
    ent = torch.zeros(n, 4, 16)
    ent[:, 0, 0], ent[:, 0, 1] = ahead / 40.0, left / 40.0
    ent[:, 0, 6], ent[:, 0, 9] = 1.0, 1.0                       # standing, enemy
    ent[:, 1, 0], ent[:, 1, 9] = 30.0 / 40.0, 0.0               # a teammate ahead: never a target
    mask = torch.zeros(n, 4, dtype=torch.bool)
    mask[:, :2] = True
    task = torch.zeros(n, 6)
    task[:, 0], task[:, 1], task[:, 3] = ahead, left, 1.0       # area centre on the enemy, radius 10 m
    me = torch.zeros(n, SELF_F)
    me[:, 0] = 1.55 / 1.5                                       # standing eye height
    me[:, 9] = still_s / 2.0
    me[:, 22] = 1.0                                             # weapon up, no cooldown
    return {"agent": torch.ones(n, dtype=torch.bool), "task_verb": torch.full((n,), VERBS.index("attack_area")),
            "ent": ent, "ent_mask": mask, "task": task, "self": me,
            "mode": torch.nn.functional.one_hot(torch.full((n,), mode), 6).float(),
            "arm": torch.tensor([[sights, sights]]).expand(n, 2)}


def test_guide_turns_onto_the_area_enemy_and_fires_only_when_settled():
    ob = _ob()
    ye, pe, dist, has = area_targets(ob)
    assert has.all() and torch.allclose(ye, torch.full_like(ye, math.atan2(5.0, 20.0)))
    g = AimGuide(2, "cpu")
    cont0, disc0 = torch.full((2, 5), 0.3), torch.zeros(2, 2, dtype=torch.long)
    cont, disc, on = g(ob, cont0, disc0, eps=1.0)
    assert on.all()
    assert disc[:, 1].tolist() == [MODE_STAND] * 2                 # walking -> stop
    assert disc[:, 0].tolist() == [ARM_AIM] * 2                    # not settled: raise the sights, no shot
    a = cont[:, 2]                                                 # turn left by the error in one step
    assert torch.allclose(a * a.abs() * 9.0 * 0.1, ye, atol=1e-5)
    assert (cont[:, :2] == 0).all()
    # aligned, sights up, held still: fire
    ob2 = _ob(ahead=20.0, left=0.0, mode=MODE_STAND, sights=1.0, still_s=1.5)
    ob2["self"][:, 8] = area_targets(ob2)[1] / 0.2618              # look pitch already on the chest
    _, disc2, on2 = g(ob2, cont0, disc0, eps=1.0)
    assert on2.all() and disc2[:, 0].tolist() == [ARM_TRIGGER] * 2


def test_guide_starts_only_at_a_new_opportunity_and_never_at_eps_0():
    g = AimGuide(2, "cpu")
    c, d = torch.zeros(2, 5), torch.zeros(2, 2, dtype=torch.long)
    _, d1, on = g(_ob(), c, d, eps=0.0)
    assert not on.any() and torch.equal(d1, d)                     # policy actions untouched
    _, _, on = g(_ob(), c, d, eps=1.0)                             # same opportunity continues: no new start
    assert not on.any()
    far = _ob(ahead=-20.0)                                         # behind: no opportunity
    g(far, c, d, eps=1.0)
    _, _, on = g(_ob(), c, d, eps=1.0)                             # a new one: taken over
    assert on.all()
    g.reset_rows(torch.tensor([True, False]))
    assert g.on.tolist() == [False, True]


def test_only_guided_segments_with_a_hit_are_imitated():
    T, R = 6, 3
    sc = torch.zeros(T, R, dtype=torch.bool)
    sc[0:3, 0] = True                                              # row 0: segment with a hit at t = 2
    sc[1:4, 1] = True                                              # row 1: segment without a hit
    sc[0:2, 2] = True                                              # row 2: a missed segment, then a hit one
    sc[3:6, 2] = True
    rw = torch.zeros(T, R)
    rw[2, 0] = 0.1
    rw[1, 1] = 0.01
    rw[5, 2] = 1.1
    im = imitate_mask(sc, rw, torch.ones(T, R, dtype=torch.bool))
    assert im[:, 0].tolist() == [True, True, True, False, False, False]
    assert not im[:, 1].any()
    assert im[:, 2].tolist() == [False, False, False, True, True, True]


def test_guide_rearms_during_a_long_opportunity():
    ob, c, d = _ob(n=1), torch.zeros(1, 5), torch.zeros(1, 2, dtype=torch.long)
    old = AimGuide(1, "cpu", max_steps=3)
    on_old = [bool(old(ob, c, d, eps=1.0)[2]) for _ in range(12)]
    assert on_old == [True] * 3 + [False] * 9                          # one segment per opportunity
    g = AimGuide(1, "cpu", max_steps=3, rearm=4)
    on = [bool(g(ob, c, d, eps=1.0)[2]) for _ in range(12)]
    assert on == [True] * 3 + [False] * 4 + [True] * 3 + [False] * 2   # a new chance 4 steps after the segment ended
    g0 = AimGuide(1, "cpu", max_steps=3, rearm=4)
    assert not any(bool(g0(ob, c, d, eps=0.0)[2]) for _ in range(12))


def test_aim_labels_offsets_view_and_lined_up():
    from swarmfront_rl.ego.guide import aim_aux_loss, aim_labels
    ob = _ob(n=3, ahead=20.0, left=5.0)
    ob["task"][:, 3] = 0.0                                         # area radius 0: the labels don't use the area
    ob["ent"][2, 0, 1] = 0.0                                       # row 2: dead ahead
    ob["self"][2, 8] = area_targets(ob)[1][2] / 0.2618             # ... and pitched onto the chest
    ob["arm"] = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]])  # row 1: sights up (40 x 20 deg view)
    lbl = aim_labels(ob)
    yaw = math.degrees(math.atan2(5.0, 20.0))                      # 14 deg left
    assert abs(lbl[0, 0].item() * 10 - yaw) < 1e-3 and lbl[0, 2] == 1 and lbl[0, 3] == 0
    assert lbl[1, 2] == 1                                          # 14 deg is inside the sights' 20 deg half-width
    assert lbl[2, 2] == 1 and lbl[2, 3] == 1 and abs(lbl[2, 0]) < 1e-6
    far = _ob(n=1, ahead=20.0, left=12.0)                          # 31 deg: in the hip view, not with the sights up
    far["arm"] = torch.tensor([[1.0, 1.0]])
    assert aim_labels(far)[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    good = torch.cat([lbl[:, :2], (lbl[:, 2:] * 2 - 1) * 10], -1)  # a perfect prediction: ~0 loss
    assert aim_aux_loss(good, lbl).max() < 1e-3
    assert (aim_aux_loss(torch.zeros_like(lbl), lbl) > 0.1).all()


def test_guide_turns_at_the_scaled_rate_with_the_sights_up():
    ob = _ob(n=1, ahead=20.0, left=0.5, mode=MODE_STAND, sights=1.0)
    ye = area_targets(ob)[0]
    g = AimGuide(1, "cpu", settle_s=0.0, ads_turn_scale=1.0 / 6.0)
    cont, _, _ = g(ob, torch.zeros(1, 5), torch.zeros(1, 2, dtype=torch.long), eps=1.0)
    a = cont[:, 2]
    assert torch.allclose(a * a.abs() * 9.0 * 0.1 / 6.0, ye, atol=1e-5)   # lands on it at the fine rate
