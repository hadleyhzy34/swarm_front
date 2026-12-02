"""Belief tokens (ego/belief_map.py, ego/belief_policy.py; M3 E6, px8)."""
import math

import torch

import swarmfront as sf
from swarmfront_rl.ego.belief import BeliefTracker
from swarmfront_rl.ego.belief_map import (COARSE, FINE, N_OUT, TASK_CHANNELS, MapTargets, cell_centres, map_loss,
                                          patch_index, to_frame, to_world, token_centres, unpack)
from swarmfront_rl.ego.belief_policy import N_FINE, N_TOK, TAIL, BeliefPolicy, shift_tokens
from swarmfront_rl.ego.obs import EMB_F, EN, REL_F, SELF_F, TASK_F, VERBS
from swarmfront_rl.ego.render import CH, N_CH, ViewConfig

WH = (320.0, 320.0)


def test_frames_and_grids():
    fr = torch.tensor([[100.0, 50.0, 0.7]])
    p = torch.tensor([[[130.0, 80.0]]])
    assert torch.allclose(to_world(fr, to_frame(fr, p)), p, atol=1e-4)
    pi = patch_index(FINE, torch.tensor([[3.0, -1.0]]))
    assert pi.tolist() == [[0, -1]]
    c = cell_centres(FINE, pi)
    assert c.shape == (1, 40, 40, 2)
    assert torch.allclose(c[0, 0, 0], torch.tensor([-40.0 + 1.0, -48.0 + 1.0]))     # first patch = agent's - 5
    tc = token_centres(FINE, pi)
    assert tc.shape == (1, 100, 2) and torch.allclose(tc[0, 1] - tc[0, 0], torch.tensor([8.0, 0.0]))  # row-major y, x
    assert torch.allclose(tc[0, 10] - tc[0, 0], torch.tensor([0.0, 8.0]))


def test_tokens_shift_with_the_agents_patch():
    P = 3
    tok = torch.arange(9.0)[None, :, None]                       # token (i, j) holds i * 3 + j
    out = shift_tokens(tok, P, torch.tensor([[1, 0]]))           # moved one patch along x: what was at j + 1 is at j
    assert out[0, :, 0].tolist() == [1, 2, 0, 4, 5, 0, 7, 8, 0]
    out = shift_tokens(tok, P, torch.tensor([[0, -1]]))          # one patch back along y
    assert out[0, :, 0].tolist() == [0, 0, 0, 0, 1, 2, 3, 4, 5]


def _ob(n=1, x=100.0, y=100.0, h=0.0, anchor=(60.0, 0.0), verb="move_to"):
    me = torch.zeros(n, SELF_F)
    me[:, 0], me[:, 3], me[:, 22] = 1.55 / 1.5, 1.0, 1.0
    task = torch.zeros(n, TASK_F)
    task[:, 0], task[:, 1], task[:, 3] = anchor[0], anchor[1], 0.5
    return {"pose": torch.tensor([[x, y, h, 0.0]]).expand(n, 4).clone(), "self": me, "self_rel": torch.zeros(n, REL_F),
            "embod": torch.rand(n, EMB_F), "type": torch.ones(n, dtype=torch.long),
            "task_verb": torch.full((n,), VERBS.index(verb)), "task": task,
            "mode": torch.nn.functional.one_hot(torch.full((n,), 3), 6).float(), "arm": torch.zeros(n, 2),
            "ent": torch.zeros(n, 4, 16), "ent_mask": torch.zeros(n, 4, dtype=torch.bool),
            "agent": torch.ones(n, dtype=torch.bool)}


def _view(n=1, depth_m=10.0):
    v = torch.zeros(n, N_CH, 48, 96)
    v[:, CH["depth"]] = math.log1p(depth_m) / math.log1p(ViewConfig().depth_scale)
    return v


def _mates(n=1, k=16):
    return (torch.zeros(n, k, 2), torch.zeros(n, k), torch.zeros(n, k, 3), torch.zeros(n, k, dtype=torch.bool))


def test_policy_steps_keeps_its_frame_and_shifts_the_belief():
    torch.manual_seed(0)
    pol = BeliefPolicy(3, critic="own", actions="crosshair", mode_bonus=4.0, state_std=True, simple_sights=True)
    h = pol.initial_state(1, "cpu")
    ob = _ob()
    crops = {"view": _view(), "mates": _mates(k=0)}
    cont, disc, lp, v, h = pol.act(ob, crops, h)
    assert h.shape == (1, N_TOK * 128 + TAIL) and h[0, -1] == 1.0
    assert torch.allclose(h[0, -TAIL:-TAIL + 3], torch.tensor([100.0, 100.0, 0.0]))     # spawn frame
    tok = pol.tokens_of(h)[0, :N_FINE].clone()
    ob2 = _ob(x=108.0)                                                                 # one fine patch ahead (+x)
    fr = pol.frame_of(ob2["pose"], h)
    assert torch.allclose(fr["odo"], torch.tensor([[8.0, 0.0, 0.0]])) and (fr["pf"] - fr["opf"]).tolist() == [[1, 0]]
    shifted = shift_tokens(tok[None], FINE.patches, fr["pf"] - fr["opf"])[0]
    assert torch.equal(shifted[0], tok[1]) and not shifted[9].any()                    # the last column is new
    _, _, _, _, h2 = pol.act(ob2, crops, h)
    assert h2[0, -TAIL + 6:-TAIL + 8].tolist() == [1.0, 0.0]
    h3 = h2 * 0                                                                        # a reset: new frame
    _, _, _, _, h3 = pol.act(_ob(x=200.0), crops, h3)
    assert torch.allclose(h3[0, -TAIL:-TAIL + 3], torch.tensor([200.0, 100.0, 0.0]))


def test_decoder_places_each_tokens_cells():
    torch.manual_seed(0)
    pol = BeliefPolicy(3, critic="own", actions="crosshair")
    dec = pol.bel.dec["fine"]
    with torch.no_grad():
        dec.weight.zero_()
        dec.bias.zero_()
        dec.weight[0::N_OUT["fine"], 0] = 1.0                           # channel 0 of every cell = feature 0
        tok = torch.zeros(1, N_TOK, 128)
        tok[0, :, 0] = torch.arange(N_TOK).float()
        out = pol.bel.decode(tok)["fine"][0, 0]
    i, j = torch.meshgrid(torch.arange(40), torch.arange(40), indexing="ij")
    assert torch.equal(out, ((i // 4) * 10 + j // 4).float())


def test_map_targets_terrain_units_task():
    """Fine grid: terrain (walls, hedges as classes), every live unit at its true position with its velocity (seen or
    not; the look age only for readouts), no task. Coarse grid: terrain and the instruction only, no units."""
    from swarmfront_rl.ego.belief_map import CLASSES, N_CLS, VEL_STEP, unit_counts, unit_readout
    names = sf.body_static_layer_names()
    st = torch.zeros(len(names), 160, 160)
    st[1] = 1.0
    st[names.index("building_height")][50, 52] = 0.6                # a 6 m building at x 104-106, y 100-102
    st[names.index("wall_height")][48, 52] = 0.75                   # a 1.5 m wall at x 104-106, y 96-98
    st[names.index("hedge_height")][48, 51] = 0.75                  # a hedge just left of it (x 102-104)
    R, rows = 4, torch.tensor([0])
    tr = BeliefTracker(R, (160, 160), WH, "cpu")
    ob = _ob(anchor=(200.0, 0.0))                                   # goal 200 m ahead: outside both grids
    tr.update(rows, {"pose": ob["pose"], "arm": ob["arm"], "ent": ob["ent"], "ent_mask": ob["ent_mask"]},
              _view(depth_m=12.0))
    ents = torch.zeros(5, 13)
    ents[:, EN["alive"]] = 1.0
    ents[0, EN["x"]], ents[0, EN["y"]], ents[0, EN["team"]] = 110.0, 100.5, 1.0     # an enemy, seen, walking +y
    ents[0, EN["vel_y"]] = 1.5
    ents[1, EN["x"]], ents[1, EN["y"]], ents[1, EN["team"]] = 130.0, 130.0, 1.0     # an enemy, never seen
    ents[2, EN["x"]], ents[2, EN["y"]] = 100.0, 120.0                                # a teammate 20 m left
    ents[3, EN["x"]], ents[3, EN["y"]] = 100.0, 100.0                                # the agent itself
    ents[4, EN["x"]], ents[4, EN["y"]], ents[4, EN["alive"]] = 90.0, 90.0, 0.0      # a dead teammate
    mt = MapTargets(R, 5, "cpu")
    mt.see(rows, torch.tensor([[0, -1]] + [[-1, -1]] * 3), 0)
    frame = torch.tensor([[100.0, 100.0, 0.0]])
    pidx = {FINE: patch_index(FINE, torch.zeros(1, 2)), COARSE: patch_index(COARSE, torch.zeros(1, 2))}
    args = (rows, frame, pidx, tr, 0, st, WH, ents, torch.tensor([False]), torch.tensor([[100.0, 100.0]]),
            ob["task_verb"])
    tg = mt.build(*args, torch.tensor([[300.0, 100.0]]), torch.tensor([5.0]))
    f = unpack(tg["fine_a"], tg["fine_b"])
    cell = lambda x, y: (int((y + 40.0) // 2), int((x + 40.0) // 2))   # episode-frame metres -> fine cell
    assert CLASSES[f["cls"][0][cell(5.0, 1.0)]] == "building" and f["height"][0][cell(5.0, 1.0)] == 6.0
    assert CLASSES[f["cls"][0][cell(5.0, -3.0)]] == "wall" and CLASSES[f["cls"][0][cell(3.0, -3.0)]] == "hedge"
    assert f["age"][0][cell(5.0, 1.0)] == 1 and f["age"][0][cell(-20.0, 0.0)] == 0    # in view now / never looked at
    assert f["enemy"][0][cell(10.0, 0.5)] == 1 and f["enemy"][0][cell(30.0, 30.0)] == 1 and f["enemy"].sum() == 2
    assert f["uage"][0][cell(10.0, 0.5)] == 0 and f["uage"][0][cell(30.0, 30.0)] == 3  # seen now / never seen
    assert f["mate"][0][cell(0.0, 20.0)] == 1 and f["mate"].sum() == 1              # not itself, not the dead one
    o = tg["fine_o"][0].float() / 255.0                                           # the enemy at (10, 0.5) m: in its
    assert abs(o[2][cell(10.0, 0.5)]) < 0.01 and abs(o[3][cell(10.0, 0.5)] - 0.25) < 0.01   # cell at x 0, y 1/4
    v = tg["fine_v"][0].float() * VEL_STEP
    assert abs(v[3][cell(10.0, 0.5)] - 1.5) < 1e-6 and v[2][cell(10.0, 0.5)] == 0   # enemy velocity, episode frame
    c = unpack(tg["coarse_a"], tg["coarse_b"])
    assert c["enemy"].sum() == 0 and c["mate"].sum() == 0                         # no units on the coarse grid
    assert c["area"].sum() == 0                                                   # 200 m: outside, no marker
    c2 = unpack(*(lambda t: (t["coarse_a"], t["coarse_b"]))(mt.build(*args, torch.tensor([[160.0, 100.0]]),
                                                                       torch.tensor([5.0]))))
    assert c2["area"].sum() > 0                                                   # 60 m: its area is drawn
    for g, a_, b_ in (("fine", tg["fine_a"], tg["fine_b"]), ("coarse", tg["coarse_a"], tg["coarse_b"])):
        loss, parts = map_loss(torch.zeros(1, N_OUT[g], *a_.shape[1:]), a_, b_, ob["task_verb"], g,
                               tg["fine_v"] if g == "fine" else None)
        assert torch.isfinite(loss).all()
        assert set(parts) == ({"terrain", "height", "mate", "enemy", "mate_vel", "enemy_vel"} if g == "fine" else
                              {"terrain", "height", "task"})
    # the velocity loss: a confident right answer beats an unsure one, an unsure one beats a confident wrong one
    from swarmfront_rl.ego.belief_map import unit_velocity_nll
    occ = f["enemy"] > 0
    vt = v[2:4][None]
    nll = lambda vh, s: unit_velocity_nll(vh, torch.full_like(occ, s, dtype=torch.float), vt, occ).item()
    assert nll(vt, -3.0) < nll(vt, 1.0) < nll(vt + 3.0, -3.0)
    r = unit_readout(unit_counts(torch.zeros(1, N_OUT["fine"], 40, 40), tg["fine_a"], tg["fine_b"], tg["fine_v"]))
    assert abs(r["enemy_p_occ"] - 0.5) < 1e-6 and r["enemy_age3_p"] == 0.5 and r["enemy_still"] > 0
    assert TASK_CHANNELS.index("move_to") == 3 and N_CLS == 7


def test_balanced_losses_weigh_rare_positives_and_classes_like_the_rest():
    """One positive among 1599 negatives: 'always empty' costs half the loss (the positive side), a right map ~0.
    Terrain: a rare class counts as much as a common one."""
    from swarmfront_rl.ego.belief_map import balanced_bce, balanced_ce
    tgt = torch.zeros(1, 40, 40)
    tgt[0, 7, 9] = 1.0
    m = torch.ones_like(tgt, dtype=torch.bool)
    empty = torch.full_like(tgt, -8.0)
    right = torch.where(tgt > 0, 8.0, -8.0)
    assert balanced_bce(empty, tgt, m).item() > 3.9 and balanced_bce(right, tgt, m).item() < 1e-3
    assert balanced_bce(empty, torch.zeros_like(tgt), m).item() < 1e-3           # no positives: that side left out
    cls = torch.zeros(1, 40, 40, dtype=torch.long)
    cls[0, 0, 0] = 5                                                             # one wall cell among open ground
    all_open = torch.zeros(1, 7, 40, 40)
    all_open[:, 0] = 8.0
    assert balanced_ce(all_open, cls, m).item() > 3.9                             # the wall class is half (ce ~8 / 2)


def test_attention_point_summary_gives_the_attended_inputs_mean_ground_point():
    """With equal attention (zero query / key weights) the summary is the mean of the inputs that have a point, its
    mass their share; inputs without a point (body, unit type) don't move it."""
    from swarmfront_rl.ego.belief_policy import Attention, attend_points
    torch.manual_seed(0)
    att = Attention(16, 4)
    with torch.no_grad():
        for lin in (att.q, att.k):
            lin.weight.zero_()
            lin.bias.zero_()
    q, kv = torch.randn(1, 2, 16), torch.randn(1, 4, 16)
    pts = torch.tensor([[[2.0, 0.0], [4.0, 2.0], [99.0, 99.0], [0.0, 0.0]]])
    has = torch.tensor([[True, True, False, False]])
    _, mean_pt, mass, upt = attend_points(att, q, kv, torch.zeros(1, 4, 2, 4), pts, has)
    assert upt is None
    _, _, _, (umean, umass) = attend_points(att, q, kv, torch.zeros(1, 4, 2, 4), pts, has,
                                            torch.tensor([[False, True, False, False]]))
    assert torch.allclose(umean, torch.tensor([4.0, 2.0]).expand(1, 2, 4, 2), atol=1e-5)    # the unit input only
    assert torch.allclose(umass, torch.full((1, 2, 4), 0.25), atol=1e-5)
    assert torch.allclose(mean_pt, torch.tensor([3.0, 1.0]).expand(1, 2, 4, 2), atol=1e-5)
    assert torch.allclose(mass, torch.full((1, 2, 4), 0.5), atol=1e-5)


def test_no_teammates_are_shared_now():
    from swarmfront_rl.ego.belief_policy import nearest_mates
    xy, h, st, pres = nearest_mates(torch.zeros(4, 4), torch.ones(4, dtype=torch.bool), torch.zeros(4, 23),
                                    torch.tensor([0]))
    assert xy.shape == (1, 0, 2) and pres.shape == (1, 0)


def test_decoder_grows_new_channels_and_keeps_the_old_ones():
    from swarmfront_rl.ego.belief_policy import grow_decoder
    old, new = torch.randn(16 * 3, 8), torch.zeros(16 * 5, 8)
    g = grow_decoder("bel.dec.fine.weight", old, new).view(16, 5, 8)
    assert torch.equal(g[:, :3], old.view(16, 3, 8)) and not g[:, 3:].any()
    b = grow_decoder("bel.dec.fine.bias", torch.ones(48), torch.zeros(80)).view(16, 5)
    assert (b[:, :3] == 1).all() and (b[:, 3:] == 0).all()
    assert grow_decoder("bel.block.geo.weight", None, new) is new


def test_view_tokens_place_a_unit_at_its_own_pixels():
    """A token whose pixels are mostly ground at 10 m but show a soldier at 20 m: the ground point says ~10 m, the
    unit point 20 m along the soldier's column."""
    from swarmfront_rl.ego.belief_policy import view_ground
    cfg = ViewConfig()
    v = _view(depth_m=10.0)
    col = 50                                                        # pixel column 50: token column 6
    v[0, CH["depth"], 20:24, col] = math.log1p(20.0) / math.log1p(cfg.depth_scale)
    v[0, CH["enemy"], 20:24, col] = 1.0
    gp, has, up, cov = view_ground(v, torch.tensor([False]))
    tok = 2 * 12 + 6                                                # rows 16-23, columns 48-55
    az = cfg.hip_half_h * (1 - 2 * (col + 0.5) / 96)
    assert cov[0, tok] > 0 and cov[0, 0] == 0
    assert abs(gp[0, tok].norm().item() - 10.0) < 1.5
    assert torch.allclose(up[0, tok], torch.tensor([20.0 * math.cos(az), 20.0 * math.sin(az)]), atol=1e-3)


def test_seen_labels_keep_only_units_this_agent_has_seen():
    import swarmfront_rl.ego.belief_map as bm
    names = sf.body_static_layer_names()
    st = torch.zeros(len(names), 160, 160)
    st[1] = 1.0
    R, rows = 4, torch.tensor([0])
    tr = BeliefTracker(R, (160, 160), WH, "cpu")
    ob = _ob()
    tr.update(rows, {"pose": ob["pose"], "arm": ob["arm"], "ent": ob["ent"], "ent_mask": ob["ent_mask"]}, _view(depth_m=12.0))
    ents = torch.zeros(3, 13)
    ents[:, EN["alive"]] = 1.0
    ents[0, EN["x"]], ents[0, EN["y"]], ents[0, EN["team"]] = 110.0, 100.5, 1.0     # seen enemy
    ents[1, EN["x"]], ents[1, EN["y"]], ents[1, EN["team"]] = 130.0, 130.0, 1.0     # never-seen enemy
    ents[2, EN["x"]], ents[2, EN["y"]] = 100.0, 120.0                                # never-seen teammate
    mt = MapTargets(R, 3, "cpu")
    mt.see(rows, torch.tensor([[0, -1]] + [[-1, -1]] * 3), 0)
    pidx = {FINE: patch_index(FINE, torch.zeros(1, 2)), COARSE: patch_index(COARSE, torch.zeros(1, 2))}
    old = bm.UNIT_TARGETS
    try:
        bm.UNIT_TARGETS = "seen"
        tg = mt.build(rows, torch.tensor([[100.0, 100.0, 0.0]]), pidx, tr, 0, st, WH, ents, torch.tensor([False]),
                      torch.tensor([[100.0, 100.0]]), ob["task_verb"], torch.tensor([[160.0, 100.0]]),
                      torch.tensor([5.0]))
    finally:
        bm.UNIT_TARGETS = old
    f = unpack(tg["fine_a"], tg["fine_b"])
    assert f["enemy"].sum() == 1 and f["mate"].sum() == 0


def test_sights_up_rows_take_their_noise_from_their_own_head():
    torch.manual_seed(0)
    kw = dict(critic="own", actions="crosshair", mode_bonus=4.0, state_std=True, simple_sights=True)
    old = BeliefPolicy(3, **kw)
    with torch.no_grad():
        old.std_head.weight.normal_(0, 0.01)
    pol = BeliefPolicy(3, ads_std=True, **kw)
    from swarmfront_rl.ego.belief_policy import load_compat
    redone = load_compat(pol, old.state_dict())
    assert set(redone) == {"std_ads.weight", "std_ads.bias"}
    assert torch.equal(pol.std_ads.weight, old.std_head.weight)              # starts as the loaded std_head
    ob = _ob(n=2)
    ob["arm"][1, 1] = 1.0                                                     # row 1: sights up
    f = torch.randn(2, 512)
    _, s0, _, _ = pol.heads(f, None, ob)
    with torch.no_grad():
        pol.std_ads.bias -= 1.0
    _, s1, _, _ = pol.heads(f, None, ob)
    assert torch.equal(s0[0], s1[0])                                          # sights down: std_head
    assert torch.allclose(s1[1], s0[1] * math.exp(-1.0), rtol=1e-4)          # sights up: std_ads


def test_unit_slots_predict_with_their_velocity_when_nothing_is_seen():
    torch.manual_seed(0)
    from swarmfront_rl.ego.belief_policy import DT, SLOT_F
    pol = BeliefPolicy(3, critic="own", actions="crosshair", mode_bonus=4.0, state_std=True, slots=4)
    assert pol.state_size == N_TOK * 128 + 4 * (128 + SLOT_F) + TAIL
    crops = {"view": _view(), "mates": _mates(k=0)}
    _, _, _, _, h = pol.act(_ob(), crops, pol.initial_state(1, "cpu"))
    st, sx = pol.slots_of(h)
    assert st.shape == (1, 4, 128) and sx.shape == (1, 4, SLOT_F)
    assert torch.allclose(sx[0, :, 0:2], torch.zeros(4, 2), atol=1e-5)               # new episode: at the spawn
    assert (sx[0, :, 6] < 0).all()                                                    # and free
    h = h.clone()
    o = N_TOK * 128 + 4 * 128
    h[0, o:o + 4 * SLOT_F].view(4, SLOT_F)[:, 2:4] = torch.tensor([3.0, -1.0])        # a velocity (m/s)
    _, _, _, _, h2 = pol.act(_ob(), crops, h)                                         # no unit in view
    p = pol.slots_of(h2)[1][0, :, 0:2]
    assert torch.allclose(p, torch.tensor([3.0, -1.0]) * DT, atol=1e-4)               # p + v DT (no correction)
    f = pol.readout(_ob(), crops["view"], h2, pol.frame_of(_ob()["pose"], h2) | {"centres": pol.centres(
        pol.frame_of(_ob()["pose"], h2))})
    assert f.shape == (1, 512)


def test_slot_targets_keep_a_unit_on_its_slot_and_give_new_units_free_slots():
    from swarmfront_rl.ego.belief_map import SLOT_T
    R, rows, K = 2, torch.tensor([0]), 3
    ents = torch.zeros(4, 13)
    ents[:, EN["alive"]] = 1.0
    ents[0, EN["x"]], ents[0, EN["y"]] = 100.0, 100.0                                 # the agent itself
    ents[1, EN["x"]], ents[1, EN["y"]], ents[1, EN["team"]] = 110.0, 100.0, 1.0       # enemy
    ents[2, EN["x"]], ents[2, EN["y"]], ents[2, EN["vel_x"]] = 100.0, 120.0, 2.0      # teammate, moving
    ents[3, EN["x"]], ents[3, EN["y"]] = 100.0, 190.0                                 # teammate out of the window
    mt = MapTargets(R, 4, "cpu", slots=K)
    frame = torch.tensor([[100.0, 100.0, 0.0]])
    me = torch.tensor([[100.0, 100.0]])
    mt.see(rows, torch.tensor([[1, 2, 3]] + [[-1, -1, -1]]), 0, ents)
    pred = torch.zeros(1, K, 9)
    pred[0, 0, 0:2] = torch.tensor([0.0, 19.0])                                       # slot 0 nearest the teammate
    pred[0, 2, 0:2] = torch.tensor([9.0, 1.0])                                        # slot 2 nearest the enemy
    tg = mt.slot_targets(rows, frame, pred, ents, torch.tensor([False]), me, 0)
    assert tg.shape == (1, K, SLOT_T)
    assert mt.assign[0].tolist() == [2, -1, 1]
    assert tg[0, 0, 0] == 1 and tg[0, 0, 1] == 0 and tg[0, 2, 1] == 1 and tg[0, 1, 0] == 0
    assert torch.allclose(tg[0, 0, 4:6], torch.tensor([2.0, 0.0]))
    ents[2, EN["x"]] = 130.0                                                          # the teammate moves out of sight
    pred[0, 1, 0:2] = torch.tensor([30.0, 20.0])                                      # another slot is nearer now
    pred[0, :, 6] = 3.0                                                               # slots held (existence > 0)
    tg = mt.slot_targets(rows, frame, pred, ents, torch.tensor([False]), me, 20)
    assert mt.assign[0].tolist() == [2, -1, 1]                                        # still on slot 0 (held)
    assert tg[0, 0, 6] == 20 and torch.allclose(tg[0, 0, 7:9], torch.tensor([0.0, 20.0]))   # look age, last seen
    ents[1, EN["alive"]] = 0.0                                                        # the enemy dies: slot 2 freed
    tg = mt.slot_targets(rows, frame, pred, ents, torch.tensor([False]), me, 21)
    assert mt.assign[0].tolist() == [2, -1, -1] and tg[0, 2, 0] == 0
    pred[0, 0, 6] = -1.0                                                              # slot 0 dropped, 30 m off:
    mt.slot_targets(rows, frame, pred, ents, torch.tensor([False]), me, 22)           # its label goes to slot 1,
    assert mt.assign[0].tolist() == [-1, 2, -1]                                       # which is near the unit


def test_a_unit_in_view_starts_a_slot_at_its_unit_point_and_the_slot_keeps_it():
    torch.manual_seed(0)
    pol = BeliefPolicy(3, critic="own", actions="crosshair", mode_bonus=4.0, state_std=True, slots=4)
    view = _view(depth_m=30.0)
    view[:, CH["enemy"], 20:28, 44:52] = 1.0                                    # a soldier ~10 m ahead
    view[:, CH["depth"], 20:28, 44:52] = math.log1p(10.0) / math.log1p(ViewConfig().depth_scale)
    crops = {"view": view, "mates": _mates(k=0)}
    _, _, _, _, h = pol.act(_ob(), crops, pol.initial_state(1, "cpu"))
    p = pol.slots_of(h)[1][0, :, 0:2]
    near = ((p - torch.tensor([10.0, 0.0])) ** 2).sum(-1).sqrt()
    assert (near < 1.5).sum() == 1 and near[0] < 1.5                            # one slot (the first free one) there
    o = N_TOK * 128 + 4 * 128
    h = h.clone()
    h[0, o + 6] = 3.0                                                            # it exists (held)
    _, _, _, _, h2 = pol.act(_ob(), crops, h)
    p2 = pol.slots_of(h2)[1][0, :, 0:2]
    near2 = ((p2 - torch.tensor([10.0, 0.0])) ** 2).sum(-1).sqrt()
    assert (near2 < 1.5).sum() == 1 and near2[0] < 1.5                          # explained: no second slot


def test_slot_labels_wait_for_a_slot_near_the_unit_and_follow_a_restart():
    R, rows, K = 1, torch.tensor([0]), 2
    ents = torch.zeros(2, 13)
    ents[:, EN["alive"]] = 1.0
    ents[0, EN["x"]], ents[0, EN["y"]] = 100.0, 100.0                                 # the agent
    ents[1, EN["x"]], ents[1, EN["y"]] = 120.0, 100.0                                 # a teammate 20 m ahead
    mt = MapTargets(R, 2, "cpu", slots=K)
    frame, me = torch.tensor([[100.0, 100.0, 0.0]]), torch.tensor([[100.0, 100.0]])
    mt.see(rows, torch.tensor([[1]]), 0, ents)
    pred = torch.zeros(1, K, 9)                                                       # both slots at the agent
    mt.slot_targets(rows, frame, pred, ents, torch.tensor([False]), me, 0)
    assert mt.assign[0].tolist() == [-1, -1]                                          # none near: unlabelled
    pred[0, 1, 0:2] = torch.tensor([19.0, 0.5])
    mt.slot_targets(rows, frame, pred, ents, torch.tensor([False]), me, 1)
    assert mt.assign[0].tolist() == [-1, 1]
    pred[0, 1, 8] = 1.0                                                               # the model restarted slot 1
    pred[0, 1, 0:2] = torch.tensor([-15.0, 0.0])
    pred[0, 0, 0:2] = torch.tensor([20.0, 1.0])
    mt.slot_targets(rows, frame, pred, ents, torch.tensor([False]), me, 2)
    assert mt.assign[0].tolist() == [1, -1]                                           # the label moved with it
