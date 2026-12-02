"""First-person renderer (ego/render.py): geometry on synthetic maps."""
import math

import pytest
import torch

from swarmfront_rl.ego.render import CH, KINDS, SURFACES, Geometry, ViewConfig, render

CELL, NC = 2.0, 50            # 100 m x 100 m flat grass world
CFG = ViewConfig()


def flat(**cells):
    """Static layers [12, NC, NC]: ground 0, grass; cells: layer name -> list of (ix, iy, value)."""
    L = torch.zeros(12, NC, NC)
    L[1] = 1.0                                                   # grass
    idx = {"building": 8, "canopy": 9, "wall": 10, "hedge": 11}
    for name, items in cells.items():
        for ix, iy, v in items:
            L[idx[name], iy, ix] = v
            if name == "building":
                L[1, iy, ix], L[6, iy, ix] = 0.0, 1.0
    return Geometry(L, (NC * CELL, NC * CELL))


def cam(n=1, x=20.0, y=50.0, z=1.35, yaw=0.0, pitch=0.0, ads=False):
    f = lambda v: torch.full((n,), float(v))                     # noqa: E731
    return {"x": f(x), "y": f(y), "z": f(z), "yaw": f(yaw), "pitch": f(pitch), "ads": torch.full((n,), ads)}


def units(pts, enemy=True, height=1.7):
    """pts: list of (x, y) for one agent -> unit dict [1, K]."""
    K = len(pts)
    t = lambda vals: torch.tensor([vals], dtype=torch.float32)  # noqa: E731
    return {"x": t([p[0] for p in pts]), "y": t([p[1] for p in pts]), "z": torch.zeros(1, K),
            "height": torch.full((1, K), height), "radius": torch.full((1, K), 0.5),
            "heading": torch.zeros(1, K), "aim": torch.zeros(1, K), "vx": torch.zeros(1, K), "vy": torch.zeros(1, K),
            "mask": torch.ones(1, K, dtype=torch.bool), "enemy": torch.full((1, K), enemy),
            "kind": torch.full((1, K), KINDS.index("infantry"))}


def centroid(a):
    """Coverage-weighted (column, row) centre of a [H, W] map, in pixels (pixel centres at i + 0.5)."""
    H, W = a.shape
    s = a.sum()
    cx = (a.sum(0) * (torch.arange(W) + 0.5)).sum() / s
    cy = (a.sum(1) * (torch.arange(H) + 0.5)).sum() / s
    return float(cx), float(cy)


def test_unit_dead_ahead_is_centred():
    p = render(flat(), cam(), units([(30.0, 50.0)]))[0]
    a = p[CH["enemy"]]
    assert a.sum() > 0
    cx, cy = centroid(a)
    assert abs(cx - CFG.width / 2) < 0.05
    # rows: top atan(0.35/10), bottom atan(-1.35/10); 0.8 deg/px vertically at hip (60 deg / 48)
    deg_px = math.degrees(2 * CFG.hip_half_v) / CFG.height
    top = CFG.height / 2 - math.degrees(math.atan(0.35 / 10)) / deg_px
    bot = CFG.height / 2 - math.degrees(math.atan(-1.35 / 10)) / deg_px
    assert abs(cy - (top + bot) / 2) < 0.6
    assert p[CH["friend"]].sum() == 0


def test_sub_pixel_bearing_and_ads_zoom():
    def cx(bearing_deg, ads):
        b = math.radians(bearing_deg)
        p = render(flat(), cam(ads=ads), units([(20 + 15 * math.cos(b), 50 + 15 * math.sin(b))]))[0]
        return centroid(p[CH["enemy"]])[0]
    hip_px = CFG.width / math.degrees(2 * CFG.hip_half_h)        # 0.8 px per degree
    ads_px = CFG.width / math.degrees(2 * CFG.ads_half_h)        # 2.4 px per degree
    assert cx(5.0, False) == pytest.approx(CFG.width / 2 - 5 * hip_px, abs=0.1)   # left = positive bearing
    assert cx(5.0, True) == pytest.approx(CFG.width / 2 - 5 * ads_px, abs=0.1)
    assert cx(0.0, False) - cx(0.25, False) == pytest.approx(0.25 * hip_px, abs=0.03)  # a quarter degree is visible


def test_building_is_drawn_and_a_seen_unit_is_never_dropped():
    geo = flat(building=[(12, iy, 5.0) for iy in range(20, 30)])  # x 24-26 m, 5 m high, across the line of sight
    p = render(geo, cam(), units([(30.0, 50.0)]))[0]
    mid = CFG.width // 2
    assert p[CH["surf_building"], 2, mid] == 1                 # above the unit: the building face
    d = math.expm1(float(p[CH["depth"], 2, mid]) * math.log1p(CFG.depth_scale))
    assert 3.5 <= d <= 6.0                                       # the face at x = 24 m (the ray is tilted up)
    # the grid hides that unit entirely, but the sight list says it is seen: drawn without the depth test
    assert p[CH["enemy"]].sum() > 0.5


def test_wall_hides_the_lower_part_of_a_unit_behind_it():
    geo = flat(wall=[(14, iy, 1.0) for iy in range(20, 30)])     # x 28-30 m, 1 m wall, 8 m ahead
    open_ = render(flat(), cam(), units([(34.0, 50.0)], height=1.7))[0][CH["enemy"]].sum()
    walled = render(geo, cam(), units([(34.0, 50.0)], height=1.7))[0]
    frac = float(walled[CH["enemy"]].sum() / open_)
    assert 0.2 < frac < 0.8                                      # head and shoulders show above the wall
    assert walled[CH["surf_wall"]].sum() > 0


def test_ground_depth_grows_towards_the_horizon_and_sky_above():
    no_units = {k: v[:, :0] for k, v in units([(30.0, 50.0)]).items()}
    p = render(flat(), cam(), no_units)[0]
    mid = CFG.width // 2
    col = p[CH["depth"], :, mid]
    below = col[CFG.height // 2 + 1:]
    assert bool((below[:-1] >= below[1:] - 1e-6).all())          # nearer towards the bottom
    assert p[CH["surf_sky"], 0, mid] == 1 and p[CH["depth"], 0, mid] == 0
    assert p[CH["surf_grass"], -1, mid] == 1


def test_task_area_marks_ground_and_units_inside():
    task = {"x": torch.tensor([30.0]), "y": torch.tensor([50.0]), "radius": torch.tensor([3.0])}
    p = render(flat(), cam(), units([(30.0, 50.0), (30.0, 60.0)]), task)[0]
    ta, en = p[CH["task_area"]], p[CH["enemy"]]
    assert ta.sum() > 0
    inside_unit = (en > 0.5) & (ta > 0.5)
    assert inside_unit.any()                                     # the unit at the centre is marked
    # the unit 10 m to the left (outside the circle) is not
    left = en.clone()
    left[:, CFG.width // 2 - 2:] = 0
    assert (left > 0.5).any() and not ((left > 0.5) & (ta > 0.5)).any()


def test_unit_cues():
    u = units([(30.0, 50.0)])
    u["heading"][:] = math.pi                                    # facing the agent
    u["aim"][:] = math.pi                                        # weapon at the agent
    u["vy"][:] = 2.5                                             # moving to the agent's left (+y), 0.5 after /5
    p = render(flat(), cam(), u)[0]
    m = p[CH["enemy"]] > 0.99
    assert float(p[CH["facing_me"]][m].mean()) == pytest.approx(1.0, abs=1e-3)
    assert float(p[CH["aim_at_me"]][m].mean()) == pytest.approx(1.0, abs=1e-3)
    assert float(p[CH["motion_across"]][m].mean()) == pytest.approx(0.5, abs=1e-3)
    assert float(p[CH["motion_closing"]][m].abs().mean()) < 1e-3


def test_batch_rows_are_independent():
    c = cam(n=2)
    c["yaw"][1] = math.pi / 2                                    # second agent looks along +y
    u = {k: torch.cat([v, v]) for k, v in units([(30.0, 50.0)]).items()}
    p = render(flat(), c, u)
    assert p[0, CH["enemy"]].sum() > 0 and p[1, CH["enemy"]].sum() == 0   # the unit is behind / outside row 1's view
    assert p.shape == (2, len(CH), CFG.height, CFG.width)
    assert set(SURFACES) >= {"sky", "grass", "building", "wall"}


def forest(x0, x1):
    """Canopy 8 m over cells with x in [x0, x1) m, all y."""
    return [(ix, iy, 8.0) for ix in range(int(x0 / CELL), int(x1 / CELL)) for iy in range(NC)]


def test_inside_a_forest_you_see_under_the_crowns_not_through_the_wood():
    geo = flat(canopy=forest(16, 60))                          # the agent at x = 20 m stands in the wood
    near = units([(22.5, 50.0)])                               # 2.5 m ahead, inside the first two cells
    p = render(geo, cam(), near)[0]
    mid, hor = CFG.width // 2, CFG.height // 2
    assert p[CH["surf_tree"], 0, mid] == 1                     # looking up: crowns
    lg = math.log1p(CFG.depth_scale)
    d = math.expm1(float(p[CH["depth"], hor - 1, mid + 12]) * lg)   # off the unit, just above level
    assert 3.0 <= d <= 6.0                                     # the wood turns opaque ~4 m in
    assert p[CH["surf_grass"], -1, mid] == 1                   # down: the forest floor under the crowns
    assert p[CH["enemy"]].sum() > 0.5                          # a unit 2.5 m in is drawn
    deep = render(geo, cam(), units([(32.0, 50.0)]))[0]        # 12 m in: the wood is opaque, but a unit the sim
    assert deep[CH["enemy"]].sum() > 0.5                       # lists as seen (gap between trees) is still drawn


def test_treeline_seen_from_outside():
    geo = flat(canopy=forest(40, 60))                          # wood from x = 40 m, agent at 20 m
    p = render(geo, cam(), units([(41.0, 50.0)]))[0]           # a unit 1 m inside the treeline: drawn
    mid, hor = CFG.width // 2, CFG.height // 2
    assert p[CH["enemy"]].sum() > 0.2
    assert p[CH["surf_tree"], hor - 2, mid] == 1               # the treeline above the horizon
    lg = math.log1p(CFG.depth_scale)
    assert 19.0 <= math.expm1(float(p[CH["depth"], hor - 6, mid]) * lg) <= 26.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need CUDA")
def test_triton_terrain_matches_the_reference():
    from swarmfront_rl.ego.render_triton import TritonGeometry, terrain
    dev = torch.device("cuda")
    L = torch.zeros(12, NC, NC)
    L[1] = 1.0
    L[0] = torch.linspace(0, 2, NC)[None, :]                     # a slope
    L[8, 20:30, 12] = 5.0                                         # a building
    L[1, 20:30, 12], L[6, 20:30, 12] = 0.0, 1.0
    L[10, 10:40, 16] = 1.0                                        # a wall
    L[9, 30:45, 20:30] = 8.0                                      # a wood
    geo = Geometry(L.to(dev), (NC * CELL, NC * CELL))
    n = 64
    g = torch.Generator().manual_seed(0)
    c = {"x": torch.rand(n, generator=g) * 60 + 10, "y": torch.rand(n, generator=g) * 60 + 20,
         "yaw": torch.rand(n, generator=g) * 6.28, "pitch": (torch.rand(n, generator=g) - 0.5) * 0.4,
         "ads": torch.rand(n, generator=g) < 0.3}
    c = {k: v.to(dev) for k, v in c.items()}
    c["z"] = geo.sample(c["x"], c["y"])[0] + 1.35
    task = {"x": c["x"] + 8, "y": c["y"], "radius": torch.full((n,), 4.0, device=dev)}
    no_units = {k: v[:, :0].expand(n, 0).to(dev) for k, v in units([(0.0, 0.0)]).items()}
    ref = render(geo, c, no_units, task)
    cls, dep, du, tk = terrain(TritonGeometry(geo), c, task)
    rcls = ref[:, CH["surf_sky"]:CH["surf_sky"] + len(SURFACES)].argmax(1)
    assert float((rcls == cls.long()).float().mean()) > 0.999
    lg = math.log1p(CFG.depth_scale)
    rdep = torch.where(ref[:, CH["depth"]] > 0, torch.expm1(ref[:, CH["depth"]] * lg), torch.zeros_like(dep))
    assert float(((rdep - dep).abs() < 0.05).float().mean()) > 0.999
    assert float(((ref[:, CH["task_area"]] > 0.5) == (tk > 0)).float().mean()) > 0.999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need CUDA")
def test_triton_full_view_matches_the_reference():
    from swarmfront_rl.ego.render_triton import TritonGeometry, expand, expand_fast, render_fast
    dev = torch.device("cuda")
    L = torch.zeros(12, NC, NC)
    L[1] = 1.0
    L[8, 20:30, 12] = 5.0
    L[1, 20:30, 12], L[6, 20:30, 12] = 0.0, 1.0
    L[10, 10:40, 16] = 1.0
    L[9, 30:45, 20:30] = 8.0
    geo = Geometry(L.to(dev), (NC * CELL, NC * CELL))
    n, K = 48, 12
    g = torch.Generator().manual_seed(1)
    rnd = lambda *s: torch.rand(*s, generator=g)                  # noqa: E731
    c = {"x": rnd(n) * 30 + 5, "y": rnd(n) * 60 + 20, "yaw": (rnd(n) - 0.5) * 1.0,
         "pitch": (rnd(n) - 0.5) * 0.2, "ads": rnd(n) < 0.3}
    c["z"] = torch.full((n,), 1.35)
    u = {"x": c["x"][:, None] + 5 + rnd(n, K) * 35, "y": c["y"][:, None] + (rnd(n, K) - 0.5) * 40,
         "z": torch.zeros(n, K), "height": torch.where(rnd(n, K) < 0.3, 0.51, 1.7), "radius": torch.full((n, K), 0.5),
         "heading": rnd(n, K) * 6.28, "aim": rnd(n, K) * 6.28, "vx": rnd(n, K) - 0.5, "vy": rnd(n, K) - 0.5,
         "mask": rnd(n, K) < 0.8, "enemy": rnd(n, K) < 0.5, "kind": torch.zeros(n, K, dtype=torch.long)}
    c = {k: v.to(dev) for k, v in c.items()}
    u = {k: v.to(dev) for k, v in u.items()}
    task = {"x": c["x"] + 20, "y": c["y"], "radius": torch.full((n,), 6.0, device=dev)}
    ref = render(geo, c, u, task)
    gb = render_fast(TritonGeometry(geo), c, u, task)
    for fast, tol in ((expand(gb), 0.004), (expand_fast(gb).float(), 0.01)):
        diff = (ref - fast).abs()
        assert float((diff > tol).float().mean()) < 1e-4
    assert ((ref[:, CH["enemy"]] > 0) != (expand(gb)[:, CH["enemy"]] > 0)).float().mean() < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need CUDA")
def test_view_from_the_observation_matches_the_world_render():
    """view.render_view (from obs.build rows only: agent-frame unit tokens, pose, task features) draws the same frames as
    render_fast from the sim's world data, so the PPO update can re-render the views from the stored observations."""
    import numpy as np
    import swarmfront as sf
    from swarmfront_rl.ego.obs import build, static_tensor, to_torch
    from swarmfront_rl.ego.render import geometry_from_env, inputs_from_obs
    from swarmfront_rl.ego.render_triton import TritonGeometry, expand_fast, render_fast
    from swarmfront_rl.ego.train import ROOT
    from swarmfront_rl.ego.view import render_view
    dev = torch.device("cuda")
    sf.load_unit_types(str(ROOT / "game" / "data" / "units"))
    cfg = sf.BodyEnvConfig()
    cfg.units = [("german_rifleman_v1", 64)]
    cfg.random_map = True
    cfg.body_arm = cfg.crosshair = True
    cfg.tasks.p_move_to = 0.5
    env = sf.BodyEnv(cfg, seed=4)
    S = env.layout["slots"]
    cont = np.zeros((2, S, 5), np.float32)
    cont[..., 0], cont[..., 2], cont[..., 4] = 0.6, 0.3, 0.4         # walk, turn, look up a bit
    disc = np.zeros((2, S, 3), np.int32)
    for _ in range(25):
        env.step(cont, disc)
    raw = to_torch(env.obs, dev)
    ob = build(raw)
    rows = ob["agent"].nonzero().squeeze(-1)
    world = expand_fast(render_fast(TritonGeometry(geometry_from_env(env, dev)), *inputs_from_obs(raw, rows))).float()
    sub = {k: v[rows] for k, v in ob.items() if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == ob["agent"].shape[0]}
    from_ob = render_view(static_tensor(env, dev), sub, (env.layout["world_w"], env.layout["world_h"])).float()
    diff = (world - from_ob).abs()
    assert float((diff > 0.02).float().mean()) < 2e-3, float((diff > 0.02).float().mean())
    assert float((world[:, CH["friend"]] + world[:, CH["enemy"]]).sum()) > 10                # units were drawn
