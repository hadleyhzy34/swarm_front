"""Observation encoder tests on real observations from the C++ battle env."""
import numpy as np
import pytest
import torch

import swarmfront as sf
from swarmfront_rl.encoder import (EF_HEADING, EF_POS, SF_HEADING, SF_POS, EncoderConfig, Geometry,
                                   ObservationEncoder, crop_points_world, obs_to_torch, pack_agents)


@pytest.fixture(scope="module")
def env():
    e = sf.BattleEnv(sf.EnvConfig(), sf.ObsConfig(), seed=3)
    S = e.layout["slots"]
    z = np.zeros((2, S), np.int32)
    for _ in range(4):
        e.step(z, z, z, z)
    return e


def make_encoder(env):
    torch.manual_seed(0)
    return ObservationEncoder(env.layout, Geometry.from_env(env.layout, sf.ObsConfig()), EncoderConfig()).eval()


def test_feature_indices_match_cpp():
    names_s, names_e = sf.self_feature_names(), sf.entity_feature_names()
    assert names_e[EF_POS:EF_POS + 2] == ["pos_x", "pos_y"]
    assert names_e[EF_HEADING:EF_HEADING + 2] == ["heading_cos", "heading_sin"]
    assert names_s[SF_POS:SF_POS + 2] == ["pos_x", "pos_y"]
    assert names_s[SF_HEADING:SF_HEADING + 2] == ["heading_cos", "heading_sin"]


def test_pack_agents():
    agent = torch.tensor([[0, 1, 0, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
    idx, valid = pack_agents(agent)
    assert idx.shape == (2, 3)
    assert idx[0].tolist() == [1, 3, 4] and valid[0].all()
    assert idx[1, 0].item() == 0 and valid[1].tolist() == [True, False, False]


def test_crop_points_match_move_cells():
    oc = sf.ObsConfig()
    geo = Geometry(320.0, 320.0)
    pose = torch.tensor([[100.0, 120.0, 0.7]])
    for local, base in ((True, 0), (False, oc.crop_cells ** 2)):
        pts = crop_points_world(pose, geo, 16, local)[0]                      # [16, 16, 2]
        L = oc.crop_cells
        for i, j in ((0, 0), (7, 11), (15, 15)):
            cells = [base + (2 * i + a) * L + (2 * j + b) for a in (0, 1) for b in (0, 1)]
            centre = np.mean([sf.move_cell_to_world(oc, 100.0, 120.0, 0.7, c) for c in cells], axis=0)
            assert np.allclose(pts[i, j].numpy(), centre, atol=1e-3), (local, i, j)


def test_shapes_and_finite(env):
    enc = make_encoder(env)
    obs, static = obs_to_torch(env.obs, env.static_map)
    with torch.no_grad():
        out = enc(obs, static)
    B, A, D = out["emb"].shape
    alive = np.array(env.obs["agent"]).sum(1)  # uniform spawn: some fall in the first steps
    assert (B, D) == (2, 128) and A == alive.max() and 0 < A <= 200
    assert out["valid"].sum(1).tolist() == alive.tolist()
    assert torch.isfinite(out["emb"]).all()
    # packed slots are exactly the agent slots of each side
    for b in range(2):
        want = np.flatnonzero(env.obs["agent"][b])
        assert out["idx"][b][out["valid"][b]].tolist() == want.tolist()


def test_rows_do_not_mix(env):
    """An entity row outside agent a's neighbour lists cannot change a's embedding."""
    enc = make_encoder(env)
    obs, static = obs_to_torch(env.obs, env.static_map)
    with torch.no_grad():
        base = enc(obs, static)["emb"]
    side = 0
    idx = base.new_tensor(np.flatnonzero(env.obs["agent"][side]), dtype=torch.long)
    a_slot = int(idx[0])
    refs = set(env.obs["enemy_idx"][side, a_slot].tolist()) | set(env.obs["ally_idx"][side, a_slot].tolist())
    other = next(int(s) for s in idx.tolist()[1:] if s not in refs)
    obs2 = {k: v.clone() for k, v in obs.items()}
    obs2["entities"][side, other] += 0.5
    with torch.no_grad():
        out = enc(obs2, static)["emb"]
    assert torch.allclose(out[side, 0], base[side, 0], atol=1e-6)        # agent a: untouched
    changed = (out[side] - base[side]).abs().sum(-1) > 1e-6
    assert changed.any()                                                  # someone who sees `other` did change


def test_batch_items_are_independent(env):
    enc = make_encoder(env)
    obs, static = obs_to_torch(env.obs, env.static_map)
    with torch.no_grad():
        both = enc(obs, static)["emb"]
        one = enc({k: v[:1] for k, v in obs.items()}, static)["emb"]
    assert torch.allclose(both[0, :one.shape[1]], one[0], atol=1e-5)
