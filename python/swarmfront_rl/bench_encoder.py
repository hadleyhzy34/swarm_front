"""Encoder throughput on real battle observations: python -m swarmfront_rl.bench_encoder [--per-side 200 1024]."""
import argparse
import time

import numpy as np
import torch

import swarmfront as sf
from swarmfront_rl.encoder import EncoderConfig, Geometry, ObservationEncoder, obs_to_torch, parameter_count


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def bench(per_side: int, device: str, reps: int = 20) -> None:
    ec = sf.EnvConfig()
    mg = per_side // 5
    ec.units = [("rifleman", per_side - mg), ("machine_gunner", mg)]
    ec.spawn = "blocks"
    ec.start_distance = 15.0  # in contact: neighbour lists are full
    env = sf.BattleEnv(ec, sf.ObsConfig(), seed=1)
    z = np.zeros((2, env.layout["slots"]), np.int32)
    for _ in range(8):
        env.step(z, z, z, z)
    enc = ObservationEncoder(env.layout, Geometry.from_env(env.layout, sf.ObsConfig()), EncoderConfig()).to(device).eval()
    obs, static = obs_to_torch(env.obs, env.static_map, device)
    agents = int(obs["agent"].sum())
    with torch.no_grad():
        for _ in range(3):
            enc(obs, static)
        sync(device)
        t0 = time.perf_counter()
        for _ in range(reps):
            enc(obs, static)
        sync(device)
    ms = (time.perf_counter() - t0) * 1000 / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        obs_to_torch(env.obs, env.static_map, device)
    sync(device)
    copy_ms = (time.perf_counter() - t0) * 1000 / reps
    print(f"{per_side:5d} v {per_side:<5d} {device:4s}: forward {ms:7.2f} ms for {agents} agents "
          f"-> {agents / ms * 1000:9.0f} agents/s | obs to device {copy_ms:5.2f} ms | params {parameter_count(enc):,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-side", type=int, nargs="+", default=[200, 1024])
    args = ap.parse_args()
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
    for n in args.per_side:
        for d in devices:
            bench(n, d)
