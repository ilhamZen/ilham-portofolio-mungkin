#!/usr/bin/env python3
"""Dataset generation for Pip's world policy, with a bounded memory footprint.

Rollouts are simulated on the fly and written straight to an .npz, so the whole dataset
never lives in Python object form. Episodes are long enough that the world's own dynamics
(plague spreading, stamina draining, trust drifting) actually show up in the labels, which
is what makes the targets realistic instead of one-frame stubs.

Usage:
    python pip_dataset.py --episodes 3000 --hours 1.5 --out pip_dataset.npz
"""

from __future__ import annotations

import argparse
import random

import numpy as np

import pip_world_sim as sim
import train_world_policy as policy


def generate(episodes: int, seed: int, hours: float, fog: float, label_noise: float,
             background: bool = True, chunk: int = 40000) -> dict[str, np.ndarray]:
    cfg = sim.SimConfig(hours_per_episode=hours, fog=fog, background_only=background)
    rng = random.Random(seed)
    players = [sim.make_player(i, rng) for i in range(40)]

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    buffer_x, buffer_y, buffer_m, buffer_p = [], [], [], []

    def flush():
        if not buffer_x:
            return
        xs.append(np.asarray(buffer_x, dtype=np.float32))
        ys.append(np.asarray(buffer_y, dtype=np.int64))
        ms.append(np.asarray(buffer_m, dtype=np.float32))
        ps.append(np.asarray(buffer_p, dtype=np.float32))
        buffer_x.clear()
        buffer_y.clear()
        buffer_m.clear()
        buffer_p.clear()

    for ep in range(episodes):
        world = sim.WorldSim(seed * 100003 + ep, cfg)
        player = players[ep % len(players)]
        if background:
            scenario = sim.SCENARIOS[ep % len(sim.SCENARIOS)]
        elif rng.random() < cfg.scenario_mix:
            scenario = rng.choice(sim.SCENARIOS[1:])
        else:
            scenario = "none"
        raw = sim.simulate_episode(world, player, cfg, label_noise, scenario)

        recent = np.zeros(sim.NUM_ACTIONS, dtype=np.float32)
        last_seen = np.full(sim.NUM_ACTIONS, -999.0, dtype=np.float32)
        for t, s in enumerate(raw):
            since = np.clip((t - last_seen) / 60.0, 0.0, 1.0)
            buffer_x.append(policy.build_input(s["x"], np.clip(recent / 3.0, 0.0, 1.0), since))
            buffer_y.append(s["y"])
            mask = np.zeros(sim.NUM_ACTIONS, dtype=np.float32)
            mask[s["legal"]] = 1.0
            buffer_m.append(mask)
            buffer_p.append(s["p"])
            a = s["y"]
            recent *= 0.97
            recent[a] += 1.0
            last_seen[a] = t
            if len(buffer_x) >= chunk:
                flush()
        del raw
        if (ep + 1) % 100 == 0:
            print(f"  simulated {ep + 1}/{episodes} episodes", flush=True)
    flush()

    data = {
        "X": np.concatenate(xs),
        "Y": np.concatenate(ys),
        "M": np.concatenate(ms),
        "P": np.concatenate(ps),
    }
    del xs, ys, ms, ps
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--hours", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fog", type=float, default=0.10)
    ap.add_argument("--label-noise", type=float, default=0.05)
    ap.add_argument("--out", default="pip_dataset.npz")
    args = ap.parse_args()

    data = generate(args.episodes, args.seed, args.hours, args.fog, args.label_noise)
    np.savez_compressed(args.out, **data)
    total = len(data["X"])
    counts = np.bincount(data["Y"], minlength=sim.NUM_ACTIONS)
    print(f"saved {total:,} examples -> {args.out}")
    for i, name in enumerate(sim.ACTIONS):
        print(f"  {name:26s} {counts[i] / total * 100:5.1f}%")


if __name__ == "__main__":
    main()
