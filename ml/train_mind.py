#!/usr/bin/env python3
"""Train the drive forecaster so each drive can actually anticipate itself.

The network must learn: given a drive's recent history, its baseline and its current value,
predict where it will be a few ticks from now *after the next events land*. A drive whose
prediction is good is calm; a drive whose prediction is wrong is surprised, and surprise is
what makes Pip notice things.

Training data is generated from the drive engine itself, so the teacher is the real dynamics:

    roll out a session -> for each drive at each tick, record (history, baseline, value, future)

The target is the true future value, so this is supervised forecasting. Loss is MSE, optimiser
is Adam, weights are plain Python floats (a 12.5k model needs no framework).

Usage:
    python train_mind.py --epochs 12
"""

from __future__ import annotations

import argparse
import json
import math
import random

import pip_drives as drv
import pip_mind as mindmod

HISTORY = mindmod.HISTORY
EMBED = mindmod.DRIVE_EMBED
GOAL = mindmod.GOAL_IN
HORIZON = 3          # ticks ahead the forecaster must predict


# --------------------------------------------------------------------------------------
# Data: roll the real drive dynamics forward
# --------------------------------------------------------------------------------------
def generate(episodes: int, seed: int, ticks: int = 220) -> tuple[list, list]:
    rng = random.Random(seed)
    samples = []
    for ep in range(episodes):
        drives = drv.Drives()
        histories = {name: [drv.BASELINE[name]] * HISTORY for name in drv.DRIVE_NAMES}
        # Each episode is a different temperament: some players are reckless,
        # some are careful, some play at night, some fight.
        style = rng.choice(["reckless", "cautious", "social", "miserable", "heroic"])
        for tick in range(ticks):
            events = _episode_events(rng, style, tick)
            for ev in events:
                drives.perceive(ev[0], ev[1])
            drives.drift(0.05)

            # Snapshot every drive's situation before the NEXT events.
            for name in drv.DRIVE_NAMES:
                histories[name].append(drives.get(name))
                if len(histories[name]) > HISTORY * 3:
                    del histories[name][: len(histories[name]) - HISTORY * 3]

            # Target: the value HORIZON ticks later. We compute it by copying the state and
            # rolling it forward, which keeps the label honest.
            future = _future_value(drives, rng, style, tick)
            for i, name in enumerate(drv.DRIVE_NAMES):
                samples.append((
                    i, list(histories[name][-HISTORY:]), drv.BASELINE[name],
                    drives.get(name), future[name], _goal_vector(histories[name], drv.BASELINE[name],
                                                                 drives.get(name)),
                ))
    return samples


def _future_value(drives: drv.Drives, rng: random.Random, style: str, tick: int) -> dict[str, float]:
    clone = drv.Drives(list(drives.values))
    for _ in range(HORIZON):
        for ev in _episode_events(rng, style, tick):
            clone.perceive(ev[0], ev[1])
        clone.drift(0.05)
    return {name: clone.get(name) for name in drv.DRIVE_NAMES}


def _episode_events(rng: random.Random, style: str, tick: int) -> list[tuple[str, float]]:
    """Samples an event stream characteristic of a play style."""
    out = []
    table = {
        "reckless": [("owner_damaged_by_mob", 1.0), ("owner_health_low", 0.8),
                     ("owner_fled_combat", 0.6), ("inventory_full", 0.5), ("owner_mined", 0.4)],
        "cautious": [("owner_healed", 0.5), ("day_began", 0.4), ("returned_surface", 0.5),
                     ("owner_ate", 0.4), ("trade_completed", 0.3)],
        "social": [("friend_nearby", 0.7), ("owner_interacted_with_pip", 0.8),
                   ("owner_joined", 0.3), ("job_level_up", 0.4)],
        "miserable": [("owner_afk_start", 0.7), ("plague_onset", 0.6), ("owner_died", 0.8),
                      ("night_fell", 0.5)],
        "heroic": [("mob_targeting_owner", 0.9), ("owner_killed_mob", 0.9),
                   ("owner_damaged_by_player", 0.7), ("milestone_reached", 0.3)],
    }[style]
    for event, weight in table:
        if rng.random() < 0.22 * weight:
            out.append((event, rng.uniform(0.5, 1.4)))
    if rng.random() < 0.10:
        out.append((rng.choice(drv.EVENTS), rng.uniform(0.3, 1.0)))
    return out


def _goal_vector(history: list[float], baseline: float, value: float) -> list[float]:
    recent = history[-6:] if history else [0.0] * 6
    while len(recent) < 6:
        recent = [recent[0]] + recent if recent else [0.0] + recent
    goal = [value, baseline, value - baseline, baseline - value]
    goal += [max(0.0, value - baseline), max(0.0, baseline - value), value * baseline]
    goal += list(recent)
    goal += [1.0 if value > 0.85 else 0.0, 1.0 if value < 0.15 else 0.0]
    goal += [0.0] * (GOAL - len(goal))
    return goal[:GOAL]


# --------------------------------------------------------------------------------------
# Forward / backward (explicit, so it stays dependency-free and inspectable)
# --------------------------------------------------------------------------------------
def sigmoid(x: float) -> float:
    if x < -60:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def sigmoid_grad(y: float) -> float:
    return y * (1.0 - y)


class Model:
    def __init__(self, seed: int = 0):
        self.base = mindmod.DriveMind(seed)

    def params(self):
        b = self.base
        # Scalars are exposed as one-element lists so the optimiser can treat every
        # parameter uniformly; forward() reads self.base directly.
        return {"embed": b.embed, "w1": b.w1, "b1": b.b1, "w2": b.w2, "b2": b.b2,
                "w3": b.w3, "b3": [b.b3], "goal_w": b.goal_w, "goal_b": [b.goal_b]}

    def forward(self, drive_index, history, baseline, value, goal):
        b = self.base
        onehot = [0.0] * EMBED
        onehot[drive_index % EMBED] = 1.0
        embedded = [sum(onehot[j] * b.embed[j][k] for j in range(EMBED)) for k in range(EMBED)]
        x = list(history[-HISTORY:])
        if len(x) < HISTORY:
            x = [0.0] * (HISTORY - len(x)) + x
        x = x + embedded

        z1 = []
        for j in range(mindmod.H1):
            t = b.b1[j]
            for i in range(HISTORY + EMBED):
                t += x[i] * b.w1[i][j]
            z1.append(t)
        h1 = [t if t > 0 else 0.0 for t in z1]

        z2 = []
        for k in range(mindmod.H2):
            t = b.b2[k]
            for j in range(mindmod.H1):
                t += h1[j] * b.w2[j][k]
            z2.append(t)
        h2 = [t if t > 0 else 0.0 for t in z2]

        out = b.b3
        for k in range(mindmod.H2):
            out += h2[k] * b.w3[k]
        for i in range(GOAL):
            out += goal[i] * b.goal_w[i]
        out += b.goal_b

        y = sigmoid(4.0 * (out + baseline - 0.5))
        return y, (x, z1, h1, z2, h2, goal, out)


def backward(model: Model, cache, dout: float) -> dict:
    """Accumulates gradients for one sample. Returns a gradient dict."""
    b = model.base
    x, z1, h1, z2, h2, goal, _ = cache
    g = {"embed": [[0.0] * EMBED for _ in range(EMBED)],
         "w1": [[0.0] * mindmod.H1 for _ in range(HISTORY + EMBED)],
         "b1": [0.0] * mindmod.H1,
         "w2": [[0.0] * mindmod.H2 for _ in range(mindmod.H1)],
         "b2": [0.0] * mindmod.H2,
         "w3": [0.0] * mindmod.H2, "b3": [0.0],
         "goal_w": [0.0] * GOAL, "goal_b": [0.0]}
    for k in range(mindmod.H2):
        g["w3"][k] = dout * h2[k]
    g["b3"][0] = dout
    for i in range(GOAL):
        g["goal_w"][i] = dout * goal[i]
    g["goal_b"][0] = dout

    dh2 = [dout * b.w3[k] if z2[k] > 0 else 0.0 for k in range(mindmod.H2)]
    for j in range(mindmod.H1):
        for k in range(mindmod.H2):
            g["w2"][j][k] = h1[j] * dh2[k]
    for k in range(mindmod.H2):
        g["b2"][k] = dh2[k]

    dz2 = [dh2[k] for k in range(mindmod.H2)]
    dh1 = [0.0] * mindmod.H1
    for j in range(mindmod.H1):
        total = 0.0
        for k in range(mindmod.H2):
            total += dz2[k] * b.w2[j][k]
        dh1[j] = total if z1[j] > 0 else 0.0

    for i in range(HISTORY + EMBED):
        for j in range(mindmod.H1):
            g["w1"][i][j] = x[i] * dh1[j]
    for j in range(mindmod.H1):
        g["b1"][j] = dh1[j]
    return g


class Adam:
    def __init__(self, params, lr=2e-3):
        self.lr = lr
        self.m = {k: ([[0.0] * len(row) for row in v] if isinstance(v[0], list) else [0.0] * len(v))
                  for k, v in params.items()}
        self.v = {k: ([[0.0] * len(row) for row in val] if isinstance(val[0], list) else [0.0] * len(val))
                  for k, val in params.items()}
        self.t = 0

    def step(self, params, grads, scale):
        self.t += 1
        b1, b2 = 0.9, 0.999
        for k, val in params.items():
            gk = grads[k]
            if isinstance(val[0], list):
                for i, row in enumerate(val):
                    for j, w in enumerate(row):
                        g = gk[i][j] * scale
                        self.m[k][i][j] = b1 * self.m[k][i][j] + (1 - b1) * g
                        self.v[k][i][j] = b2 * self.v[k][i][j] + (1 - b2) * g * g
                        mh = self.m[k][i][j] / (1 - b1 ** self.t)
                        vh = self.v[k][i][j] / (1 - b2 ** self.t)
                        val[i][j] -= self.lr * mh / (math.sqrt(vh) + 1e-8)
            else:
                for i, w in enumerate(val):
                    g = gk[i] * scale
                    self.m[k][i] = b1 * self.m[k][i] + (1 - b1) * g
                    self.v[k][i] = b2 * self.v[k][i] + (1 - b2) * g * g
                    mh = self.m[k][i] / (1 - b1 ** self.t)
                    vh = self.v[k][i] / (1 - b2 ** self.t)
                    val[i] -= self.lr * mh / (math.sqrt(vh) + 1e-8)


def train(epochs: int, episodes: int, seed: int) -> None:
    print(f"generating {episodes} episodes of drive dynamics ...", flush=True)
    samples = generate(episodes, seed)
    print(f"  {len(samples):,} forecasting samples", flush=True)

    random.Random(seed).shuffle(samples)
    split = int(len(samples) * 0.9)
    train_set, val_set = samples[:split], samples[split:]

    model = Model(seed)
    print(f"model parameters: {model.base.param_count():,}", flush=True)
    opt = Adam(model.params(), lr=2e-3)

    best = float("inf")
    for epoch in range(epochs):
        random.shuffle(train_set)
        total = 0.0
        batch = 256
        for start in range(0, len(train_set) - batch + 1, batch):
            grads = None
            for idx in range(start, start + batch):
                di, history, baseline, value, target, goal = train_set[idx]
                y, cache = model.forward(di, history, baseline, value, goal)
                dout = 2.0 * (y - target) * 4.0 * sigmoid_grad(y) / batch
                g = backward(model, cache, dout)
                if grads is None:
                    grads = g
                else:
                    for k in grads:
                        if isinstance(grads[k][0], list):
                            for i in range(len(grads[k])):
                                for j in range(len(grads[k][i])):
                                    grads[k][i][j] += g[k][i][j]
                        else:
                            for i in range(len(grads[k])):
                                grads[k][i] += g[k][i]
            opt.step(model.params(), grads, 1.0)
            # The optimiser mutates the one-element lists for scalars; write them back so
            # forward() sees the update.
            model.base.b3 = model.params()["b3"][0]
            model.base.goal_b = model.params()["goal_b"][0]

        val_mse = evaluate(model, val_set)
        if val_mse < best:
            best = val_mse
        if epoch % 2 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch + 1:2d}  val_mse={val_mse:.6f}  best={best:.6f}", flush=True)

    # Honest final score: can the trained net track a drive's actual level?
    print("\nchecking that predictions follow the value they are predicting:")
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        preds = []
        for di in range(len(drv.DRIVE_NAMES)):
            history = [value] * HISTORY
            goal = _goal_vector(history, 0.5, value)
            y, _ = model.forward(di, history, 0.5, value, goal)
            preds.append(y)
        print(f"  value={value:.2f} -> predicted mean {sum(preds) / len(preds):.3f}")

    export(model)


def evaluate(model: Model, data: list) -> float:
    total = 0.0
    for di, history, baseline, value, target, goal in data:
        y, _ = model.forward(di, history, baseline, value, goal)
        total += (y - target) ** 2
    return total / max(1, len(data))


def export(model: Model) -> None:
    """Writes the weights as JSON so the Java port and the runtime can load them."""
    b = model.base
    payload = {
        "shape": {"history": HISTORY, "embed": EMBED, "h1": mindmod.H1, "h2": mindmod.H2,
                  "goal": GOAL, "params": b.param_count()},
        "embed": b.embed, "w1": b.w1, "b1": b.b1, "w2": b.w2, "b2": b.b2,
        "w3": b.w3, "b3": b.b3, "goal_w": b.goal_w, "goal_b": b.goal_b,
    }
    with open("mind_weights.json", "w") as f:
        json.dump(payload, f)
    import os
    print(f"\nexported mind_weights.json ({os.path.getsize('mind_weights.json') / 1024:.1f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    train(args.epochs, args.episodes, args.seed)


if __name__ == "__main__":
    main()
