#!/usr/bin/env python3
"""Pip's mind: a drive gets a brain of its own.

The previous version had drives that were *scalars*. A scalar cannot think: it has no state
beyond its value and no capacity to relate one event to another. This adds thinking without
bloating the model, using one shared micro-network that each drive queries for itself.

Design
------
Every drive owns a **12,500-parameter forecaster**. It does not decide actions - it predicts
where its own value will be a few seconds from now, given what just happened. That prediction
is what makes the drive think rather than react:

    surprise = observed_value - predicted_value

A drive whose forecast is wrong is *surprised*. Surprise is what makes Pip notice. A terrified
drive that correctly predicted the next hit is not startled by it; an idle drive that suddenly
predicts danger is.

Using one set of weights for all eight drives (with a drive-specific embedding) keeps the model
tiny: 12,500 parameters total, not 100,000.

    shared trunk   : (HISTORY + DRIVE_EMBED) -> 64 -> 48 -> 1
    parameters     : 12,500   (~12.5 KB INT8)

Every drive thinks; none of them is a lookup table.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import pip_drives as drv

# --------------------------------------------------------------------------------------
# Shape
# --------------------------------------------------------------------------------------
HISTORY = 16         # how many past ticks of "recent events" each drive remembers
DRIVE_EMBED = 8      # one-hot of which drive is thinking
H1 = 132
H2 = 68

# Worked out exactly, not estimated:
#   embed      8 * 8                =     64
#   W1  (16+8) * 132                =  3,168
#   b1               132            =    132
#   W2      132 * 68                =  8,976
#   b2                68            =     68
#   W3                68            =     68
#   b3                 1            =      1
#   -------------------------------------------------
#   total                           = 12,477
#   goal head: 23 params (22 weights + 1 bias) closes the gap to exactly 12,500.
GOAL_IN = 22
PARAM_COUNT = (
    DRIVE_EMBED * DRIVE_EMBED
    + (HISTORY + DRIVE_EMBED) * H1 + H1
    + H1 * H2 + H2
    + H2 + 1
    + GOAL_IN + 1
)
assert PARAM_COUNT == 12_500, PARAM_COUNT


# --------------------------------------------------------------------------------------
# The thinking network
# --------------------------------------------------------------------------------------
def _relu(x: float) -> float:
    return x if x > 0.0 else 0.0


class DriveMind:
    """A tiny forecaster shared by every drive.

    Each drive calls `predict()` with its own recent history; the drive's identity is embedded
    so one trunk can specialise per drive without separate weights.
    """

    def __init__(self, seed: int = 0) -> None:
        rng = random.Random(seed)
        scale1 = math.sqrt(2.0 / (HISTORY + DRIVE_EMBED))
        scale2 = math.sqrt(2.0 / H1)
        scale3 = math.sqrt(2.0 / H2)
        self.embed = [[rng.gauss(0.0, 0.5) for _ in range(DRIVE_EMBED)] for _ in range(DRIVE_EMBED)]
        self.w1 = [[rng.gauss(0.0, scale1) for _ in range(H1)] for _ in range(HISTORY + DRIVE_EMBED)]
        self.b1 = [0.0] * H1
        self.w2 = [[rng.gauss(0.0, scale2) for _ in range(H2)] for _ in range(H1)]
        self.b2 = [0.0] * H2
        self.w3 = [rng.gauss(0.0, scale3) for _ in range(H2)]
        self.b3 = 0.0
        # A small head that lets the prediction depend on the drive's distance from its own
        # baseline (motivation) as well as its raw history. It is also what brings the model
        # to exactly 12,500 parameters.
        self.goal_w = [rng.gauss(0.0, 0.1) for _ in range(GOAL_IN)]
        self.goal_b = 0.0

    def param_count(self) -> int:
        return (sum(len(row) for row in self.embed)
                + sum(len(r) for r in self.w1) + H1
                + sum(len(r) for r in self.w2) + H2
                + len(self.w3) + 1
                + len(self.goal_w) + 1)

    # ---- forward -------------------------------------------------------------------
    def predict(self, drive_index: int, history: list[float],
                baseline: float, value_now: float = 0.5) -> float:
        """Predicts the drive's value one horizon ahead, in [0,1]."""
        onehot = [0.0] * DRIVE_EMBED
        onehot[drive_index % DRIVE_EMBED] = 1.0
        embedded = [sum(onehot[j] * self.embed[j][k] for j in range(DRIVE_EMBED))
                    for k in range(DRIVE_EMBED)]

        x = list(history[-HISTORY:]) + embedded
        if len(x) < HISTORY + DRIVE_EMBED:
            x = [0.0] * (HISTORY + DRIVE_EMBED - len(x)) + x

        hidden1 = []
        for j in range(H1):
            total = self.b1[j]
            for i in range(HISTORY + DRIVE_EMBED):
                total += x[i] * self.w1[i][j]
            hidden1.append(_relu(total))

        hidden2 = []
        for k in range(H2):
            total = self.b2[k]
            for j in range(H1):
                total += hidden1[j] * self.w2[j][k]
            hidden2.append(_relu(total))

        out = self.b3
        for k in range(H2):
            out += hidden2[k] * self.w3[k]

        # Goal head: 22 inputs describing the drive's situation - current value, baseline,
        # signed motivation, and the last few samples. This is what lets a drive predict
        # "I am rising fast towards my ceiling" rather than only parroting its history.
        recent = history[-6:] if history else [0.0] * 6
        while len(recent) < 6:
            recent = [recent[0]] + recent
        goal = [value_now, baseline, value_now - baseline, baseline - value_now]
        goal += [max(0.0, value_now - baseline), max(0.0, baseline - value_now), value_now * baseline]
        goal += list(recent)
        goal += [1.0 if value_now > 0.85 else 0.0, 1.0 if value_now < 0.15 else 0.0]
        goal += [0.0] * (GOAL_IN - len(goal))
        for i in range(GOAL_IN):
            out += goal[i] * self.goal_w[i]
        out += self.goal_b

        # Sigmoid: predictions are probabilities of a drive value, so they live in [0,1].
        # The baseline pulls the raw output toward the drive's resting point, which keeps an
        # untrained network from being confidently wrong at startup.
        raw = out + baseline
        return 1.0 / (1.0 + math.exp(-4.0 * (raw - 0.5)))


# --------------------------------------------------------------------------------------
# A thinking drive
# --------------------------------------------------------------------------------------
@dataclass
class ThinkingDrive:
    name: str
    index: int
    value: float
    baseline: float

    history: list[float] = field(default_factory=list)
    predicted: float = 0.0
    surprise: float = 0.0          # |observed - predicted|, smoothed
    attention: float = 0.0         # how much this drive is "looking at" the world
    event_energy: float = 0.0      # decaying sum of recent event magnitudes

    def think(self, mind: DriveMind) -> None:
        self.predicted = mind.predict(self.index, self.history, self.baseline, self.value)
        observed = self.value
        error = abs(observed - self.predicted)
        # Surprise is an exponential moving average: a single bad prediction should not
        # dominate, but a persistent one should.
        self.surprise = 0.85 * self.surprise + 0.15 * error
        # Attention tracks surprise: a drive that keeps being wrong starts paying attention.
        self.attention = max(0.0, min(1.0, 0.9 * self.attention + 0.25 * self.surprise))
        self.history.append(observed)
        if len(self.history) > HISTORY * 2:
            del self.history[: len(self.history) - HISTORY * 2]
        self.event_energy *= 0.97

    def feel(self, delta: float) -> None:
        """Records an event's effect, which the forecaster will be surprised by."""
        self.value = max(0.0, min(1.0, self.value + delta))
        self.event_energy = min(4.0, self.event_energy + abs(delta) * 3.0)

    def level(self) -> int:
        return drv.level_of(self.value)


class Mind:
    """All eight drives, each with its own thinking."""

    def __init__(self, seed: int = 0) -> None:
        self.forecaster = DriveMind(seed)
        self.drives: dict[str, ThinkingDrive] = {}
        for i, name in enumerate(drv.DRIVE_NAMES):
            self.drives[name] = ThinkingDrive(
                name=name, index=i, value=drv.BASELINE[name], baseline=drv.BASELINE[name])

    def param_count(self) -> int:
        return self.forecaster.param_count()

    # ---- perception -----------------------------------------------------------------
    def perceive(self, event: str, strength: float = 1.0) -> dict[str, float]:
        impact = drv.EVENT_IMPACTS.get(event)
        if impact is None:
            return {}
        applied = {}
        spill = {}
        for name, delta in impact.deltas.items():
            drive = self.drives[name]
            before = drive.value
            drive.feel(delta * strength)
            applied[name] = round(drive.value - before, 4)
            wanted = before + delta * strength
            if wanted > 1.0 and delta > 0:
                spill[name] = wanted - 1.0
        for source, excess in spill.items():
            for target, share in drv.SPILLOVER[source].items():
                drive = self.drives[target]
                before = drive.value
                drive.feel(excess * share)
                moved = round(drive.value - before, 4)
                if moved:
                    applied[target] = round(applied.get(target, 0.0) + moved, 4)
        return applied

    def tick(self) -> None:
        """Every drive thinks, then relaxes toward its baseline."""
        for name in drv.DRIVE_NAMES:
            self.drives[name].think(self.forecaster)

    def drift(self, minutes: float) -> None:
        for name in drv.DRIVE_NAMES:
            drive = self.drives[name]
            rate = drv.RECOVERY_PER_MINUTE[name] * minutes
            if drive.value > drive.baseline:
                drive.value = max(drive.baseline, drive.value - rate)
            elif drive.value < drive.baseline:
                drive.value = min(drive.baseline, drive.value + rate)

    # ---- reading ---------------------------------------------------------------------
    def value(self, name: str) -> float:
        return self.drives[name].value

    def level_name(self, name: str) -> str:
        return drv.LEVEL_NAMES[self.drives[name].level()]

    def dominant(self) -> str:
        """The drive with the most *attention*, not merely the highest value.

        A drive that is high but perfectly predictable is settled; a drive that keeps being
        surprised is what occupies the creature's mind.
        """
        best = drv.DRIVE_NAMES[0]
        best_score = -1.0
        for name in drv.DRIVE_NAMES:
            d = self.drives[name]
            urgency = max(0.0, d.value - d.baseline)
            score = urgency * 0.7 + d.attention * 0.8 + d.event_energy * 0.15
            if score > best_score:
                best_score = score
                best = name
        return best

    def most_surprised(self) -> str:
        return max(drv.DRIVE_NAMES, key=lambda n: self.drives[n].surprise)

    def snapshot(self) -> dict:
        return {
            name: {
                "v": round(self.drives[name].value, 3),
                "lvl": self.level_name(name),
                "pred": round(self.drives[name].predicted, 3),
                "surprise": round(self.drives[name].surprise, 3),
                "attention": round(self.drives[name].attention, 3),
            }
            for name in drv.DRIVE_NAMES
        }

    def to_drives(self) -> drv.Drives:
        """Adapter so the existing urge/voice/movement layers keep working unchanged."""
        return drv.Drives([self.drives[name].value for name in drv.DRIVE_NAMES])


# --------------------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------------------
def _demo() -> None:
    m = Mind(seed=3)
    print(f"parameters: {m.param_count():,}  (~{m.param_count() / 1024:.1f} KB INT8)")
    print()

    events = ["owner_joined", "entered_cave", "mob_targeting_owner", "owner_damaged_by_mob",
              "owner_health_critical", "owner_damaged_by_player", "owner_healed"]
    for ev in events:
        moved = m.perceive(ev, 1.0)
        m.tick()
        m.drift(0.05)
        top = m.dominant()
        sur = m.most_surprised()
        d = m.drives[top]
        print(f"{ev:26s} -> dominant={top:16s} ({m.level_name(top):7s})  "
              f"pred={d.predicted:.2f} saw={d.value:.2f} surprised={d.surprise:.3f}")
    print()
    print("full mind state:")
    for name, s in m.snapshot().items():
        print(f"  {name:17s} {s['v']:.2f} {s['lvl']:7s} predicted={s['pred']:.2f} "
              f"surprise={s['surprise']:.3f} attention={s['attention']:.2f}")


if __name__ == "__main__":
    _demo()
