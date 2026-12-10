#!/usr/bin/env python3
"""Pip's 592-condition taxonomy: every situation, built so any two can mix.

A flat list of 592 phrases would be a script: once you have seen a condition you have seen the
line. The design here is different, and it is what makes mixing possible:

    a condition is a COORDINATE in a small dimensional space

    dimension                     values
    ----------------------------  ---------------------------------------------
    depth       (D)               0 surface, 1 cave, 2 deep, 3 void
    light       (L)               0 bright, 1 dim, 2 dark, 3 pitch black
    threat      (T)               0 clear, 1 distant, 2 near, 3 swarm
    health      (H)               0 fine, 1 hurt, 2 low, 3 critical
    hunger      (G)               0 fed, 1 peckish, 2 hungry, 3 starving
    air/water   (A)               0 dry, 1 wet, 2 submerged, 3 drowning
    weather     (W)               0 clear, 1 rain, 2 storm, 3 thunder
    time        (N)               0 day, 1 dusk, 2 night
    activity    (C)               0 idle, 1 walking, 2 mining, 3 building, 4 fighting, 5 fishing
    social      (S)               0 alone, 1 friend near, 2 crowd
    progress    (P)               0 nothing, 1 gathering, 2 milestone, 3 rare find
    affliction  (F)               0 none, 1 plague, 2 fire, 3 withered

That is 4*4*4*4*4*4*4*3*6*3*4*4 = 8.9 million combinations. Any 592 of them are "conditions", and
because they are coordinates rather than sentences, **two conditions can be merged by taking the
stronger value on each axis**. A player who is starving, in the dark, and being chased is exactly
that: max(Hunger), max(Light), max(Threat), with depth/weather untouched.

This is why the mix stays readable. The merged state is still a valid coordinate, so the sentence
generated from it is a sentence about ONE coherent situation that mentions several true facts -
never two unrelated lines stapled together.

`select_592()` picks a deterministic, evenly spaced set covering every axis value and many
combinations, so the corpus teaches the full space rather than the corners.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass, replace

# --------------------------------------------------------------------------------------
# Dimensions
# --------------------------------------------------------------------------------------
VALUES = {
    "D": ["surface", "cave", "deep", "void"],
    "L": ["bright", "dim", "dark", "pitch"],
    "T": ["clear", "distant", "near", "swarm"],
    "H": ["fine", "hurt", "low", "critical"],
    "G": ["fed", "peckish", "hungry", "starving"],
    "A": ["dry", "wet", "submerged", "drowning"],
    "W": ["clear", "rain", "storm", "thunder"],
    "N": ["day", "dusk", "night"],
    "C": ["idle", "walking", "mining", "building", "fighting", "fishing"],
    "S": ["alone", "friend", "crowd"],
    "P": ["nothing", "gathering", "milestone", "rare"],
    "F": ["none", "plague", "fire", "withered"],
}

AXES = list(VALUES)

# How each axis value is phrased when it appears in a situation string. Only non-default values
# are ever mentioned, which keeps a description short and stops her from stating the obvious.
PHRASE = {
    "D": {"cave": "underground", "deep": "deep below the surface", "void": "at the very bottom"},
    "L": {"dim": "in dim light", "dark": "in the dark", "pitch": "in near-total darkness"},
    "T": {"distant": "with something moving nearby", "near": "with a mob closing in",
          "swarm": "surrounded by hostile mobs"},
    "H": {"hurt": "a bit hurt", "low": "at low health", "critical": "barely standing"},
    "G": {"peckish": "a little hungry", "hungry": "hungry", "starving": "starving"},
    "A": {"wet": "soaked", "submerged": "underwater", "drowning": "out of air"},
    "W": {"rain": "in the rain", "storm": "in a storm", "thunder": "in a thunderstorm"},
    "N": {"dusk": "at dusk", "night": "at night"},
    "C": {"walking": "walking", "mining": "mining", "building": "building",
          "fighting": "fighting", "fishing": "fishing"},
    "S": {"friend": "with a friend nearby", "crowd": "in a crowd"},
    "P": {"gathering": "gathering materials", "milestone": "just after a milestone",
          "rare": "just after finding something rare"},
    "F": {"plague": "sick with plague", "fire": "on fire", "withered": "withering away"},
}

# Priority of an axis when choosing what to mention first in a description. Survival facts come
# before scenery, because that is the order a person notices them.
MENTION_ORDER = ["F", "A", "H", "T", "G", "L", "D", "W", "N", "C", "S", "P"]


@dataclass(frozen=True)
class Condition:
    """One coordinate in condition space."""

    D: int = 0
    L: int = 0
    T: int = 0
    H: int = 0
    G: int = 0
    A: int = 0
    W: int = 0
    N: int = 0
    C: int = 0
    S: int = 0
    P: int = 0
    F: int = 0

    # ---- rendering -----------------------------------------------------------------
    def key(self) -> str:
        return "".join(f"{axis}{getattr(self, axis)}" for axis in AXES)

    def active(self) -> list[tuple[str, str]]:
        """Non-default facts, most urgent first."""
        facts = []
        for axis in MENTION_ORDER:
            value = getattr(self, axis)
            if value == 0:
                continue
            name = VALUES[axis][value]
            phrase = PHRASE.get(axis, {}).get(name)
            if phrase:
                facts.append((axis, phrase))
        return facts

    def describe(self) -> str:
        """A readable description of the situation, for the user turn of the fine-tune."""
        facts = self.active()
        if not facts:
            return "The player is standing still with nothing happening at all."
        parts = [phrase for _, phrase in facts[:4]]
        if len(parts) == 1:
            body = parts[0]
        elif len(parts) == 2:
            body = f"{parts[0]} and {parts[1]}"
        else:
            body = ", ".join(parts[:-1]) + f", and {parts[-1]}"
        return f"The player is {body}."

    def intensity(self) -> int:
        """0..3, how much this situation demands to be spoken about."""
        return max(getattr(self, "F"), getattr(self, "A"), getattr(self, "H"),
                   getattr(self, "T"), getattr(self, "G"),
                   max(0, getattr(self, "L") - 1), getattr(self, "P"))

    def merge(self, other: "Condition") -> "Condition":
        """Combines two conditions by taking the stronger value on every axis.

        This is the operation that makes mixing safe: the result is still a single coherent
        coordinate, so the sentence describes one situation rather than two glued together.
        """
        return Condition(**{
            axis: max(getattr(self, axis), getattr(other, axis)) for axis in AXES
        })


# --------------------------------------------------------------------------------------
# Selecting 592
# --------------------------------------------------------------------------------------
def select_592(seed: int = 17) -> list[Condition]:
    """A deterministic 592-sample of condition space.

    Selection is layered so every value of every axis appears many times, and so that common
    realistic combinations dominate over absurd ones ("swarm while fishing" is possible but
    rare). Realism is enforced by refusing a few known-impossible pairs.
    """
    rng = random.Random(seed)
    chosen: list[Condition] = []
    seen: set[str] = set()

    def add(condition: Condition) -> bool:
        if condition.C == 5 and condition.T >= 2:
            return False                      # fishing while swarmed is not a real state
        if condition.A >= 2 and condition.F == 2:
            return False                      # cannot burn underwater
        key = condition.key()
        if key in seen:
            return False
        seen.add(key)
        chosen.append(condition)
        return True

    # ---- layer 1: one axis varied, everything else calm (12 * 3 = 36) ----------------
    for axis in AXES:
        for value in range(1, len(VALUES[axis])):
            add(Condition(**{axis: value}))

    # ---- layer 2: every pair of "loud" axes (the ones that change behaviour) --------
    loud = ["H", "T", "G", "L", "A", "F", "P"]
    for first, second in itertools.combinations(loud, 2):
        for a in range(1, len(VALUES[first]))[:3]:
            for b in range(1, len(VALUES[second]))[:3]:
                add(Condition(**{first: a, second: b}))

    # ---- layer 3: environment bundles -----------------------------------------------
    for depth in range(4):
        for light in range(4):
            for weather in (0, 2):
                add(Condition(D=depth, L=light, W=weather, N=1 if depth else 0))

    # ---- layer 4: activity in context ------------------------------------------------
    for activity in range(6):
        for depth in range(3):
            for threat in range(3):
                add(Condition(C=activity, D=depth, T=threat))

    # ---- layer 5: fill to exactly 592 with random in-distribution samples -----------
    attempts = 0
    while len(chosen) < 592 and attempts < 200_000:
        attempts += 1
        values = {}
        for axis in AXES:
            # Values are drawn with a bias toward 0, so the corpus is not dominated by
            # maximum-danger situations the player will rarely be in.
            top = len(VALUES[axis]) - 1
            values[axis] = min(top, int(abs(rng.gauss(0, 1.1))))
        add(Condition(**values))

    return chosen


# --------------------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    conditions = select_592()
    print(f"selected {len(conditions)} conditions")
    coverage = {axis: {getattr(c, axis) for c in conditions} for axis in AXES}
    for axis in AXES:
        print(f"  {axis}: values used {sorted(coverage[axis])} of {len(VALUES[axis])}")

    print("\nsample descriptions:")
    for condition in conditions[:6]:
        print(f"  [{condition.key()}] {condition.describe()}")

    print("\nmix example (starving + dark + swarm):")
    a = Condition(G=3)
    b = Condition(L=3, T=3)
    print(f"  {a.describe()}")
    print(f"  {b.describe()}")
    print(f"  merged -> {a.merge(b).describe()}")
