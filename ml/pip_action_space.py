#!/usr/bin/env python3
"""Pip's action space: she composes what she does, instead of picking from a numbered list.

A fixed enum ("animate 30") forces every situation through a catalogue someone had to imagine in
advance. Instead an action here is **composed** from orthogonal parts, and she chooses each part
from her drives and the conditions she perceives:

    action = VERB · TARGET · MANNER · INTENSITY · TIMING

    VERB       what she does        approach / withdraw / guard / inspect / preen /
                                    circle / hover / dive / flit / still
    TARGET     what it is about     owner / threat / item / self / elsewhere / the other player
    MANNER     how                   gently / sharply / absently / deliberately / playfully
    INTENSITY  0..1                  how much
    TIMING     immediate / delayed / sustained

That is 9 × 6 × 5 = 270 shapes before intensity and timing, and she picks freely among them.
The same verb at two intensities reads as two different behaviours - "approach gently at 0.2" is
a drift towards you, "approach sharply at 0.9" is a lunge.

Nothing here enumerates animations. The renderer receives composed parts and builds the motion.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import pip_drives as drv

VERBS = [
    "approach", "withdraw", "guard", "inspect", "preen",
    "circle", "hover", "dive", "flit", "still",
]
TARGETS = ["owner", "threat", "item", "self", "elsewhere", "other_player"]
MANNERS = ["gently", "sharply", "absently", "deliberately", "playfully"]
TIMINGS = ["immediate", "delayed", "sustained"]

# How each verb behaves, as a motion primitive the renderer can execute.
# Not an animation id - a description of intent the renderer interprets.
VERB_MOTION = {
    "approach":  {"axis": "toward",  "arc": 0.3, "bob": 0.25, "spin": 0.0},
    "withdraw":  {"axis": "away",    "arc": 0.2, "bob": 0.15, "spin": 0.0},
    "guard":     {"axis": "interpose", "arc": 0.1, "bob": 0.10, "spin": 0.0},
    "inspect":   {"axis": "toward",  "arc": 0.6, "bob": 0.30, "spin": 0.15},
    "preen":     {"axis": "in_place", "arc": 0.4, "bob": 0.40, "spin": 0.35},
    "circle":    {"axis": "orbit",   "arc": 1.0, "bob": 0.20, "spin": 0.0},
    "hover":     {"axis": "in_place", "arc": 0.0, "bob": 0.55, "spin": 0.0},
    "dive":      {"axis": "toward",  "arc": 0.2, "bob": 0.05, "spin": 0.0},
    "flit":      {"axis": "scatter", "arc": 0.8, "bob": 0.45, "spin": 0.10},
    "still":     {"axis": "in_place", "arc": 0.0, "bob": 0.05, "spin": 0.0},
}


# Not every verb makes sense on every target. "flit at a threat" is not bold, it is incoherent,
# and "preen an item" means nothing. This table is the square being kept square: it is a
# plausibility filter applied AFTER the choice, not a menu that constrains it.
PLAUSIBLE = {
    "approach": {"owner", "threat", "item", "other_player", "elsewhere"},
    "withdraw": {"owner", "threat", "other_player", "elsewhere"},
    "guard":    {"owner", "threat"},
    "inspect":  {"item", "other_player", "elsewhere", "threat"},
    "preen":    {"self"},
    "circle":   {"owner", "other_player", "elsewhere"},
    "hover":    {"owner", "self", "elsewhere"},
    "dive":     {"owner", "threat", "item"},
    "flit":     {"owner", "item", "elsewhere", "other_player"},
    "still":    {"owner", "self", "elsewhere", "threat"},
}


def _repair(verb: str, target: str) -> tuple[str, str]:
    """Makes a verb/target pair coherent without discarding her choice entirely."""
    if target in PLAUSIBLE[verb]:
        return verb, target
    # `preen` is only ever about herself.
    if verb == "preen":
        return verb, "self"
    # Otherwise retarget to the closest sensible subject for this verb rather than re-rolling,
    # so the verb she chose (and its manner) survives.
    for candidate in ("owner", "threat", "item", "other_player", "self", "elsewhere"):
        if candidate in PLAUSIBLE[verb]:
            return verb, candidate
    return "hover", "owner"


@dataclass
class Action:
    """One thing she decides to do. Composition, not a catalogue entry."""

    verb: str
    target: str
    manner: str
    intensity: float
    timing: str
    duration_ticks: int = 20

    def motion(self) -> dict:
        return dict(VERB_MOTION[self.verb])

    def describe(self) -> str:
        return f"{self.verb} {self.target} {self.manner} ({self.intensity:.2f}, {self.timing})"

    def as_vector(self) -> list[float]:
        """Fixed-width encoding for training."""
        v = [0.0] * (len(VERBS) + len(TARGETS) + len(MANNERS) + len(TIMINGS) + 2)
        v[VERBS.index(self.verb)] = 1.0
        v[len(VERBS) + TARGETS.index(self.target)] = 1.0
        v[len(VERBS) + len(TARGETS) + MANNERS.index(self.manner)] = 1.0
        v[len(VERBS) + len(TARGETS) + len(MANNERS) + TIMINGS.index(self.timing)] = 1.0
        v[-2] = self.intensity
        v[-1] = min(1.0, self.duration_ticks / 100.0)
        return v


VECTOR_SIZE = len(VERBS) + len(TARGETS) + len(MANNERS) + len(TIMINGS) + 2


# --------------------------------------------------------------------------------------
# Choice: drives + conditions -> one composed action
# --------------------------------------------------------------------------------------
@dataclass
class Conditions:
    """What she currently perceives. Every field is optional; missing = unknown."""
    owner_health: float = 1.0
    owner_under_attack: bool = False
    threat_near: bool = False
    threat_count: int = 0
    item_on_ground: bool = False
    other_player_near: bool = False
    dark: bool = False
    owner_moved_away: float = 0.0     # blocks
    owner_speed: float = 0.0
    owner_carried_item: bool = False
    owner_building: bool = False
    owner_mining: bool = False
    owner_sleeping: bool = False
    weather_bad: bool = False
    deep_underground: bool = False
    owner_on_fire: bool = False
    owner_drowning: bool = False


def choose(drives: drv.Drives, c: Conditions, rng: random.Random | None = None) -> Action:
    """Composes an action from the current inner and outer state.

    The rules are *preferences*, not decisions: they nominate verbs with weights, and the drives
    break the tie. This is why the same condition yields different behaviour as her mood shifts.
    """
    rng = rng or random.Random()
    attachment = drives.get("attachment")
    protect = drives.get("protectiveness")
    vigilant = drives.get("vigilance")
    irrit = drives.get("irritation")
    attention = drives.get("attention_hunger")
    conf = drives.get("confidence")
    curious = drives.get("curiosity")
    fatigue = drives.get("fatigue")

    weights: dict[str, float] = {verb: 0.05 for verb in VERBS}
    target = "owner"
    manner = "deliberately"

    # --- danger reshapes everything -----------------------------------------
    if c.owner_under_attack or (c.threat_near and protect > 0.5):
        weights["guard"] += 3.0 * protect
        weights["dive"] += 2.0 * protect
        weights["approach"] += 1.0 * protect
        weights["withdraw"] += 1.5 * (1.0 - protect)
        target = "threat"

    if c.owner_health < 0.35:
        weights["approach"] += 3.0 * (protect + attachment) / 2
        weights["hover"] += 1.5 * attachment
        target = "owner"

    if c.owner_on_fire or c.owner_drowning:
        weights["dive"] += 4.0
        weights["approach"] += 3.0
        target = "owner"

    # --- curiosity and items -------------------------------------------------
    if c.item_on_ground:
        weights["inspect"] += 2.0 * curious
        weights["flit"] += 1.2 * curious
        if target == "owner" and curious > 0.5:
            target = "item"

    if c.owner_mining or c.owner_building:
        weights["inspect"] += 1.8 * curious
        weights["circle"] += 1.0 * curious
        target = "owner"

    if c.deep_underground or c.dark:
        weights["hover"] += 1.2 * vigilant
        weights["circle"] += 0.8 * vigilant

    # --- mood ----------------------------------------------------------------
    weights["preen"] += 1.6 * irrit + 0.8 * conf
    weights["withdraw"] += 2.2 * irrit
    weights["circle"] += 1.4 * attention
    weights["flit"] += 1.6 * attention
    weights["still"] += 2.0 * fatigue
    weights["hover"] += 1.4 * fatigue
    weights["approach"] += 2.0 * attachment
    weights["preen"] += 1.0 * (1.0 - conf)      # nervous self-grooming

    if c.other_player_near:
        weights["inspect"] += 1.5 * curious + 0.6 * vigilant
        if target == "owner":
            target = "other_player"

    if c.owner_sleeping:
        for verb in weights:
            weights[verb] *= 0.3
        weights["still"] += 3.0
        weights["hover"] += 1.0
        target = "owner"

    if c.owner_moved_away > 8.0:
        weights["approach"] += 3.5
        weights["dive"] += 1.0

    # --- manner follows the emotional temperature ---------------------------
    # Manner must suit the verb. "approach threat gently" during an attack is not a personality,
    # it is a bug: when the target is a threat, tenderness is the wrong word entirely.
    if target == "threat":
        manner = "sharply" if (protect + irrit) > 0.9 else "deliberately"
    elif irrit >= 0.7:
        manner = "sharply"
    elif attachment >= 0.75 and irrit < 0.3:
        manner = "gently"
    elif fatigue >= 0.7:
        manner = "absently"
    elif curious >= 0.75:
        manner = "playfully"

    # --- pick ----------------------------------------------------------------
    verbs = list(weights)
    picks = [weights[v] for v in verbs]
    verb = rng.choices(verbs, weights=picks)[0]

    # Intensity is driven by the drive that *justifies this verb*, not by whichever drive happens
    # to be highest. Using a global max made intensity nearly constant (0.69/0.90/0.83 for every
    # action), which meant she was not really reacting - she was always going at the same effort.
    justification = {
        "guard": protect, "dive": max(protect, vigilant), "approach": attachment,
        "withdraw": max(irrit, vigilant * (1.0 - conf)), "inspect": curious,
        "flit": max(curious, attention), "circle": max(attention, curious),
        "preen": max(irrit, 1.0 - conf), "hover": max(attachment, fatigue),
        "still": max(fatigue, 1.0 - attention),
    }[verb]
    intensity = 0.15 + 0.80 * justification - 0.25 * fatigue
    intensity = max(0.05, min(1.0, intensity))

    # Timing follows patience-like temperament.
    if fatigue > 0.7 or verb in ("still", "hover"):
        timing = "sustained"
    elif intensity > 0.75:
        timing = "immediate"
    else:
        timing = rng.choices(["immediate", "delayed", "sustained"], weights=[3, 2, 2])[0]

    duration = {"immediate": rng.randint(8, 20), "delayed": rng.randint(20, 45),
                "sustained": rng.randint(45, 120)}[timing]

    verb, target = _repair(verb, target)
    return Action(verb=verb, target=target, manner=manner,
                  intensity=round(intensity, 3), timing=timing, duration_ticks=duration)


def attached_or_zero(value: float) -> float:
    return max(0.0, value - 0.5) * 2.0


# --------------------------------------------------------------------------------------
def _demo() -> None:
    rng = random.Random(4)
    souls = {
        "fresh": drv.Drives(),
        "devoted": drv.Drives([0.95, 0.90, 0.45, 0.10, 0.30, 0.70, 0.50, 0.20]),
        "resentful": drv.Drives([0.15, 0.40, 0.45, 0.95, 0.60, 0.35, 0.30, 0.55]),
        "terrified": drv.Drives([0.50, 0.99, 0.99, 0.40, 0.10, 0.20, 0.70, 0.60]),
        "exhausted": drv.Drives([0.40, 0.55, 0.35, 0.45, 0.40, 0.30, 0.25, 0.95]),
    }
    scenes = {
        "owner attacked": Conditions(owner_health=0.4, owner_under_attack=True, threat_near=True,
                                     threat_count=3),
        "item dropped": Conditions(item_on_ground=True),
        "owner sleeping": Conditions(owner_sleeping=True, dark=True),
        "quiet yard": Conditions(),
    }
    for scene, cond in scenes.items():
        print(f"--- {scene}")
        for name, d in souls.items():
            a = choose(d, cond, rng)
            print(f"    {name:11s} -> {a.describe()}")
        print()


if __name__ == "__main__":
    _demo()
