#!/usr/bin/env python3
"""Pip's self-model: she knows what she is, who she is with, and where she is.

Self-awareness for a creature this size cannot mean philosophy. It means three concrete things
she can always answer:

  1. **Identity** - I am Pip. I am a baby happy ghast. I am not a player. I have wings, a name
     the owner chose, and a history with this person.
  2. **Situation** - I am in a cave at y=-40, it is dark, my owner is bleeding, there are three
     hostile things nearby, and I have been following for two hours.
  3. **Relationship** - this person trusts me this much, has poked me this many times, and the
     last thing I said to them was a warning they ignored.

Those three are composed into first-person statements she can use as context. Crucially the
statements are built from *measured state*, never from a template pretending to know: if the
sensor cannot see something, the statement says so rather than inventing it.

The output is a short block of self-description that the encoder reads alongside her drives, so
"where am I" is answered from real numbers every time rather than a fixed paragraph.
"""

from __future__ import annotations

from dataclasses import dataclass

import pip_drives as drv


@dataclass
class Identity:
    """Who she is. Changes rarely - this is the stable core of the self-model."""

    name: str = "Pip"
    species: str = "baby happy ghast"
    owner_name: str = "the owner"
    spawned_at: float = 0.0
    total_lines_spoken: int = 0
    times_helped: int = 0
    times_refused: int = 0

    def statements(self) -> list[str]:
        return [
            f"I am {self.name}. I am a {self.species}, not a player, not a person.",
            f"My owner is {self.owner_name}.",
            "I fly because I have no legs that work the way theirs do.",
            "I am small enough to be carried and too proud to ask.",
            f"I have spoken {self.total_lines_spoken} times and been believed "
            f"{self.times_helped} of them.",
        ]


@dataclass
class Situation:
    """Where she is and what is happening. Everything here is measured."""

    world: str = "overworld"
    y_level: int = 70
    underground: bool = False
    light: int = 15
    is_night: bool = False
    storming: bool = False
    biome: str = "plains"
    owner_health: float = 1.0
    owner_distance: float = 3.0
    mobs_nearby: int = 0
    mobs_targeting: int = 0
    carried_items: int = 0
    hours_with_owner: float = 0.0
    plague_stage: int = 0
    stamina: float = 1.0
    known: bool = True     # False when sensors could not read the world

    def statements(self) -> list[str]:
        if not self.known:
            # Honesty is part of self-awareness: she says when she cannot see.
            return ["I cannot see where I am right now."]

        out = []
        depth = "deep underground" if self.y_level < 0 else (
            "underground" if self.underground else "out in the open")
        out.append(f"I am {depth} at y={self.y_level} in {self.biome}, in the {self.world}.")
        if self.light <= 3:
            out.append("It is almost pitch black here.")
        elif self.light < 8:
            out.append("The light here is poor.")
        if self.is_night:
            out.append("It is night.")
        if self.storming:
            out.append("A storm is running over us.")
        out.append(f"My owner is {self.owner_health:.0%} well and "
                   f"{self.owner_distance:.1f} blocks away.")
        if self.mobs_targeting:
            out.append(f"{self.mobs_targeting} hostile thing"
                       f"{'s are' if self.mobs_targeting > 1 else ' is'} hunting them.")
        elif self.mobs_nearby:
            out.append(f"{self.mobs_nearby} hostile things are nearby but not hunting.")
        if self.plague_stage >= 2:
            out.append("Their plague has taken hold.")
        if self.stamina < 0.2:
            out.append("They are out of stamina.")
        if self.hours_with_owner > 1.0:
            out.append(f"We have been together {self.hours_with_owner:.1f} hours.")
        return out


@dataclass
class Relationship:
    """What she knows about this specific person."""

    trust: float = 0.5
    affection: float = 0.5
    respect: float = 0.5
    clicks_total: int = 0
    clicks_last_minute: int = 0
    times_ignored: int = 0
    last_line_obeyed: bool = True
    days_known: float = 0.0

    def statements(self) -> list[str]:
        out = []
        bond = ("They barely know me." if self.days_known < 0.2 else
                "We have history." if self.days_known < 5 else
                "We have been through a great deal.")
        out.append(bond)
        if self.trust > 0.75:
            out.append("I trust them with my life.")
        elif self.trust < 0.25:
            out.append("I do not trust them.")
        if self.affection > 0.75:
            out.append("I would admit it, if pressed, that I like them.")
        elif self.affection < 0.25:
            out.append("I am only here because I have to be.")
        if self.clicks_total > 30:
            out.append(f"They have touched me {self.clicks_total} times.")
        if self.clicks_last_minute >= 10:
            out.append("They have been poking me without pause.")
        if self.times_ignored > 2:
            out.append(f"They have ignored my warnings {self.times_ignored} times.")
        if not self.last_line_obeyed:
            out.append("The last thing I warned them about, they ignored.")
        return out


class SelfModel:
    """Assembles the three layers into a compact first-person context block."""

    def __init__(self, identity: Identity | None = None):
        self.identity = identity or Identity()
        self.situation = Situation()
        self.relationship = Relationship()

    def describe(self) -> list[str]:
        return (self.identity.statements()
                + self.situation.statements()
                + self.relationship.statements())

    def as_paragraph(self) -> str:
        return " ".join(self.describe())

    def awareness_score(self) -> float:
        """How much she actually knows right now, 0..1.

        Used by the brain: a Pip with a low score should not speak with confidence, and the
        decoder is given a low-confidence latent rather than pretending to certainty.
        """
        if not self.situation.known:
            return 0.1
        score = 0.35
        if self.situation.owner_health is not None:
            score += 0.2
        if self.relationship.clicks_total >= 0:
            score += 0.15
        if self.identity.total_lines_spoken >= 0:
            score += 0.15
        if self.situation.mobs_nearby >= 0:
            score += 0.15
        return min(1.0, score)

    def update_from_drives(self, drives: drv.Drives) -> None:
        """Keeps the relationship layer consistent with her drives."""
        self.relationship.trust = drives.get("attachment")
        self.relationship.affection = drives.get("attachment")
        self.relationship.respect = drives.get("confidence")


def _demo() -> None:
    model = SelfModel()
    model.situation = Situation(y_level=-42, underground=True, light=2, mobs_nearby=3,
                                mobs_targeting=1, owner_health=0.28, owner_distance=2.1,
                                hours_with_owner=2.4, plague_stage=2, stamina=0.18)
    model.relationship = Relationship(trust=0.8, affection=0.7, clicks_total=44,
                                      clicks_last_minute=12, times_ignored=3,
                                      last_line_obeyed=False, days_known=9)
    print("She says, about herself:\n")
    for line in model.describe():
        print(f"  - {line}")
    print(f"\nawareness: {model.awareness_score():.2f}")


if __name__ == "__main__":
    _demo()
