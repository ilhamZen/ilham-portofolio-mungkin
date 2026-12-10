#!/usr/bin/env python3
"""Pip's brain, full version: drives -> perception -> urge -> voice + movement.

This is the whole creature in one file, with no neural network in the decision path. The
network's job was to map situations to actions; that job is now done by the drives, which is
what the design actually needs:

    perceive   every event from player side and server side updates the drives
    arbitrate  each drive proposes urges; an urge only fires if it beats its threshold
    express    the dominant drive colours the voice, the urge picks the subject
    move       the drives shape *how* Pip follows, without breaking the follow contract

Nothing here is a lookup table. The same event produces different words, different distance
and different willingness to act, depending on the internal state.

Run:  python3 pip_brain_v2.py
"""

from __future__ import annotations

import random

import pip_drives as drv
import pip_instinct_movement as move
import pip_perception as perc
import pip_voice as voice


class PipBrain:
    """One companion, with a continuously evolving inner life."""

    def __init__(self, seed: int = 0, name: str = "Pip") -> None:
        self.name = name
        self.drives = drv.Drives()
        self.senses = perc.PerceptionEngine()
        self.rng = random.Random(seed)
        self.phase = self.rng.random() * 6.283
        self.mode = "follow"
        self.last_line = ""
        self.log: list[dict] = []

    # ---- one thought ---------------------------------------------------------------
    def think(self, p: perc.PlayerSide, s: perc.ServerSide, so: perc.SocialSide,
              minutes: float = 0.02, plague_stage: int = 0) -> dict:
        """Perceive, drift, arbitrate, and decide whether to speak or act."""
        perceptions = self.senses.sense(p, s, so, plague_stage)

        # Drives relax toward baseline, except those held up by an ongoing situation.
        hold = {}
        if p.health_fraction < 0.35:
            hold["vigilance"] = hold["protectiveness"] = 1.0
        if s.mobs_targeting_owner:
            hold["vigilance"] = 1.0
        if plague_stage >= 2:
            hold["fatigue"] = 1.0
        self.drives.drift(minutes, hold)

        applied = {}
        for perception in perceptions:
            moved = self.drives.perceive(perception.event, perception.strength)
            applied[perception.event] = moved

        context = self.senses.context(p, s, so, perceptions)
        urge, margin, strength = drv.select_urge(self.drives, context)
        self.phase += move.will_for(self.drives, self.mode, self.phase).orbit_rate

        will = move.will_for(self.drives, self.mode, self.phase)

        result = {
            "perceived": [(q.event, round(q.strength, 2), q.detail) for q in perceptions],
            "drives": self.drives.as_dict(),
            "levels": self.drives.levels(),
            "dominant": self.drives.dominant(),
            "action": None,
            "line": "",
            "margin": round(margin, 3),
            "will": will,
            "held_back": False,
        }

        if urge is None:
            # Knowing and not acting is a result, not a failure.
            result["held_back"] = bool(perceptions)
            return result

        result["action"] = urge.action
        result["urge"] = urge.name
        if urge.action not in ("SILENT",):
            line = voice.speak(self.drives, urge.action, p.name, self.rng)
            result["line"] = line
            self.last_line = line
        return result


# --------------------------------------------------------------------------------------
# A scripted session that shows the creature changing over time
# --------------------------------------------------------------------------------------
def session() -> None:
    brain = PipBrain(seed=7, name="Pip")
    owner = "Nyx"

    def side(**kw):
        base = dict(name=owner)
        base.update(kw)
        return perc.PlayerSide(**base)

    def world(**kw):
        return perc.ServerSide(**kw)

    def social(**kw):
        return perc.SocialSide(**kw)

    print("=" * 78)
    print(" PIP - a continuous session")
    print("=" * 78)

    beats = [
        ("owner logs in", side(), world(time_of_day=6000), social(), 0),
        ("walking, calm", side(), world(time_of_day=7000), social(), 0),
        ("enters a cave", side(), world(time_of_day=7000, underground=True, y_level=30,
                                        light_level=3), social(), 0),
        ("mobs notice them", side(), world(time_of_day=7000, underground=True, y_level=30,
                                           light_level=3, mobs_nearby=4,
                                           mobs_targeting_owner=2), social(), 0),
        ("takes a hit from a mob", side(health=14.0, last_damage_cause="zombie"),
         world(time_of_day=7000, underground=True, y_level=30, light_level=3,
               mobs_nearby=4, mobs_targeting_owner=2), social(), 0),
        ("another PLAYER attacks them",
         side(health=9.0, last_damage_cause="player", last_attacker_is_player=True,
              last_attacker_name="Griefer"),
         world(time_of_day=7000, underground=True, y_level=30, light_level=3), social(), 0),
        ("bleeding badly", side(health=3.0), world(time_of_day=7000, underground=True,
                                                   y_level=30, light_level=3), social(), 0),
        ("healed up, back on the surface", side(health=20.0),
         world(time_of_day=8000, y_level=70), social(), 0),
        ("owner ignores Pip for a while", side(), world(time_of_day=9000),
         social(last_interaction_seconds=400), 0),
        ("owner right-clicks Pip", side(), world(time_of_day=9000),
         social(last_interaction_seconds=1.0), 0),
        ("night falls, storm", side(), world(time_of_day=14000, storm=True,
                                             light_level=4, mobs_nearby=2), social(), 0),
        ("friend logs in", side(), world(time_of_day=14000),
         social(friend_online=True, active_hours=90), 0),
    ]

    for label, p, s, so, plague in beats:
        # advance a couple of minutes between beats so drives can drift
        result = brain.think(p, s, so, minutes=0.8, plague_stage=plague)
        levels = result["levels"]
        bar = " ".join(f"{k[:4]}={v[:3]}" for k, v in levels.items())
        print(f"\n--- {label}")
        if result["perceived"]:
            for event, strength, detail in result["perceived"]:
                print(f"    sensed   {event} x{strength}  {detail}")
        print(f"    drives   {bar}")
        print(f"    dominant {result['dominant']} ({levels[result['dominant']]})")
        if result["action"]:
            print(f"    ACTS     {result['action']}  [{result.get('urge')}] "
                  f"(margin {result['margin']})")
            print(f"    SAYS     \"{result['line']}\"")
        else:
            note = " (noticed, chose not to act)" if result["held_back"] else ""
            print(f"    QUIET{note}")
        print(f"    MOVES    {move.describe(result['will'], brain.mode)}")


if __name__ == "__main__":
    session()
