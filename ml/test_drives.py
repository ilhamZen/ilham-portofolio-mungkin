#!/usr/bin/env python3
"""Behavioural tests for Pip's drives.

These assert the properties the design promises, not implementation details:

  * every drive is always a valid level
  * the same event produces different outcomes under different inner states
  * "knows the event but does not act" is reachable
  * speech is chosen by desire, so the register changes with the drives
  * movement expresses mood without ever breaking the follow contract
"""

from __future__ import annotations

import random

import pip_brain_v2 as brain_mod
import pip_drives as drv
import pip_instinct_movement as mov
import pip_perception as perc
import pip_voice as voice

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  PASS  {message}")
    else:
        FAILURES.append(message)
        print(f"  FAIL  {message}")


# --------------------------------------------------------------------------------------
def test_levels() -> None:
    print("\ndrives occupy valid levels")
    for value in (0.0, 0.29, 0.30, 0.59, 0.60, 0.84, 0.85, 1.0):
        level = drv.level_of(value)
        check(0 <= level <= 3, f"{value:.2f} -> {drv.LEVEL_NAMES[level]}")

    d = drv.Drives([2.0] * drv.NUM_DRIVES)
    check(all(v == 1.0 for v in d.values), "out-of-range drives clamp to 1.0")
    d = drv.Drives([-3.0] * drv.NUM_DRIVES)
    check(all(v == 0.0 for v in d.values), "negative drives clamp to 0.0")


def test_event_sensitivity() -> None:
    print("\nthe same event depends on inner state")
    hit = dict(health=8.0, last_damage_cause="player",
               last_attacker_is_player=True, last_attacker_name="Griefer")

    def outcome(start: drv.Drives):
        b = brain_mod.PipBrain(seed=1)
        b.drives = start
        b.senses.prev_health = 20.0
        result = b.think(perc.PlayerSide(**hit), perc.ServerSide(), perc.SocialSide(),
                         minutes=0.0)
        return result["action"]

    devoted = drv.Drives([0.95, 0.90, 0.45, 0.10, 0.30, 0.70, 0.50, 0.20])
    resentful = drv.Drives([0.15, 0.40, 0.45, 0.95, 0.60, 0.35, 0.30, 0.55])
    exhausted = drv.Drives([0.30, 0.55, 0.40, 0.50, 0.40, 0.20, 0.30, 0.98])

    a_devoted = outcome(devoted)
    a_resentful = outcome(resentful)
    a_exhausted = outcome(exhausted)

    print(f"        devoted -> {a_devoted}")
    print(f"        resentful -> {a_resentful}")
    print(f"        exhausted -> {a_exhausted}")
    check(a_resentful != a_devoted,
          "a resentful Pip reacts differently to being attacked than a devoted one")
    check(a_exhausted != a_devoted or a_devoted is None,
          "an exhausted Pip does not simply mirror a devoted one")


def test_knows_but_does_not_act() -> None:
    print("\nPip can perceive and still choose silence")
    b = brain_mod.PipBrain(seed=2)
    # Completely spent, uninterested, low confidence: everything is too much effort.
    b.drives = drv.Drives([0.10, 0.20, 0.20, 0.30, 0.10, 0.05, 0.10, 0.99])
    result = b.think(perc.PlayerSide(health=18.0),
                     perc.ServerSide(mobs_nearby=2, mobs_targeting_owner=1),
                     perc.SocialSide(), minutes=0.0)
    check(len(result["perceived"]) > 0, "it perceived something")
    check(result["action"] is None, f"but did not act (action={result['action']})")
    check(result["held_back"], "and reports holding back rather than perceiving nothing")


def test_extreme_bias() -> None:
    print("\nEXTREME drives dominate the choice")
    b = brain_mod.PipBrain(seed=3)
    b.drives = drv.Drives([0.20, 0.30, 0.20, 0.98, 0.20, 0.30, 0.20, 0.40])
    result = b.think(perc.PlayerSide(health=7.0), perc.ServerSide(mobs_nearby=3),
                     perc.SocialSide(), minutes=0.0)
    check(result["action"] in ("SCOLD", "REFUSE_HEAL", "STEAL_COIN_TAX", None),
          f"extreme irritation produces an irritated response ({result['action']})")


def test_voice_follows_desire() -> None:
    print("\nspeech is chosen by desire")
    rng = random.Random(5)
    devoted = drv.Drives([0.95, 0.90, 0.45, 0.10, 0.30, 0.70, 0.50, 0.20])
    resentful = drv.Drives([0.15, 0.40, 0.45, 0.95, 0.60, 0.35, 0.30, 0.55])

    lines_devoted = {voice.speak(devoted, "HEAL_URGENT", "Nyx", rng) for _ in range(24)}
    lines_resentful = {voice.speak(resentful, "SCOLD", "Nyx", rng) for _ in range(24)}

    check(len(lines_devoted) > 3, "devotion produces varied lines, not one canned response")
    overlap = lines_devoted & lines_resentful
    check(not overlap, "the two souls never say the same line")
    for line in list(lines_devoted)[:3]:
        check(line[0].isupper() or line.startswith((".", "*")),
              f"line is properly cased: {line[:40]!r}")


def test_movement_keeps_follow_contract() -> None:
    print("\nmovement expresses mood but still follows")
    souls = {
        "fresh": drv.Drives(),
        "devoted": drv.Drives([0.95, 0.90, 0.45, 0.10, 0.30, 0.70, 0.50, 0.20]),
        "resentful": drv.Drives([0.15, 0.40, 0.45, 0.95, 0.60, 0.35, 0.30, 0.55]),
        "terrified": drv.Drives([0.50, 0.99, 0.99, 0.40, 0.10, 0.20, 0.70, 0.60]),
        "lonely": drv.Drives([0.85, 0.50, 0.30, 0.20, 0.95, 0.45, 0.40, 0.30]),
        "exhausted": drv.Drives([0.40, 0.55, 0.35, 0.45, 0.40, 0.30, 0.25, 0.95]),
    }
    distances = {}
    for name, d in souls.items():
        w = mov.will_for(d, "follow")
        distances[name] = w.distance
        check(1.6 <= w.distance <= 6.5, f"{name}: follow distance {w.distance:.2f} stays in band")
        check(0.4 <= w.height <= 6.0, f"{name}: height {w.height:.2f} stays in band")
        check(0.15 <= w.speed_factor <= 1.6, f"{name}: speed {w.speed_factor:.2f} is sane")

    check(len(set(round(v, 2) for v in distances.values())) >= 4,
          "different souls stand at different distances")

    stay = mov.will_for(souls["devoted"], "stay")
    check(stay.distance == 0.0 and stay.speed_factor == 0.0,
          "STAY mode still holds position regardless of mood")

    # Fear is fast, exhaustion is slow - the two must not be conflated.
    check(mov.will_for(souls["terrified"], "follow").speed_factor >
          mov.will_for(souls["exhausted"], "follow").speed_factor,
          "terrified Pip moves faster than an exhausted one")


def test_drift_and_release() -> None:
    print("\ndrives settle after a scare")
    b = brain_mod.PipBrain(seed=4)
    for _ in range(3):
        b.think(perc.PlayerSide(health=2.0), perc.ServerSide(), perc.SocialSide(), minutes=1.0)
    peak = b.drives.get("protectiveness")
    check(peak > 0.8, f"critical owner drives protectiveness up ({peak:.2f})")

    for _ in range(15):
        b.think(perc.PlayerSide(health=20.0), perc.ServerSide(), perc.SocialSide(), minutes=1.0)
    settled = b.drives.get("protectiveness")
    check(settled < peak - 0.2,
          f"and it relaxes once the owner is safe ({peak:.2f} -> {settled:.2f})")


def main() -> None:
    test_levels()
    test_event_sensitivity()
    test_knows_but_does_not_act()
    test_extreme_bias()
    test_voice_follows_desire()
    test_movement_keeps_follow_contract()
    test_drift_and_release()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S):")
        for f in FAILURES:
            print(f"  - {f}")
        raise SystemExit(1)
    print("ALL DRIVE BEHAVIOUR TESTS PASSED")


if __name__ == "__main__":
    main()
