#!/usr/bin/env python3
"""Pip's movement chosen by will.

In FOLLOW mode Pip still follows - that is not negotiable - but *how* it follows comes from its
drives, exactly as a real animal's gait expresses its mood:

    vigilant + low confidence   hangs back, higher, wider        (wary of the owner too)
    protective + attached       tucks in close, low, intercepts  (would take the hit)
    irritated                   trails behind, drifts, sulks
    attention-starved           hovers in front, blocks the view
    curious                     wanders wider, peels off to look at things
    exhausted                   lags, lower, slower, drifts down

This module produces a *target offset* and a *speed factor*; the Java flight controller turns
that into smooth arcs. Keeping the intent here means movement and speech read from the same
drive state, so a resentful Pip sounds resentful *and* keeps its distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pip_drives as drv


@dataclass
class MovementWill:
    """What Pip wants its body to do, expressed relative to the owner."""
    distance: float        # preferred horizontal distance in blocks
    height: float          # preferred vertical offset in blocks
    side_angle: float      # preferred bearing around the owner (radians)
    speed_factor: float    # multiplier on the mode's base speed
    orbit_rate: float      # how quickly the bearing drifts (radians/tick)
    jitter: float          # nervous micro-movement
    commit: float          # 0 = drifts loosely, 1 = holds the chosen spot


# Values chosen so a fresh companion (all drives near baseline) produces an ordinary,
# pleasant follow: ~3.4 blocks out, 1.6 up, gently orbiting.
BASELINE_DISTANCE = 3.4
BASELINE_HEIGHT = 1.6
BASELINE_SPEED = 1.0
BASELINE_ORBIT = 0.010
BASELINE_JITTER = 0.0


def _bias(value: float, baseline: float) -> float:
    """How far above/below baseline a drive is, in a usable -1..1 range."""
    return max(-1.0, min(1.0, (value - baseline) * 3.0))


def will_for(drives: drv.Drives, mode: str, rng_phase: float = 0.0) -> MovementWill:
    """Derives a movement will from the drive state.

    `mode` is the owner's command (follow / stay / wander). Follow is still honoured: the
    distance stays inside a band the modes require, the drives only choose the point within
    it.
    """
    attachment = drives.get("attachment")
    protect = drives.get("protectiveness")
    vigilant = drives.get("vigilance")
    irrit = drives.get("irritation")
    attention = drives.get("attention_hunger")
    conf = drives.get("confidence")
    curious = drives.get("curiosity")
    fatigue = drives.get("fatigue")

    distance = BASELINE_DISTANCE
    height = BASELINE_HEIGHT
    speed = BASELINE_SPEED
    orbit = BASELINE_ORBIT
    jitter = BASELINE_JITTER
    commit = 0.6
    side = rng_phase

    # --- attachment: how tight it wants to be --------------------------------
    distance -= _bias(attachment, 0.40) * 1.1
    if attachment >= 0.85:
        distance -= 0.7          # extreme attachment crowds the owner
        height -= 0.25

    # --- protectiveness: close in and get between ----------------------------
    # A protective creature does not back away from what it is protecting. The earlier
    # version increased distance here, which meant a Pip screaming "get down" was also
    # drifting away from the owner - the body contradicting the voice.
    protect_bias = _bias(protect, 0.50)
    distance -= protect_bias * 0.9
    height -= protect_bias * 0.35
    if protect >= 0.85:
        commit = 0.95            # a protective Pip holds its post, close in
        distance = min(distance, 2.2)

    # --- vigilance + low confidence: give everyone room ----------------------
    # Fear is *fast*, not slow. An earlier version pushed speed down here, which made a
    # terrified Pip crawl away from a threat - the opposite of how fear actually behaves.
    # Distance comes from caution; speed comes from adrenaline.
    fear = max(0.0, _bias(vigilant, 0.25)) * (1.0 - conf * 0.5)
    distance += fear * 1.15
    height += fear * 1.0
    speed += fear * 0.55
    jitter += fear * (1.0 - conf) * 0.5

    # --- irritation: pull away, drift, stop caring ---------------------------
    distance += _bias(irrit, 0.10) * 1.9
    height += _bias(irrit, 0.10) * 0.6
    speed -= _bias(irrit, 0.10) * 0.30
    commit -= _bias(irrit, 0.10) * 0.45
    orbit += max(0.0, _bias(irrit, 0.10)) * 0.012

    # --- attention hunger: get in the way ------------------------------------
    distance -= _bias(attention, 0.35) * 1.5
    height += _bias(attention, 0.35) * 0.35
    if attention >= 0.85:
        side = rng_phase + math.pi * 0.15   # hovers just ahead of the owner's line of sight

    # --- curiosity: wander off the leash -------------------------------------
    distance += _bias(curious, 0.55) * 1.8
    orbit += max(0.0, _bias(curious, 0.55)) * 0.020
    commit -= _bias(curious, 0.55) * 0.25

    # --- confidence: steadier, faster ---------------------------------------
    speed += _bias(conf, 0.45) * 0.22
    hold = max(0.0, _bias(conf, 0.45))
    commit += hold * 0.15
    jitter *= max(0.15, 1.0 - conf)

    # --- fatigue: lag, sink, stop caring ------------------------------------
    # Exhaustion and fear fight each other: a terrified Pip flees, but a terrified *and*
    # exhausted one cannot. That tension is what makes EXTREME fatigue feel heavy.
    tired = max(0.0, _bias(fatigue, 0.15))
    distance += tired * 1.2
    height -= tired * 0.9
    speed -= tired * 0.55 * (1.0 - fear * 0.4)
    commit -= tired * 0.35

    # --- the mode still wins -------------------------------------------------
    if mode == "stay":
        distance = 0.0
        speed = 0.0
        orbit = 0.0
        height = max(0.8, height)
        commit = 1.0
    elif mode == "wander":
        distance = max(distance, 3.0) + 2.5
        orbit += 0.018
        speed = max(0.35, speed * 0.8)
    else:  # follow
        # Never let mood break the contract: Pip must stay close enough to follow.
        distance = max(1.6, min(6.5, distance))

    # STAY is an explicit command and outranks mood entirely: speed must be able to reach
    # zero, so the usual "never fully stop" floor is skipped in that mode.
    min_speed = 0.0 if mode == "stay" else 0.15

    return MovementWill(
        distance=round(distance, 3),
        height=round(max(0.4, min(6.0, height)), 3),
        side_angle=round(side, 3),
        speed_factor=round(max(min_speed, min(1.6, speed)), 3),
        orbit_rate=round(max(0.0, min(0.05, orbit)), 4),
        jitter=round(max(0.0, min(0.6, jitter)), 3),
        commit=round(max(0.0, min(1.0, commit)), 3),
    )


def describe(will: MovementWill, mode: str) -> str:
    """One-line explanation for /pip why."""
    mood = []
    if will.distance > 4.6:
        mood.append("keeping its distance")
    elif will.distance < 2.4:
        mood.append("crowding you")
    if will.height > 2.6:
        mood.append("flying high")
    elif will.height < 1.1:
        mood.append("low, guarding")
    if will.jitter > 0.25:
        mood.append("twitchy")
    if will.speed_factor < 0.6:
        mood.append("lagging")
    elif will.speed_factor > 1.25:
        mood.append("eager")
    if not mood:
        mood.append("steady")
    return f"{mode} at {will.distance:.1f} blocks, {will.height:.1f} up - " + ", ".join(mood)


# --------------------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------------------
def _demo() -> None:
    souls = {
        "fresh": drv.Drives(),
        "devoted": drv.Drives([0.95, 0.90, 0.45, 0.10, 0.30, 0.70, 0.50, 0.20]),
        "resentful": drv.Drives([0.15, 0.40, 0.45, 0.95, 0.60, 0.35, 0.30, 0.55]),
        "terrified": drv.Drives([0.50, 0.99, 0.99, 0.40, 0.10, 0.20, 0.70, 0.60]),
        "lonely": drv.Drives([0.85, 0.50, 0.30, 0.20, 0.95, 0.45, 0.40, 0.30]),
        "exhausted": drv.Drives([0.40, 0.55, 0.35, 0.45, 0.40, 0.30, 0.25, 0.95]),
        "curious": drv.Drives([0.50, 0.35, 0.25, 0.10, 0.30, 0.55, 0.98, 0.20]),
    }
    print(f"{'soul':11s} {'dist':>5s} {'hgt':>5s} {'spd':>5s} {'jit':>5s}  description")
    for name, d in souls.items():
        w = will_for(d, "follow")
        print(f"{name:11s} {w.distance:5.2f} {w.height:5.2f} {w.speed_factor:5.2f} "
              f"{w.jitter:5.2f}  {describe(w, 'follow')}")


if __name__ == "__main__":
    _demo()
