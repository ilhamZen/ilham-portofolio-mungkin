#!/usr/bin/env python3
"""Pip's emotion tags and the body action each one performs.

Text and body are driven by the same feeling. A line carries an inline marker:

    "**proud** Hmph. I told you it would work."
    "**shy** ...Don't look at me."
    "**annoyed** You are testing me."

The marker is **stripped before the player sees the line** and used to trigger an animation. That
keeps the words natural while making her body react to what she just said.

Emotion set is deliberately narrow and tsundere: prickly on the surface, warm underneath, never
gross or hostile. There is no disgust, no contempt, no cruelty - only the small humiliations and
recoveries that make a tsundere readable.
"""

from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------------------
# The emotions
# --------------------------------------------------------------------------------------
# Each emotion has: the marker name, a short description, the drives that produce it, and the
# body action it performs.
EMOTIONS: dict[str, dict] = {
    # --- warm, but embarrassed about it ---------------------------------------------
    "shy": {
        "meaning": "caught caring, looking away",
        "action": "turn_away",
        "drives": {"attachment": 0.70, "confidence": 0.35},
    },
    "flustered": {
        "meaning": "startled by a compliment, talks too fast",
        "action": "flit",
        "drives": {"attachment": 0.65, "confidence": 0.25},
    },
    "fond": {
        "meaning": "quietly pleased, will not admit it",
        "action": "orbit_slow",
        "drives": {"attachment": 0.80, "irritation": 0.20},
    },
    "proud": {
        "meaning": "showing off, chest out",
        "action": "puff_chest",
        "drives": {"confidence": 0.80},
    },
    "gleeful": {
        "meaning": "genuinely delighted, spinning",
        "action": "spin",
        "drives": {"attachment": 0.85, "curiosity": 0.75},
    },

    # --- the prickly surface ---------------------------------------------------------
    "annoyed": {
        "meaning": "poked once too often",
        "action": "turn_away",
        "drives": {"irritation": 0.65},
    },
    "huffy": {
        "meaning": "insulted but not leaving",
        "action": "puff_chest",
        "drives": {"irritation": 0.75, "attachment": 0.45},
    },
    "sulking": {
        "meaning": "withdrawn, wants to be asked",
        "action": "hover_low",
        "drives": {"irritation": 0.70, "attention_hunger": 0.70},
    },
    "indignant": {
        "meaning": "wrongly accused and making it known",
        "action": "bob_sharp",
        "drives": {"irritation": 0.80, "confidence": 0.60},
    },

    # --- protective and frightened ---------------------------------------------------
    "worried": {
        "meaning": "watching the owner too closely",
        "action": "hover_close",
        "drives": {"protectiveness": 0.80, "vigilance": 0.60},
    },
    "alarmed": {
        "meaning": "danger, no time for dignity",
        "action": "dive",
        "drives": {"vigilance": 0.90, "protectiveness": 0.80},
    },
    "fearful": {
        "meaning": "small and shaking",
        "action": "shiver",
        "drives": {"vigilance": 0.90, "confidence": 0.15},
    },

    # --- tired and wistful -----------------------------------------------------------
    "exhausted": {
        "meaning": "nothing left to give",
        "action": "sag",
        "drives": {"fatigue": 0.85},
    },
    "wistful": {
        "meaning": "remembering something good",
        "action": "drift_slow",
        "drives": {"attachment": 0.70, "fatigue": 0.50},
    },
    "lonely": {
        "meaning": "noticed the quiet",
        "action": "hover_low",
        "drives": {"attention_hunger": 0.85},
    },
}

# The body action each emotion performs. These are motion descriptions the flight controller
# understands, not animation ids - the controller turns them into velocity and rotation.
BODY_ACTIONS = {
    "turn_away": {
        "description": "turns her back to the owner and holds it there",
        "yaw_offset": 150.0,
        "duration_ticks": 40,
        "hold": True,
        "particle": "NONE",
    },
    "puff_chest": {
        "description": "inflates and lifts, presenting herself",
        "scale": 1.25,
        "lift": 0.35,
        "duration_ticks": 35,
        "particle": "HAPPY_VILLAGER",
    },
    "spin": {
        "description": "a full turn in place, wings out",
        "yaw_speed": 24.0,
        "lift": 0.45,
        "duration_ticks": 48,
        "particle": "FIREWORK",
    },
    "hover_close": {
        "description": "moves in until she is nearly touching",
        "distance": 1.2,
        "lift": 1.1,
        "duration_ticks": 60,
        "particle": "HEART",
    },
    "hover_low": {
        "description": "sinks and floats below eye level",
        "distance": 2.6,
        "lift": -0.4,
        "duration_ticks": 80,
        "particle": "ASH",
    },
    "dive": {
        "description": "drops toward the owner fast",
        "distance": 1.0,
        "lift": -0.6,
        "duration_ticks": 16,
        "particle": "CRIT",
    },
    "shiver": {
        "description": "rapid small tremor",
        "amplitude": 0.06,
        "duration_ticks": 30,
        "particle": "SMOKE",
    },
    "sag": {
        "description": "drops and tilts forward, wings slack",
        "lift": -0.7,
        "pitch": 22.0,
        "duration_ticks": 90,
        "particle": "ASH",
    },
    "orbit_slow": {
        "description": "circles the owner once, unhurried",
        "orbit": True,
        "speed": 0.4,
        "duration_ticks": 100,
        "particle": "END_ROD",
    },
    "drift_slow": {
        "description": "drifts sideways, looking at nothing",
        "speed": 0.35,
        "duration_ticks": 120,
        "particle": "CHERRY_LEAVES",
    },
    "bob_sharp": {
        "description": "two sharp vertical jerks",
        "amplitude": 0.22,
        "duration_ticks": 18,
        "particle": "ANGRY_VILLAGER",
    },
    "flit": {
        "description": "quick darts left and right",
        "speed": 1.4,
        "duration_ticks": 24,
        "particle": "NOTE",
    },
}


# --------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------
def choose_emotion(drives: dict[str, float]) -> str:
    """Picks the emotion whose defining drives are closest to the current state.

    Distance is measured only over the drives an emotion actually cares about, so an emotion with
    one strong requirement is not penalised for ignoring the rest.
    """
    best = "shy"
    best_distance = float("inf")
    for name, spec in EMOTIONS.items():
        required = spec["drives"]
        distance = 0.0
        for drive, target in required.items():
            distance += (drives.get(drive, 0.5) - target) ** 2
        distance /= len(required)
        if distance < best_distance:
            best_distance = distance
            best = name
    return best


def wrap(line: str, emotion: str) -> str:
    """Adds the inline marker the runtime strips and acts on."""
    return f"**{emotion}** {line}"


def demo() -> None:
    print(f"{'emotion':10s} {'action':12s} meaning")
    print("-" * 78)
    for name, spec in EMOTIONS.items():
        action = BODY_ACTIONS[spec["action"]]
        print(f"{name:10s} {spec['action']:12s} {spec['meaning']}")
        print(f"{'':10s} {'':12s} -> {action['description']}")

    print("\nexample lines:")
    for name in ("shy", "proud", "annoyed", "worried"):
        print("  " + wrap("Hmph. Don't read into it.", name))


if __name__ == "__main__":
    demo()
