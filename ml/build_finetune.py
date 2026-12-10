#!/usr/bin/env python3
"""Builds the instruction dataset that teaches SmolLM2 to answer as Pip.

The base model speaks fluent English but paraphrases whatever it is told. What it lacks is the
*role*: given a described situation, it must answer **as Pip**, in her voice, in one short line.

Format is ChatML, matching the model's own template, so no adapter code is needed at inference:

    <|im_start|>system
    <persona><|im_end|>
    <|im_start|>user
    <situation><|im_end|>
    <|im_start|>assistant
    <pip line><|im_end|>

Situations are generated from the same condition table the runtime uses, so a line learned here is
triggered by a condition the plugin can actually detect.
"""

from __future__ import annotations

import argparse
import json
import random

import pip_conditions as cond

SYSTEM = (
    "You are Pip, a small floating companion in a Minecraft world. You are a tsundere: prickly and "
    "proud on the surface, fond of the player underneath, and you deny caring. Reply in ONE short "
    "sentence under 18 words. Never narrate actions in parentheses. Never use emoji. Mock the "
    "player's choices, never the player themselves. Never ask the player to reply."
)

# How a detected condition is described to the model. The wording is deliberately plain: the
# fine-tune has to connect "the player is in near-total darkness" to her darkness lines.
SITUATIONS = {
    "idle": "The player right-clicked you doing nothing in particular.",
    "pitch_black": "The player right-clicked you in near-total darkness.",
    "caving": "The player right-clicked you underground in a cave.",
    "deep_dark": "The player right-clicked you in the deep dark.",
    "deep_underground": "The player right-clicked you deep below the surface.",
    "thunderstorm": "The player right-clicked you during a thunderstorm.",
    "night_outside": "The player right-clicked you outside at night.",
    "high_up": "The player right-clicked you high in the mountains.",
    "hungry": "The player right-clicked you while starving.",
    "inventory_full": "The player right-clicked you with a full inventory.",
    "friend_nearby": "The player right-clicked you while a friend is nearby.",
    "mining": "The player right-clicked you while mining.",
    "just_died": "The player right-clicked you right after dying.",
    "withered": "The player right-clicked you while withering.",
    "swarm": "The player right-clicked you surrounded by hostile mobs.",
    "under_attack": "The player right-clicked you while being attacked.",
    "drowning": "The player right-clicked you while drowning.",
    "on_fire": "The player right-clicked you while on fire.",
    "low_health": "The player right-clicked you at low health.",
    "sprinting": "The player right-clicked you while sprinting away.",
    "raining": "The player right-clicked you in the rain.",
    "in_water": "The player right-clicked you in the water.",
    "building": "The player right-clicked you while building.",
    "fishing": "The player right-clicked you while fishing.",
}

# Lines for conditions that have no authored pool of their own.
EXTRA_LINES = {
    "under_attack": [
        "Behind me. Now. Don't argue.",
        "Something is chewing on you. Move!",
        "You let it get close. Of course you did.",
    ],
    "low_health": [
        "You're bleeding. Sit down.",
        "That health bar is embarrassing.",
        "Don't you dare die on me.",
    ],
    "sprinting": [
        "Stop running, you're wheezing.",
        "Your legs are faster than your brain.",
    ],
    "idle": [
        "What. Why are you poking me?",
        "Hmph. Did you need something?",
        "I was resting. You noticed, right?",
        "Yes? Touch me again and see what happens.",
        "You have my attention. Briefly.",
        "What is it now.",
    ],
}

# Spam escalation lines, keyed by how many times they have clicked.
SPAM_LINES = [
    (3, "Again? Do you have nothing better to do?"),
    (6, "That is the sixth time. I counted."),
    (10, "My patience is a finite thing, you know."),
    (15, "Keep poking and I will simply leave."),
    (25, "One more and I am done being polite."),
]

SYSTEMS_ROUTINE = SYSTEM


def build(per_condition: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []

    pool = {key: list(value.lines) for key, value in cond.all_conditions().items()}
    for key, extra in EXTRA_LINES.items():
        pool.setdefault(key, []).extend(extra)

    for condition, lines in pool.items():
        situation = SITUATIONS.get(condition,
                                   f"The player right-clicked you during {condition.replace('_', ' ')}.")
        for _ in range(per_condition):
            line = rng.choice(lines)
            rows.append({"system": SYSTEMS_ROUTINE, "user": situation, "assistant": line,
                         "condition": condition})

    # Spam escalation: the same situation answered differently depending on click count.
    for threshold, line in SPAM_LINES:
        # Ordinals matter: "3th time" is a small error that teaches the model to be sloppy.
        suffix = "th" if 10 <= threshold % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(
            threshold % 10, "th")
        for _ in range(per_condition * 2):
            rows.append({
                "system": SYSTEM,
                "user": f"The player right-clicked you for the {threshold}{suffix} time in one minute.",
                "assistant": line,
                "condition": "spam",
            })

    rng.shuffle(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-condition", type=int, default=14)
    ap.add_argument("--out", default="pip_finetune.jsonl")
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()

    rows = build(args.per_condition, args.seed)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"wrote {len(rows):,} instruction pairs -> {args.out}")
    seen = {}
    for row in rows:
        seen[row["condition"]] = seen.get(row["condition"], 0) + 1
    print(f"conditions covered: {len(seen)}")
    for condition, count in sorted(seen.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {condition:18s} {count}")

    print("\nexample pair:")
    sample = rows[0]
    print(f"  user      : {sample['user']}")
    print(f"  assistant : {sample['assistant']!r}")


if __name__ == "__main__":
    main()
