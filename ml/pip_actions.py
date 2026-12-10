#!/usr/bin/env python3
"""Pip's actions: things she actually does, not just says.

A companion that only talks is a radio. The difference between "feels alive" and "yaps" is that she
occasionally *does something* - and the decision must come from the same place the words do, so
the action fits the sentence she just said.

Design constraints:

* **Not always.** An action fires on roughly a quarter of lines. A helper who acts every time is a
  vending machine; one who acts sometimes is a companion with judgement.
* **Fits the condition.** She will not hand you a torch in full daylight or swing at a threat that
  is not there. Every action declares which axes justify it.
* **Never free.** Each action has a cooldown, so help is occasional rather than a buff engine.
* **Small.** These are nudges: a short effect, one item, a little light. A companion who trivialises
  the game is worse than one who says nothing.

The action is attached to the line with a tag the runtime strips:

    **caring** Take this. **ACT:gift_food**

The player sees "Take this." and receives the food.
"""

from __future__ import annotations

from dataclasses import dataclass

import pip_conditions_v2 as C

# --------------------------------------------------------------------------------------
# The action vocabulary
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Action:
    tag: str
    description: str
    # Which axes and minimum values justify it. Empty means "any time it fits the moment".
    requires: dict[str, int]
    cooldown_seconds: int
    # How likely she is to choose it when it is legal.
    weight: float


ACTIONS: list[Action] = [
    # ---- survival ---------------------------------------------------------------
    Action("give_food", "drops a cooked meal", {"G": 2}, 90, 1.0),
    Action("give_potion", "drops a small healing potion", {"H": 2}, 120, 0.9),
    # Fire is its own axis (F=2), not plague (F=1). Conflating them gave a plague victim
    # fire-resistance, which is both useless and visibly wrong.
    Action("warm_you", "a brief fire-resistance nudge", {"F": 2}, 150, 0.8),
    Action("light_up", "places a temporary glow where it is dark", {"L": 2}, 60, 1.0),
    Action("lift_you", "a short slow-falling effect", {"A": 2}, 90, 1.0),

    # ---- combat ----------------------------------------------------------------
    Action("strike_one", "hits the nearest hostile once", {"T": 2}, 45, 1.0),
    Action("frighten", "startles a mob away from the player", {"T": 3}, 75, 0.7),
    Action("ally_help", "summons a friendly wolf that helps fight", {"T": 3}, 300, 0.35),
    Action("shield_you", "a short absorption barrier", {"H": 3}, 120, 0.9),

    # ---- utility ---------------------------------------------------------------
    Action("fetch_item", "picks up one dropped item for you", {"C": 2}, 40, 1.0),
    Action("mark_ore", "marks nearby ore with a sparkle", {"D": 2}, 100, 0.6),
    Action("speed_you", "a brief speed nudge on a long walk", {"C": 1}, 150, 0.5),
    Action("scout_ahead", "flies ahead and returns with a ping", {"C": 1, "P": 1}, 180, 0.4),
]

ACTION_BY_TAG = {action.tag: action for action in ACTIONS}


def eligible_actions(condition: C.Condition) -> list[Action]:
    """The actions that make sense for this condition."""
    out = []
    for action in ACTIONS:
        if all(getattr(condition, axis) >= needed
               for axis, needed in action.requires.items()):
            out.append(action)
    return out


def pick_action(condition: C.Condition, rng, chance: float = 0.26) -> Action | None:
    """Chooses an action for this moment, or None when she decides to just talk.

    The decision is deliberately biased toward *not* acting: a companion who always helps stops
    feeling like a character and starts feeling like a consumable.
    """
    if rng.random() > chance:
        return None
    options = eligible_actions(condition)
    if not options:
        return None
    return rng.choices(options, weights=[action.weight for action in options])[0]


def demo() -> None:
    import random
    rng = random.Random(3)
    print(f"{'condition':34s} {'action':16s} when")
    print("-" * 92)
    samples = [
        C.Condition(H=3, T=3),
        C.Condition(G=3),
        C.Condition(L=3, D=2),
        C.Condition(T=3),
        C.Condition(),
        C.Condition(C=2, D=2),
        C.Condition(F=1),
        C.Condition(A=2),
    ]
    for condition in samples:
        action = pick_action(condition, rng, chance=1.0)
        print(f"{condition.describe()[:33]:34s} "
              f"{(action.tag if action else 'talk only'):16s} "
              f"{(action.description if action else '')}")


if __name__ == "__main__":
    demo()
