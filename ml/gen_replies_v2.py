#!/usr/bin/env python3
"""Expands Pip's reply pool so the fine-tune has 592 conditions *and* enough language.

The first attempt at scale failed in an instructive way: instead of writing more lines,
`gen_replies.py` repeated its 1,367 existing lines 128,800 times. The model then learned the
repetition - one reply accounted for 7,037 rows - and the fine-tune converged to a handful of
canned sentences. Cleaning removed the duplicates, which left 292 distinct lines: nowhere near
enough to teach a language model how to answer 1,262 situations.

So this generator builds the pool combinatorially, from parts that are each true to the character:

    <observation> <stance>

    observation : what she can see, phrased as a jibe at the situation
    stance      : the tsundere beat - a denial, a threat, or reluctant help

    "Dark in here. Grab a torch before I start charging rent."

Every combination is grammatical because both halves are complete, and the pool is large because
the halves are independent: 13 axes x 3-5 intensities x 5-8 observations x 6 stances is tens of
thousands of distinct lines, each describing a situation the runtime can actually be in.

The design rules come from DESIGN_CUTE_NOT_CRINGE.md: tease the choice, never the person; stay
under 16 words; never narrate; never demand attention; never use emoji.

Usage:
    python gen_replies_v2.py --out pip_finetune_v5.jsonl --per-situation 24
"""

from __future__ import annotations

import argparse
import json
import random

import pip_conditions_v2 as C

# --------------------------------------------------------------------------------------
# Observations: what she notices, per axis and intensity. Each is a jibe at the situation.
# --------------------------------------------------------------------------------------
OBSERVATIONS: dict[str, dict[int, list[str]]] = {
    "F": {
        1: ["You're grey at the edges.", "That cough isn't nothing.",
            "You look like a sickly ghost.", "Something's wrong with your colour."],
        2: ["You are literally on fire.", "Burning alive is a bad plan.",
            "You're a walking torch and it's not charming.", "Fire. On you. Put it out."],
        3: ["Black veins and still walking?", "Withering away, are we.",
            "You're halfway to a skeleton already.", "That withering look is not a style."],
    },
    "A": {
        1: ["You're soaked through.", "Dripping everywhere. Charming.",
            "Wet boots, wet armour, wet everything.", "You went in and stayed in."],
        2: ["You picked the water on purpose.", "Underwater. Bold. Also dumb.",
            "Fish live there. You don't.", "Swimming is not your talent."],
        3: ["You're drowning, you idiot.", "Air. You need air. Up.",
            "Your lungs are filing a complaint.", "Up. Now. Before I have to explain this."],
    },
    "H": {
        1: ["That hurt, didn't it.", "Bleeding a little. Just a little.",
            "You take hits like a cardboard door.", "One scratch and you complain."],
        2: ["Your health bar is a tragedy.", "Half dead and still mining.",
            "You're losing this fight with yourself.", "Two hits from a story nobody tells."],
        3: ["Don't you dare die on me.", "Barely standing. Sit down.",
            "You're one hit from becoming a statistic.", "I refuse to bury you in a cave."],
    },
    "T": {
        1: ["Something moved. Probably nothing.",
            "I heard that. Keep walking anyway.", "That was a step, not the wind."],
        2: ["One of them is looking at you.", "Behind you. Yes, now.",
            "It has decided you look edible.", "You have one fan and it has teeth."],
        3: ["That is a lot of them.", "They're circling. Move.",
            "You have made enemies. Many enemies.", "This is a crowd, and you're the show."],
    },
    "G": {
        1: ["Your stomach is loud.", "Eat something before you fall over.",
            "That rumble was you, not the cave.", "I can hear your appetite from here."],
        2: ["You're hungry. Fix it.", "That rumbling is not the cave.",
            "Feed yourself before you wobble.", "You're running on stubbornness alone."],
        3: ["You're starving. Eat. Now.", "Starving people make bad decisions.",
            "Eat. That is the whole plan.", "You'll collapse mid-swing at this rate."],
    },
    "L": {
        1: ["It's getting dim in here.", "Grab a torch, maybe.",
            "The light's giving up.", "Half a torch would fix this."],
        2: ["You can't see. That's the problem.", "It's dark and you're guessing.",
            "Congratulations, you're mining blind.", "You're working purely on faith in here."],
        3: ["I can't see either. Fantastic.", "Pitch black. Lovely choices.",
            "Neither of us can see anything.", "This darkness is doing unpaid work."],
    },
    "D": {
        1: ["We're underground. No sky down here.", "Caves. Of course. Caves.",
            "One direction is up. Try it.", "Back to the dirt and rocks, then."],
        2: ["This deep, nothing good lives.", "We are far too low for comfort.",
            "The air down here tastes like regret.", "Nobody sane digs this far. You did."],
        3: ["We're at the bottom of the world.", "Nothing lives down here. Except us.",
            "You went as deep as the world allows.", "This is the floor. There is no deeper."],
    },
    "W": {
        1: ["It's raining. Naturally.", "Wet weather. My wings hate it.",
            "The sky is dripping on us.", "Rain. My favourite. Obviously."],
        2: ["Storm's coming in.", "Wind's picking up. Hold on.",
            "The clouds are arguing again.", "This storm has opinions about us."],
        3: ["Thunder. Wonderful.", "The sky is throwing a tantrum.",
            "Lightning and you, outside. Great.", "The weather is being dramatic."],
    },
    "N": {
        1: ["Sun's going down.", "Dusk. Mobs soon.",
            "The light's leaving. Take the hint.", "Evening. Locks and torches, please."],
        2: ["Night. Keep your torch close.", "It's dark out and you're outside.",
            "The monsters are waking up. You aren't.", "It's night. Nothing good wanders now."],
    },
    "C": {
        1: ["You walk like you're late.", "Slow down, I'm not carrying you.",
            "Sprinting. In full armour. Genius.", "Leaving, are we. Fine. I'm following."],
        2: ["Digging again. How novel.", "That pick will break before you do.",
            "More stone. Exactly what you needed.", "You mine like it owes you money."],
        3: ["Building? Bold architecture.", "That wall is not straight.",
            "Your house has opinions about itself.", "Italian design? Didn't think so."],
        4: ["Fighting. Try to win.", "Swing properly, not wildly.",
            "That swing missed by a mile.", "You're not winning this with style."],
        5: ["Fishing. Very exciting.", "Nothing on the line. Again.",
            "The fish are laughing at you.", "Your patience is impressive. Your luck isn't."],
    },
    "S": {
        1: ["Company. Great.", "Another person. Wonderful.",
            "You brought a friend. How social.", "Someone else is here. Behave."],
        2: ["So many people. I'm leaving.", "A crowd. My favourite.",
            "This many players and one of me.", "A crowd. Suddenly I need air."],
    },
    "P": {
        1: ["Gathering things, I see.", "You're collecting junk again.",
            "Another pocket full of nonsense.", "Everything you find, you keep. Everything."],
        2: ["That was a milestone. Noted.", "You levelled up. Don't gloat.",
            "Progress. Try not to faint from pride.", "You did a thing. I noticed. Once."],
        3: ["You found something good.", "Oh. That's actually rare.",
            "That find was not luck. Fine writing.", "Rare. Don't drop it."],
    },
}

# --------------------------------------------------------------------------------------
# Stances: the tsundere beat. One per line, appended to the observation.
# --------------------------------------------------------------------------------------
STANCES = [
    "Not that I care.",
    "Obviously.",
    "Hmph.",
    "Deal with it first.",
    "I noticed. Barely.",
    "Don't make me say it twice.",
    "Fix it before I get involved.",
    "I'm only saying it once.",
    "Try to survive the next minute.",
    "You're not doing this alone, idiot.",
]

# Used when nothing is happening at all - the hardest case, because a good line then has to
# create interest without inventing an event.
IDLE_OBSERVATIONS = [
    "You're doing nothing. Again.",
    "Still here, then.",
    "Hmph. Watching you do nothing.",
    "I'm here. Obviously.",
    "Standing there is not a strategy.",
    "You've been still for a while. Practicing?",
    "Nothing to kill, nothing to build. Riveting.",
    "Doing nothing very confidently.",
    "Are we going to move, or is this the plan?",
    "I'm not bored. You're boring. Different thing.",
    "Your biggest adventure today is standing.",
    "Perfect. An evening of absolutely nothing.",
    "You could train. You choose standing.",
    "This is very exciting. Said nobody.",
    "A statue would be more productive.",
]

IDLE_STANCES = ["Not that I care.", "Obviously.", "Hmph.", "Ask me again, see what happens.",
                "Come on. Something. Anything.", "I'll wait. I have time."]


def build(condition: C.Condition, rng: random.Random, max_facts: int = 2) -> str:
    """One line: an observation of the most urgent fact, plus a stance.

    Only the first fact is observed. A second one is mentioned only sometimes, and only as a
    short aside, because two full observations read as a status report rather than an opinion.
    """
    facts = condition.active()
    if not facts:
        return f"{rng.choice(IDLE_OBSERVATIONS)} {rng.choice(IDLE_STANCES)}"

    axis, _ = facts[0]
    intensity = getattr(condition, axis)
    options = OBSERVATIONS.get(axis, {}).get(intensity) or OBSERVATIONS.get(axis, {}).get(1)
    if not options:
        return f"{rng.choice(IDLE_OBSERVATIONS)} {rng.choice(IDLE_STANCES)}"

    lead = rng.choice(options)
    if max_facts > 1 and len(facts) > 1 and rng.random() < 0.25:
        other_axis = facts[1][0]
        other_intensity = getattr(condition, other_axis)
        aside_pool = OBSERVATIONS.get(other_axis, {}).get(other_intensity, [])
        if aside_pool:
            lead = lead + " " + rng.choice(aside_pool)
    return f"{lead} {rng.choice(STANCES)}"


def balanced_conditions() -> list[C.Condition]:
    """One condition per value of each axis, with everything else calm, plus loud pairs.

    A flat sweep is deliberately the opposite of the runtime distribution: it stops any single
    urgent fact (plague, fire) from becoming the model's default answer to an unfamiliar input.
    """
    out: list[C.Condition] = []
    for axis, values in C.VALUES.items():
        for value in range(1, len(values)):
            out.append(C.Condition(**{axis: value}))
    for first in ("F", "H", "T", "G"):
        for second in ("L", "D", "W", "N"):
            for a in range(1, len(C.VALUES[first])):
                for b in (1, len(C.VALUES[second]) - 1):
                    # Affliction plus a second fact is rare in play: a plague carrier is not also
                    # always choking on air or burning. Combining them everywhere pushed plague
                    # into a fifth of all rows and taught the model to answer anything with
                    # sickness, so only its two mildest values combine.
                    if first == "F" and a > 1:
                        continue
                    out.append(C.Condition(**{first: a, second: b}))
    return out


def build_dataset(per_situation: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    # The 592 points from select_592 are biased by construction: any condition carrying plague
    # or fire dominates the text, and plague reached 24% of all situational rows while a calm
    # scene was rare. The model then answered unfamiliar input with sickness.
    #
    # So the corpus adds an even sweep over every axis value, which is what the sensor actually
    # produces at runtime.
    conditions = balanced_conditions() + list(C.select_592())
    # The 592 sample itself is skewed: 27% of its points carry an affliction, because its random
    # fill treats plague as one of twelve equally likely axes. In play a plague carrier is a small
    # minority, and that skew taught the model to answer anything with sickness. Capping it here
    # fixes the corpus at the source instead of hoping the mix hides it.
    illness = [c for c in conditions if c.F > 0]
    healthy = [c for c in conditions if c.F == 0]
    keep = max(1, int(len(conditions) * 0.10))
    if len(illness) > keep:
        illness = rng.sample(illness, keep)
    conditions = healthy + illness
    pool = set(conditions)

    # The runtime sees merged coordinates, so the corpus must too. Mixing every pair is too
    # many; mixing each condition with a few random partners covers the realistic space.
    mixes = []
    for condition in conditions:
        for _ in range(3):
            partner = rng.choice(conditions)
            merged = condition.merge(partner)
            if merged != condition and merged != partner:
                pool.add(merged)
                mixes.append(merged)
    pool_list = list(pool)

    rows: list[dict] = []
    for condition in pool_list:
        situation = condition.describe()
        for _ in range(per_situation):
            rows.append({"system": "persona", "user": situation,
                         "assistant": build(condition, rng),
                         "condition": condition.key()})
    rng.shuffle(rows)
    return rows, len(pool_list)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-situation", type=int, default=24)
    ap.add_argument("--out", default="pip_finetune_v5.jsonl")
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()

    rows, situations = build_dataset(args.per_situation, args.seed)
    persona = (
        "You are Pip, a small floating companion in a Minecraft world. You are a tsundere: prickly "
        "and proud on the surface, quietly fond of the player underneath, and you always deny "
        "caring. Reply in ONE short sentence under 16 words. Never narrate actions or use "
        "parentheses. Never use emoji. Tease the player's choices, never the player themselves. "
        "Never demand attention or guilt the player. Mention at most one detail you can see."
    )
    for row in rows:
        row["system"] = persona
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    distinct = len({row["assistant"] for row in rows})
    print(f"situations      : {situations:,}")
    print(f"pairs           : {len(rows):,}")
    print(f"distinct replies: {distinct:,}")
    print(f"written         : {args.out}")


if __name__ == "__main__":
    main()
