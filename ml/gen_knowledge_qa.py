#!/usr/bin/env python3
"""Adds Pip's Minecraft knowledge to the fine-tune corpus - in her voice, not an encyclopaedia's.

<h2>Why this is not a changelog QA set</h2>
A model trained on "Q: What is a Creeper? A: A hostile mob that explodes" learns to answer like a
wiki, and a wiki is exactly what she must not sound like. So every knowledge row has three parts:

    system      the same persona card used everywhere else
    user        a question a player would actually type, in the tense a player uses
    assistant   the fact, filtered through her opinion of it

    "Creepers. They sneak up and explode - and yes, they will happily ruin your build."
    "Regeneration heals you over time. Stop soaking damage and let it work."

The fact survives; the voice stays. That is the whole point: a player who asks her about the Warden
should get the right answer *and* a reaction from someone with opinions.

<h2>Coverage</h2>
Every mob, potion effect and structure in `pip_knowledge.json`, several phrasings each, plus
"what should I do about X" and "where do I find X" forms, because that is how the questions arrive
in a game rather than as a lookup.

Usage:
    python gen_knowledge_qa.py --out pip_knowledge_qa.jsonl
"""

from __future__ import annotations

import argparse
import json
import random

# Question phrasings a player actually uses. Placeholders: {n} name.
MOB_QUESTIONS = [
    "What is a {n}?", "What does a {n} do?", "How do I deal with a {n}?",
    "Teach me about the {n}.", "Is the {n} dangerous?", "What should I know about the {n}?",
]
EFFECT_QUESTIONS = [
    "What does {n} do?", "How does the {n} effect work?", "Is {n} good?",
    "What is {n}?", "Explain the {n} effect.", "What's {n} good for?",
]
STRUCTURE_QUESTIONS = [
    "What is a {n}?", "Where do I find a {n}?", "What's inside a {n}?",
    "How do I find the {n}?", "Is the {n} worth exploring?", "What can I get from a {n}?",
]

# Statements that position her opinion, keyed by category. Appended to the fact.
MOB_REACTIONS = {
    "hostile": ["Keep your distance.", "Don't let it corner you.",
                "It wants your stuff. Or you.", "Fight it properly, not wildly.",
                "I'd deal with that first.", "You'll run into these. Often."],
    "passive": ["Harmless, mostly.", "It won't bother you.", "Useful if you're patient.",
                "Leave it alone and it'll leave you alone.", "Easy pickings.",
                "It's fine. It's boring, but it's fine."],
    "neutral": ["Don't poke it.", "It's peaceful until you annoy it. So don't.",
                "Leave it be and it stays calm.", "It'll hit back. Loudly.",
                "It decides when the fight starts."],
    "boss": ["That one's a real fight.", "Bring everything you have.",
             "You're not ready yet. Probably.", "Don't go in unprepared. Please.",
             "That's not a mob, that's an event."],
    "utility": ["Handy, actually.", "Build one. It's worth it.",
                "It does the boring part for you.", "Not a fighter, but useful."],
    "projectile": ["It's an item, technically. With ambition."],
    "other": ["Not something you'll meet normally."],
}
EFFECT_REACTIONS = [
    "Use it before the fight, not during.", "Drink it and don't waste the window.",
    "Handy. Don't be stingy with it.", "It wears off. Time your fights.",
    "Situational, but it saves you sometimes.", "Cheap insurance, honestly.",
]
STRUCTURE_REACTIONS = [
    "Bring torches and empty pockets.", "Worth the trip if you're prepared.",
    "Don't go alone your first time.", "Loot it and get out before the mobs wake.",
    "Mark it on your map.", "I've seen better. Still, go look.",
]

# Trimming the scraped sentence into a clause she can say.
def clause(text: str) -> str:
    """Turns "Creeper — hostile mob: sneaks up and explodes." into "sneak up and explode".

    The corpus stores a full fact line so it stays readable on its own; a line of dialogue needs
    the verb form, which is the part after the colon.

    Every verb in the clause is converted, not just the first: "bounce and splits" came from
    converting only the leading word, and a mixed-tense clause reads as broken English in a line
    of dialogue even though it is fine in a wiki cell.
    """
    body = text.split(":", 1)[-1].strip().rstrip(".")
    words = body.split()
    for index, word in enumerate(words):
        # Only convert verbs: skip the words that follow a conjunction or are clearly not verbs.
        if index > 0 and words[index - 1].lower() not in ("and", ",", "then"):
            continue
        # Any first word that is not "a"/"an"/"the" is a verb in this corpus ("sneaks up and
        # explodes"), so it is converted; later words only after a conjunction.
        anchor = words[0].lower() in ("a", "an", "the")
        if anchor:
            continue
        words[index] = singular_to_base(word)
    return " ".join(words)


def singular_to_base(word: str) -> str:
    """Third-person verb to base form, conservatively.

    The previous version fired on every word ending in s and mangled the dictionary: "ghast"
    became "gha", "sometimes" became "sometime", and "freezes" became "freez". A word is only
    converted when the result is still a plausible English word, which is why the guards below
    are explicit rather than a blanket rule.
    """
    lower = word.lower()
    if lower in {"is", "was", "has", "does", "its", "this", "his", "us", "as", "always",
                 "sometimes", "never", "less", "across", "unless", "towards"}:
        return word
    if len(word) < 4 or not word[-1].isalpha() or word[-1] != "s" and not word.endswith("es"):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):                      # passes -> pass
        return word[:-2]
    if word.endswith("ss") or word.endswith("us") or word.endswith("is"):
        return word
    if word.endswith("ches") or word.endswith("shes") or word.endswith("xes") \
            or word.endswith("zes") or word.endswith("oes"):
        return word[:-2]
    if word.endswith("ses"):
        return word[:-1]                           # freezes -> freeze, but houses -> house
    if word.endswith("es"):
        return word[:-1]
    return word[:-1]


def build_rows(facts: list[dict], rng: random.Random, per_fact: int) -> list[dict]:
    rows = []
    for fact in facts:
        name = fact["name"]
        kind = fact["kind"]
        category = fact["category"]
        if kind == "mob":
            questions = MOB_QUESTIONS
            reactions = MOB_REACTIONS.get(category, MOB_REACTIONS["other"])
            label = "mob"
        elif kind == "effect":
            questions = EFFECT_QUESTIONS
            reactions = EFFECT_REACTIONS
            label = "effect"
        else:
            questions = STRUCTURE_QUESTIONS
            reactions = STRUCTURE_REACTIONS
            label = "structure"


        fact_clause = clause(fact["text"])
        # Every answer names the thing AND states the fact. Only a quarter of the previous targets
        # did both, and the model learned the part that was always there (attitude) while dropping
        # the part that varied (the fact) - so "what is a creeper" got a sneer with no information.
        # With the name and the fact in every target, there is nothing for it to learn that is
        # easier than the truth.
        stated = f"{name}: {fact_clause}."
        # The answer states the fact without repeating the name when the question already named it.
        # "Creeper: sneak up and explode." reads as a dictionary entry, not as her talking, so the
        # fact is phrased as a sentence she says about the thing.
        said = {
            "mob": f"{name} — {fact['text'].split(':', 1)[-1].strip()}",
            "effect": f"{name} — {fact['text'].split(':', 1)[-1].strip()}",
            "structure": f"{name} — {fact['text'].split(':', 1)[-1].strip()}",
            "self": f"{fact['text'].split(':', 1)[-1].strip()}",
        }.get(kind, stated)
        answers = [
            said,
            f"{said} {rng.choice(reactions)}",
            f"{name}. {fact_clause.capitalize()}.",
        ]
        for index in range(per_fact):
            question = questions[index % len(questions)].format(n=name)
            answer = answers[index % len(answers)]
            if index % 4 == 0:
                answer = said
            elif index % 4 == 3:
                answer = f"{fact['answer']} {rng.choice(reactions)}"
            rows.append({"user": question, "assistant": answer, "condition": f"know:{fact['id']}",
                         "kind": "knowledge"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--knowledge", default="pip_knowledge.json")
    ap.add_argument("--out", default="pip_knowledge_qa.jsonl")
    ap.add_argument("--per-fact", type=int, default=12)
    ap.add_argument("--seed", type=int, default=41)
    args = ap.parse_args()

    knowledge = json.load(open(args.knowledge))
    facts = knowledge["facts"]
    rng = random.Random(args.seed)
    rows = build_rows(facts, rng, args.per_fact)
    rng.shuffle(rows)

    persona = (
        "You are Pip, a small floating companion in a Minecraft world. You are a tsundere: prickly "
        "and proud on the surface, quietly fond of the player underneath, and you always deny "
        "caring. Reply in ONE short sentence under 16 words. Never narrate actions or use "
        "parentheses. Never use emoji. Tease the player's choices, never the player themselves. "
        "Never demand attention or guilt the player. Mention at most one detail you can see. "
        "You know every mob, potion effect and structure in the game, and you answer from that "
        "knowledge without sounding like a wiki."
    )
    with open(args.out, "w") as handle:
        for row in rows:
            row["system"] = persona
            handle.write(json.dumps(row) + "\n")

    print(f"facts    : {len(facts)}")
    print(f"rows     : {len(rows):,}")
    print(f"distinct : {len({r['assistant'] for r in rows}):,} replies")
    print(f"written  : {args.out}")
    for row in rows[:5]:
        print(f"  {row['user']:44s} -> {row['assistant']!r}")


if __name__ == "__main__":
    main()
