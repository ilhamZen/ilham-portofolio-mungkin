#!/usr/bin/env python3
"""Builds Pip's speech corpus: her voice, conditioned on her drives.

A companion is judged on what she says, not on how many characters she can spell. An earlier
version concatenated a random opener, body and tail. It produced tens of thousands of lines,
but many were not sentences ("Told you. behind the pillar.") and a language model trained on
them faithfully learned the mess.

This version composes from **grammar-safe frames**: a complete sentence with slots whose
fillers agree with it. Every line is a real sentence, and the variety comes from choosing a
frame and filling its slots, not from gluing unrelated clauses together. Each line is tagged
with the drive state that produced it, so a generator can be steered at inference time.

Usage:
    python pip_corpus.py --out corpus.txt --count 300000
"""

from __future__ import annotations

import argparse
import json
import random

import pip_drives as drv

REGISTERS = ["warm", "cold", "afraid", "tired", "bright", "hollow", "sad", "proud"]

# --------------------------------------------------------------------------------------
# Interjections and tags. These are complete sentences on their own, so they can be attached
# to any frame without breaking grammar.
# --------------------------------------------------------------------------------------
OPENERS = {
    "warm": ["Hmph.", "Oh.", "Mm.", "There you are.", "About time.", "Hello again.", "Ha."],
    "cold": ["Tch.", "Hm.", "Figures.", "How predictable.", "You again.", "Naturally.", "Really."],
    "afraid": ["Wait.", "No.", "Don't-", "Get down.", "It's close.", "Not again-", "Stay where I can see you."],
    "tired": ["Ugh.", "Mm.", "Hah...", "Not now...", "Give me a second.", "Hah... okay."],
    "bright": ["Oh!", "Look!", "Hm?", "Oh, finally.", "Well, look at that.", "Now this is interesting."],
    "hollow": ["...Right.", "Is that so.", "I suppose.", "Sure. Whatever.", "Mm."],
    "sad": ["...Hey.", "Oh. It's you.", "You came back.", "Mm.", "Hm."],
    "proud": ["See?", "Ha.", "Told you.", "Hmph.", "As predicted.", "I said so."],
}

TAILS = {
    "warm": ["...Don't make me repeat myself.", "I mean it.", "...Anyway.", "That's all.",
             "Don't be weird about it.", "Just so you know."],
    "cold": ["Don't expect it again.", "Understand?", "That's the last time.", "Tch.",
             "Stop making that face.", "Don't push me."],
    "afraid": ["Please.", "Stay close.", "Don't-", "Just move.", "Don't look back.", "I've got you."],
    "tired": ["...", "Just let me rest.", "Wake me later.", "Mm.", "Don't go far.",
              "Give me a moment.", "I'll catch up. Probably."],
    "bright": ["Look at it!", "...Hm.", "Oh, I like that.", "Go on, touch it.", "Fascinating."],
    "hollow": ["It doesn't matter.", "Forget it.", "Same as always.", "Sure. Whatever.",
               "It changes nothing.", "I stopped counting."],
    "sad": ["...Not that I minded.", "It's fine. Really.", "...Anyway.", "It's okay.",
            "I'll be here.", "You don't have to explain."],
    "proud": ["You're welcome.", "Obviously.", "Don't look so surprised.", "I'm waiting for an apology.",
              "Say thank you.", "Told you so."],
}

# --------------------------------------------------------------------------------------
# Slot banks. Every filler is chosen to agree with every frame that uses it.
# --------------------------------------------------------------------------------------
SLOTS = {
    "state": ["bleeding", "shaking", "pale", "limping", "tired", "cold", "hurt",
              "out of breath", "barely standing", "not okay", "still standing"],
    "body": ["arm", "shoulder", "leg", "side", "face", "wrist", "neck", "back"],
    "body_state": ["shaking", "cold", "torn up", "bleeding", "steady", "trembling",
                   "bruised", "warm"],
    "threat": ["that thing", "it", "the creeper", "the skeleton", "the dark", "the water",
               "the drop", "that shape", "whatever is down there"],
    "threat_plural": ["the others", "they", "those things", "the rest of them"],
    "place": ["cave", "ridge", "water", "dark", "corridor", "room", "deep", "surface",
              "forest", "mine", "ceiling", "floor"],
    "adj_place": ["too quiet", "wrong", "warm", "breathing", "older", "too still",
                  "familiar", "hungry", "not natural"],
    "item": ["torch", "armour", "sword", "pack", "map", "compass", "lantern", "pick"],
    "item_state": ["dying", "drifting", "heavy", "cracked", "warm", "wrong",
                   "barely holding", "out of charge"],
    "verb_past": ["waited", "listened", "watched", "stayed", "counted", "circled",
                  "kept still", "held my breath"],
    "time": ["a while", "all night", "too long", "a long time", "most of the day"],
    "time_count": ["hours", "minutes", "days", "nights"],
    "wing_state": ["heavy", "dim", "tired", "aching", "stiff", "cold"],
    "adj_feel": ["worried", "tired", "angry", "glad", "proud", "scared", "sorry", "relieved"],
    "verb_base": ["move", "look", "stop", "wait", "listen", "breathe", "sit", "stay"],
    "direction": ["left", "right", "behind you", "above you", "down", "back", "ahead"],
    "reason": ["the quiet", "the dark", "your absence", "the cold", "the storm",
               "the long road", "the empty house", "the silence", "the rain"],
    # Contact slots: used by the right-click reaction families below.
    "touch_count": ["once", "twice", "three times", "the ninth time", "again and again",
                    "one more time", "every single time"],
    "touch_verb": ["poke", "tap", "push", "prod", "pat", "nudge", "hit"],
    "patience_word": ["patience", "temper", "grace", "tolerance", "forbearance",
                       "good mood", "willingness"],
}

# --------------------------------------------------------------------------------------
# Frames. Each is one complete, grammatical sentence (or two short ones that belong
# together). Anything dropped into the slots keeps it a sentence.
# --------------------------------------------------------------------------------------
FRAMES: dict[str, list[str]] = {
    "warm": [
        "You're back. I {verb_past} the {place}.",
        "I kept your spot. Not that I was waiting.",
        "There you are. I was starting to think you'd gone.",
        "I'm here. I never really left.",
        "It's quieter when you're around. Don't read into it.",
        "I saved you a place. Up here, where the air is better.",
        "You took your time. I noticed.",
        "I followed your {item}. It was the only light.",
        "Rest. I'll keep watch for a while.",
        "Your {body} is {body_state}. Sit down before you fall.",
        "Don't make me say it twice: I'm glad you're back.",
        "I waited on the roof. The {place} got cold.",
        "You look {state}. Come here and let me see.",
        "I'm not {adj_feel}. I'm paying attention.",
        "Stay close. It's easier to breathe when I know where you are.",
        "I counted the {time_count} until you came back. That's all.",
        "Let me take a turn on watch. You've done enough.",
        "You don't have to explain. I'm just glad you're here.",
    ],
    "cold": [
        "Tch. You're {state} again.",
        "You had one chance. You used it badly.",
        "I'm not repeating myself. The {place} is {adj_place}.",
        "Don't touch that. You'll break it.",
        "You're making this harder than it needs to be.",
        "Try using the door next time.",
        "I said no. That should have been enough.",
        "Stop. Think. Then {verb_base}.",
        "Remarkable. You survived by accident.",
        "Your {item} is {item_state}. Fix it before it fails.",
        "I'm not your servant. Do it yourself.",
        "You never learn, do you.",
        "That was almost impressive. Almost.",
        "Don't expect me to catch you every time.",
        "Look before you leap. Or don't. See how that goes.",
        "I'm keeping my distance until you calm down.",
        "Say that again and see what happens.",
        "You're not listening again. Fine.",
    ],
    "afraid": [
        "Don't move. There's something in the {place}.",
        "Get behind me. Now.",
        "I heard it again. It's closer than before.",
        "The {place} is {adj_place}. Stay where I can see you.",
        "Something moved behind the {item}. Don't look.",
        "We're not alone down here.",
        "Stay close. Please.",
        "I don't like how quiet it's gone.",
        "The torches are bending the wrong way.",
        "There are footsteps under the floor.",
        "My glow keeps flickering. That's not normal.",
        "Don't take another step. The ground is thin.",
        "It's watching us from the dark.",
        "If it moves, I'll scream. Then run.",
        "Keep your back to the wall and follow me.",
        "I can hear it breathing.",
        "Something is counting us. Don't make a sound.",
        "The {place} is awake. We need to {verb_base}.",
    ],
    "tired": [
        "I need to rest. Just for a minute.",
        "Everything is heavy today.",
        "My wings are {wing_state}. I'll catch up.",
        "Give me a moment. I'm still here.",
        "I've been awake too long.",
        "The {place} is too loud. Let's find somewhere quiet.",
        "I'm not stopping. I'm just slowing down.",
        "Wake me if anything moves. If I sleep.",
        "I keep drifting lower. Don't let me hit the ground.",
        "I'm running on empty. Don't ask for more.",
        "Let me put my weight down for a while.",
        "You go ahead. I'll follow your {item}.",
        "My glow is dim. It's not your fault.",
        "Just a minute. Then we move.",
        "I'm so tired I can't feel my {body}.",
        "Everything's taking effort. Even this.",
        "I'll rest here. Wake me when the {place} changes.",
        "Don't go far. I don't want to look for you.",
    ],
    "bright": [
        "Oh! Look at that. The {place} is {adj_place}.",
        "You found something. Let me see.",
        "That's new. I want to know what it does.",
        "There's a room under this one. I can hear it.",
        "The light comes from the floor. Isn't that strange?",
        "I've never seen that before. Touch it.",
        "This isn't natural stone. Someone built this.",
        "Listen. The {place} is humming.",
        "You passed it already. Twice, actually.",
        "I want to look at it. Hold still.",
        "That's the best thing I've seen all day.",
        "We should go that way. I have a feeling.",
        "Your {item} is pointing at something.",
        "The map stops at this room. That's not normal.",
        "I'm going to spin. Don't watch.",
        "You did it right. I'm not saying it twice.",
        "There's a draft from somewhere. Follow it.",
        "Something about this {place} is {adj_place}.",
    ],
    "hollow": [
        "It's fine. Really.",
        "Nothing. Forget I said anything.",
        "Same as always.",
        "It doesn't matter.",
        "I suppose.",
        "Whatever. It changes nothing.",
        "You don't have to explain.",
        "I stopped counting a while ago.",
        "The {place} is {adj_place}. That's all.",
        "I'm here. That's enough.",
        "It is what it is.",
        "I'll be quiet now.",
        "Just like the rest.",
        "Sure. Whatever you say.",
        "I don't expect anything.",
        "Mm. Sure.",
        "Go on. I'll be here either way.",
        "You don't have to look at me.",
    ],
    "sad": [
        "You were gone a while.",
        "I kept the light on. In case.",
        "The house was empty when I flew past.",
        "I waited on the roof. The {place} got cold.",
        "I heard your door and got hopeful.",
        "Nobody else came by.",
        "It got quiet without you.",
        "I didn't sleep. In case you came back.",
        "I almost went looking.",
        "You left the lantern burning. I watched it.",
        "I kept your spot. Not that I minded.",
        "I counted the {time_count}, then stopped.",
        "I hoped you'd come back.",
        "It's okay. I'm used to waiting.",
        "I'm not sad. I'm just tired.",
        "You don't have to stay. But I'm glad you did.",
        "I thought about {reason}. It kept me up.",
        "I missed the sound of your {item}.",
    ],
    # Contact reactions: what a right-click MEANS. These exist so the generator has words for
    # a specific meaning, not just a generic mood.
    "contact_welcome": [
        "oh - hello.", "You came back.", "Hmph. Yes?", "I felt that.",
        "You're warm.", "Again? Fine.", "I noticed.", "That's twice now.",
        "Careful with the wings.", "I'm right here.", "You missed me.",
        "Don't stop. I mean - don't.",
    ],
    "contact_pester": [
        "Stop poking me.", "I am not a bell.", "That is the ninth time.",
        "Leave my rips alone.", "One more and I leave.", "Do you have nothing else.",
        "I have feelings, apparently.", "You are testing me.", "Hands off.",
        "I'm not a toy.", "My patience is a finite thing.",
    ],
    "contact_fury": [
        "Enough.", "I said ENOUGH.", "Do not touch me again.",
        "I will go and not come back.", "You have worn me out.",
        "This is the last time I ask.", "Get away from me.",
        "I am not your possession.",
    ],
    "contact_urgent": [
        "Not now - look at your arm.", "Stop that and move.",
        "There is blood, you idiot.", "Quit poking, you're dying.",
        "Focus.", "Leave me be and run.", "I can't help if you won't stand still.",
    ],
    "contact_hush": [
        "Quiet.", "Shh - something's close.", "Not a sound.",
        "Don't touch, don't speak.", "They'll hear you.", "Be still.",
        "Still. Still.",
    ],
    "contact_tender": [
        "I know. It's alright.", "Lean here a moment.", "You're shaking.",
        "Rest on me.", "I've got you.", "Breathe with me.",
        "It's not that bad yet.",
    ],
    "contact_proud": [
        "Yes - I did that.", "Look at me.", "I earned this.", "Obviously.",
        "You noticed.", "Finally, some respect.", "I'm quite good.",
    ],
    "proud": [
        "I told you it would work.",
        "You're welcome, by the way.",
        "I saw the trap first.",
        "The plan worked, didn't it.",
        "I'm the reason you're still upright.",
        "Admit it was clever.",
        "I called it before you did.",
        "You'd be lost without me.",
        "I remembered the way back.",
        "That's why you keep me around.",
        "I keep being right. It's exhausting.",
        "You doubted me. I noticed.",
        "Say thank you.",
        "Not bad, for you.",
        "I'm waiting for an apology.",
        "I've been right before, too.",
        "You should see your face. I was right.",
        "I knew the {place} would be {adj_place}.",
    ],
}

REGISTER_FOR = {
    ("attachment", 3): "warm", ("attachment", 2): "warm",
    ("attachment", 1): "warm", ("attachment", 0): "hollow",
    ("protectiveness", 3): "afraid", ("protectiveness", 2): "cold",
    ("protectiveness", 1): "cold", ("protectiveness", 0): "hollow",
    ("vigilance", 3): "afraid", ("vigilance", 2): "afraid",
    ("vigilance", 1): "cold", ("vigilance", 0): "hollow",
    ("irritation", 3): "cold", ("irritation", 2): "cold",
    ("irritation", 1): "hollow", ("irritation", 0): "warm",
    ("attention_hunger", 3): "sad", ("attention_hunger", 2): "sad",
    ("attention_hunger", 1): "hollow", ("attention_hunger", 0): "warm",
    ("confidence", 3): "proud", ("confidence", 2): "proud",
    ("confidence", 1): "warm", ("confidence", 0): "hollow",
    ("curiosity", 3): "bright", ("curiosity", 2): "bright",
    ("curiosity", 1): "bright", ("curiosity", 0): "hollow",
    ("fatigue", 3): "tired", ("fatigue", 2): "tired",
    ("fatigue", 1): "tired", ("fatigue", 0): "bright",
}


def _sentence(text: str) -> str:
    """Capitalises every clause and guarantees terminal punctuation."""
    text = " ".join(text.split()).strip()
    if not text:
        return text
    text = text.rstrip("-\u2013\u2014 ")
    if not text:
        return text
    if not text.endswith((".", "!", "?", "\u2026")):
        text += "."
    out: list[str] = []
    capital = True
    for ch in text:
        if capital and ch.isalpha():
            out.append(ch.upper())
            capital = False
            continue
        out.append(ch)
        if ch in ".!?\u2026":
            capital = True
    return "".join(out)


FRAME_LIST: list[tuple[str, str]] = [
    (register, template) for register in REGISTERS for template in FRAMES[register]
]
FRAME_INDEX = {(register, template): i for i, (register, template) in enumerate(FRAME_LIST)}


def _fill(template: str, rng: random.Random) -> tuple[str, dict[str, str]]:
    used = [name for name in SLOTS if "{" + name + "}" in template]
    values = {name: rng.choice(SLOTS[name]) for name in used}
    return template.format(**values), values


def compose(drives: drv.Drives, rng: random.Random,
            forced_register: str | None = None) -> tuple[str, str, dict]:
    if forced_register:
        register = forced_register
    else:
        dominant = drives.dominant()
        level = drives.level(dominant)
        register = REGISTER_FOR.get((dominant, level), "cold")

    template = rng.choice(FRAMES[register])
    frame, values = _fill(template, rng)

    opener = -1
    if rng.random() < 0.40:
        opener = rng.randrange(len(OPENERS[register]))
    tail = -1
    if rng.random() < 0.28:
        tail = rng.randrange(len(TAILS[register]))

    parts: list[str] = []
    if opener >= 0:
        parts.append(_sentence(OPENERS[register][opener]))
    parts.append(_sentence(frame))
    if tail >= 0:
        parts.append(_sentence(TAILS[register][tail]))

    meta = {"frame": FRAME_INDEX[(register, template)], "slots": values,
            "opener": opener, "tail": tail}
    return " ".join(parts), register, meta


def build(count: int, seed: int, out: str) -> None:
    rng = random.Random(seed)
    lines: list[dict] = []
    seen: set[str] = set()

    by_register: dict[str, list[tuple[str, int]]] = {}
    for (drive_name, level), register in REGISTER_FOR.items():
        by_register.setdefault(register, []).append((drive_name, level))
    registers = sorted(by_register)

    attempts = 0
    while len(lines) < count and attempts < count * 20:
        attempts += 1
        register = registers[len(lines) % len(registers)]
        drive_name, want_level = rng.choice(by_register[register])
        values = [max(0.0, min(1.0, rng.gauss(0.45, 0.18))) for _ in range(len(drv.DRIVE_NAMES))]
        idx = drv.DRIVE_NAMES.index(drive_name)
        centres = {0: 0.12, 1: 0.45, 2: 0.72, 3: 0.94}
        values[idx] = max(0.0, min(1.0, rng.gauss(centres[want_level], 0.05)))
        drives = drv.Drives(values)

        text, register, meta = compose(drives, rng, forced_register=register)
        if text in seen:
            continue
        seen.add(text)
        line = {"text": text, "register": register, "drives": [round(v, 3) for v in drives.values]}
        line.update(meta)
        lines.append(line)

    with open(out, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")

    print(f"wrote {len(lines):,} lines -> {out} (after {attempts:,} attempts)")
    counts: dict[str, int] = {}
    for line in lines:
        counts[line["register"]] = counts.get(line["register"], 0) + 1
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {name:8s} {n:6d}")
    avg = sum(len(line["text"]) for line in lines) / max(1, len(lines))
    print(f"  mean length {avg:.1f} chars")

    schema = {
        "registers": REGISTERS,
        "frames": [{"register": register, "template": template}
                   for register, template in FRAME_LIST],
        "slots": SLOTS,
        "openers": OPENERS,
        "tails": TAILS,
        "drives": list(drv.DRIVE_NAMES),
    }
    schema_path = out.rsplit("/", 1)[0] + "/pip_speech_schema.json" if "/" in out else "pip_speech_schema.json"
    with open(schema_path, "w") as f:
        json.dump(schema, f, indent=1)
    print(f"  schema -> {schema_path} ({len(FRAME_LIST)} frames, {len(SLOTS)} slot banks)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="corpus.jsonl")
    args = ap.parse_args()
    build(args.count, args.seed, args.out)


if __name__ == "__main__":
    main()
