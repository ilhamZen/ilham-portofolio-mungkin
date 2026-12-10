#!/usr/bin/env python3
"""Pip's voice: text chosen from desire, not from a lookup table.

The old system mapped situation -> fixed lines. That reads as a puppet: the same "you are
bleeding" line whether Pip adores you or resents you.

Here the sentence is composed from three parts, all driven by the drive state:

    REGISTER  <- dominant drive + its level   (HOW Pip feels)
    TOPIC     <- the event or urge            (WHAT Pip is talking about)
    TEMPER    <- secondary drives             (flavours: fatigue, confidence, irritation)

Pip therefore picks what to say. An EXTREME irritation produces a different sentence about
the same wound than a HIGH protectiveness does.
"""

from __future__ import annotations

import random

import pip_drives as drv

# --------------------------------------------------------------------------------------
# Register: the emotional voice, selected by the dominant drive and its level
# --------------------------------------------------------------------------------------
# Each register is a set of sentence frames. {player} is the owner's name, {topic} is filled
# by the topic phrase. Frames avoid hard-coding the situation so they can carry any subject.


REGISTERS: dict[tuple[str, int], dict] = {}


def _reg(drive: str, level: int, openers: list[str], closers: list[str],
         topic_templates: list[str]) -> None:
    REGISTERS[(drive, level)] = {
        "openers": openers,
        "closers": closers,
        "topics": topic_templates,
    }


# ---- protectiveness ------------------------------------------------------------------
_reg("protectiveness", drv.LEVEL_MEDIUM,
     ["", "", "Hmph."],
     ["Try not to make it worse.", "I'm watching, that's all."],
     ["{topic}"])
_reg("protectiveness", drv.LEVEL_HIGH,
     ["", "Hey -", "Hold on."],
     ["Don't argue, just move.", "I'm not doing this twice.", "Stay behind me."],
     ["{topic}"])
_reg("protectiveness", drv.LEVEL_EXTREME,
     ["No. No, no, no.", "Not this time.", "Get DOWN."],
     ["I said MOVE.", "You are not dying here. Not today.",
      "Whatever this is, it goes through me first."],
     ["{topic}"])

# ---- vigilance -----------------------------------------------------------------------
_reg("vigilance", drv.LEVEL_MEDIUM,
     ["", "Careful."],
     ["I'm keeping an eye on it.", "It's probably nothing."],
     ["{topic}"])
_reg("vigilance", drv.LEVEL_HIGH,
     ["", "Wait.", "Behind you."],
     ["Watch it.", "I don't like this."],
     ["{topic}"])
_reg("vigilance", drv.LEVEL_EXTREME,
     ["STOP.", "Don't move.", "Quiet -"],
     ["Something's wrong. Stay close.", "I can feel it watching us."],
     ["{topic}"])

# ---- attachment ----------------------------------------------------------------------
_reg("attachment", drv.LEVEL_MEDIUM,
     ["", "Oh."],
     ["...It's fine.", "Don't read into it."],
     ["{topic}"])
_reg("attachment", drv.LEVEL_HIGH,
     ["", "Hello, you.", "There you are."],
     ["I noticed. That's all.", "...I'm glad you're here."],
     ["{topic}"])
_reg("attachment", drv.LEVEL_EXTREME,
     ["You're back.", "Oh -", "Don't go away again."],
     ["Don't tell anyone I said that.", "I missed this. Don't make it weird."],
     ["{topic}"])

# ---- irritation ----------------------------------------------------------------------
_reg("irritation", drv.LEVEL_MEDIUM,
     ["", "Really?"],
     ["Try thinking first.", "Honestly."],
     ["{topic}"])
_reg("irritation", drv.LEVEL_HIGH,
     ["Seriously?", "Again?", "Unbelievable."],
     ["I'm not cleaning this up for you.", "Do you ever listen?"],
     ["{topic}"])
_reg("irritation", drv.LEVEL_EXTREME,
     ["Enough.", "I'm done.", "Why do I bother?"],
     ["You had every warning. Every single one.",
      "Do it yourself. I'm not moving a wing."],
     ["{topic}"])

# ---- attention_hunger ----------------------------------------------------------------
_reg("attention_hunger", drv.LEVEL_MEDIUM,
     ["", "Hm?"],
     ["I'm still here, by the way.", "Not that you'd noticed."],
     ["{topic}"])
_reg("attention_hunger", drv.LEVEL_HIGH,
     ["...hello?", "You know I exist, right?", "Hey."],
     ["I've been waiting.", "Say something. Anything."],
     ["{topic}"])
_reg("attention_hunger", drv.LEVEL_EXTREME,
     ["Look at me.", "You forgot I was here.", "...please."],
     ["Not that I need it. I don't.", "I'm right HERE."],
     ["{topic}"])

# ---- fatigue -------------------------------------------------------------------------
_reg("fatigue", drv.LEVEL_MEDIUM,
     ["", "*sigh*"],
     ["Fine. I'll manage.", "...okay."],
     ["{topic}"])
_reg("fatigue", drv.LEVEL_HIGH,
     ["Not now...", "*slow wheeze*", "...mm."],
     ["I'm tired. That's all.", "Just... give me a minute."],
     ["{topic}"])
_reg("fatigue", drv.LEVEL_EXTREME,
     ["...", "Can't...", "*hollow sound*"],
     ["I don't have anything left for this.", "Everything hurts."],
     ["{topic}"])

# ---- confidence ----------------------------------------------------------------------
_reg("confidence", drv.LEVEL_MEDIUM,
     ["", "I think -"],
     ["Probably. Maybe.", "...I'd guess."],
     ["{topic}"])
_reg("confidence", drv.LEVEL_HIGH,
     ["", "Listen to me.", "I know what I'm doing."],
     ["Trust me on this one.", "I've seen this before."],
     ["{topic}"])
_reg("confidence", drv.LEVEL_EXTREME,
     ["I'm certain.", "I've earned this.", "You'll want to hear this."],
     ["I'm rarely wrong. Remember that.", "Do what I say and it works."],
     ["{topic}"])

# ---- curiosity -----------------------------------------------------------------------
_reg("curiosity", drv.LEVEL_MEDIUM,
     ["", "Hm.", "Interesting."],
     ["...S'pose that's a thing.", "Never mind."],
     ["{topic}"])
_reg("curiosity", drv.LEVEL_HIGH,
     ["Oh -", "Look at that.", "Hello, what's this?"],
     ["I want to know what it does.", "Don't touch it. Actually - touch it."],
     ["{topic}"])
_reg("curiosity", drv.LEVEL_EXTREME,
     ["Oh, that's *good*.", "What IS that?", "Wait - wait -"],
     ["I need to see what happens.", "This is the most interesting thing today."],
     ["{topic}"])


# --------------------------------------------------------------------------------------
# Topics: WHAT Pip is talking about. Filled from the urge/event.
# --------------------------------------------------------------------------------------
TOPICS: dict[str, list[str]] = {
    "HEAL_URGENT": ["Your blood's on the floor.", "That health bar is a tragedy.",
                    "You're down to nothing."],
    "INTERVENE": ["they hit you first.", "this one's mine.", "hands off them."],
    "COMBAT_SUPPORT": ["that's a lot of teeth.", "they're circling you.",
                       "there are too many of them."],
    "WARN_DANGER": ["something's waiting for you.", "that's not safe.",
                    "you're walking into it."],
    "TACTICAL_RETREAT": ["you can't win this one.", "not this fight.",
                         "run. I mean it."],
    "CURE_PLAGUE": ["you're turning grey at the edges.", "that plague is eating you.",
                    "you smell like a grave."],
    "LIGHT_UP": ["it's pitch dark in here.", "you can't see a thing.",
                 "hold still - light."],
    "REFUSE_HEAL": ["you burned that bridge.", "not from me. Not today.",
                    "you don't get my help."],
    "SOCIAL_GREET": ["you've got company.", "someone's here.",
                     "your friend turned up."],
    "SOULBOND_ACKNOWLEDGE": ["we've been through too much.", "you're not just an owner.",
                             "I'd know your footsteps anywhere."],
    "COMMENT_MISSING_FRIEND": ["it's been quiet without them.",
                               "where'd your friend go?", "you've been alone a while."],
    "SCOLD": ["you did that again.", "you had warnings.", "this is on you."],
    "STEAL_COIN_TAX": ["consider it a tax.", "you won't miss it.",
                       "that's for my patience."],
    "DEMAND_ATTENTION": ["I'm still here.", "say something.", "look at me."],
    "COMMENT_GENERIC": ["that's a strange place.", "I've never seen that before.",
                        "interesting choice."],
    "COMPLAIN": ["everything aches.", "I need a rest.", "you've been at this for hours."],
    "FETCH_ITEM": ["you dropped that.", "that's mine now.", "picking that up for you."],
    "IDLE": ["it's quiet.", "hm.", "nothing's happening."],
}


# --------------------------------------------------------------------------------------
# Composition
# --------------------------------------------------------------------------------------
def _temper(drives: drv.Drives) -> str:
    """A small emotional aside, chosen by whichever secondary drive is loudest."""
    if drives.get("fatigue") >= 0.75:
        return random.choice(["...*breathing heavily*", "...", "*dips lower in the air*"])
    if drives.get("confidence") <= 0.25:
        return random.choice(["...I think.", "...maybe not.", "*uncertain hum*"])
    if drives.get("irritation") >= 0.7:
        return random.choice(["Don't test me.", "I'm being patient.", "Barely."])
    if drives.get("attention_hunger") >= 0.7:
        return random.choice(["...still here.", "Not that you asked."])
    return ""


# Some urges are about *what is happening to the owner*; a register that contradicts them
# (panicking while telling someone off) breaks the illusion. When an action is social or
# reflective, the protective/fearful registers are replaced by their closest social one.
SOCIAL_ACTIONS = {"SCOLD", "SOCIAL_GREET", "DEMAND_ATTENTION", "SOULBOND_ACKNOWLEDGE",
                  "COMMENT_MISSING_FRIEND", "COMMENT_GENERIC", "IDLE", "COMPLAIN"}
REGISTER_SUBSTITUTE = {
    "protectiveness": "attachment",
    "vigilance": "curiosity",
}


def speak(drives: drv.Drives, action: str, player: str = "you", rng: random.Random | None = None) -> str:
    """Compose one line from Pip's current desires.

    The dominant drive decides the register, so the *same* event produces tenderness,
    contempt, panic or exhaustion depending on how Pip feels.
    """
    rng = rng or random.Random()
    dominant = drives.dominant()
    if action in SOCIAL_ACTIONS and dominant in REGISTER_SUBSTITUTE:
        dominant = REGISTER_SUBSTITUTE[dominant]
    level = drives.level(dominant)
    # Only medium and above speak in a register; a "low" dominant drive is a whisper.
    bucket = max(drv.LEVEL_MEDIUM, level)
    while (dominant, bucket) not in REGISTERS and bucket > drv.LEVEL_MEDIUM:
        bucket -= 1
    register = REGISTERS.get((dominant, bucket))

    topics = TOPICS.get(action) or TOPICS["IDLE"]
    topic = rng.choice(topics)
    if register is None:
        return _clean(topic)

    opener = rng.choice(register["openers"])
    closer = rng.choice(register["closers"])
    body = rng.choice(register["topics"]).format(topic=topic, player=player)
    temper = _temper(drives) if rng.random() < 0.35 else ""

    # Topics are written as fragments because they must survive being spliced after ANY
    # opener. Once joined, capitalise the start of every sentence so "...back. they hit you"
    # never ships.
    parts = [p for p in (opener, body, closer, temper) if p]
    return _fix_sentence_case(_clean(" ".join(parts)).replace("{player}", player))


def _fix_sentence_case(text: str) -> str:
    """Capitalises the first letter of the line and of every real sentence within it.

    A leading ellipsis is a hesitation, not a sentence end, so "...back" stays lowercase
    while "Back. They hit you" capitalises after the period.
    """
    # A line that opens with an ellipsis is a hesitation: the first word stays lowercase.
    leading_fragment = text.lstrip().startswith("...")
    out = []
    capitalise_next = True
    first_word = True
    for ch in text:
        if capitalise_next and ch.isalpha():
            out.append(ch if (first_word and leading_fragment) else ch.upper())
            capitalise_next = False
            first_word = False
            continue
        if ch.isalpha():
            first_word = False
        out.append(ch)
        if ch in ".!?":
            capitalise_next = True
    return "".join(out)


def _clean(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------------------
def _demo() -> None:
    rng = random.Random(11)
    print("=== the same events, different souls ===\n")

    souls = {
        "devoted Pip": drv.Drives([0.95, 0.90, 0.45, 0.10, 0.30, 0.70, 0.50, 0.20]),
        "resentful Pip": drv.Drives([0.15, 0.40, 0.45, 0.95, 0.60, 0.35, 0.30, 0.55]),
        "terrified Pip": drv.Drives([0.50, 0.99, 0.99, 0.40, 0.10, 0.20, 0.70, 0.60]),
        "lonely Pip": drv.Drives([0.85, 0.50, 0.30, 0.20, 0.95, 0.45, 0.40, 0.30]),
        "exhausted Pip": drv.Drives([0.40, 0.55, 0.35, 0.45, 0.40, 0.30, 0.25, 0.95]),
    }

    for action in ("HEAL_URGENT", "INTERVENE", "SOCIAL_GREET", "SCOLD"):
        print(f"--- event: {action}")
        for name, d in souls.items():
            line = speak(d, action, "Nyx", rng)
            print(f"  {name:14s} [{d.dominant():16s} {d.level_name(d.dominant()):7s}] {line}")
        print()


if __name__ == "__main__":
    _demo()
