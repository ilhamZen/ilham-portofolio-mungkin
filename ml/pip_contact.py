#!/usr/bin/env python3
"""Pip's contact memory: every right-click counts, and each one means something.

A player can right-click her endlessly. Treating each click as an isolated event gives you the
same line forever; instead every click accumulates into a **contact record**, and her reaction is
read from that record *plus* her drives *plus* the world condition at the moment of the click.

The same click therefore means completely different things:

    click #1 while calm and trusted      -> pleased, leans in
    click #30 in one minute              -> pestered, then genuinely angry
    click while the owner is bleeding    -> urgent; she pushes them toward the wound
    click in a cave at night             -> she hushes them
    click just after a level-up          -> proud, shows off
    click right after being ignored      -> startled, then quietly glad
    click while she is exhausted         -> flinches

Nothing here is random. The reaction is a lookup over a condition matrix, then expressed through
her drives so the words she generates match the moment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pip_drives as drv

# --------------------------------------------------------------------------------------
# Contact record
# --------------------------------------------------------------------------------------
@dataclass
class ContactRecord:
    """Everything Pip remembers about being touched."""

    total: int = 0
    # timestamps (seconds, monotonic-ish) of recent clicks, newest last
    recent: list[float] = field(default_factory=list)
    last_click_at: float = -999.0
    last_reaction: str = ""
    # Clicks that arrived while she was doing something important
    interrupted_care: int = 0
    interrupted_cave: int = 0
    # Clicks that arrived when she was already fed up
    during_annoyance: int = 0

    # ---- derived measures -------------------------------------------------------------
    def clicks_in(self, window: float, now: float) -> int:
        self.recent = [t for t in self.recent if now - t <= window]
        return len(self.recent)

    def spam_rate(self, now: float) -> float:
        """Clicks per second over the last 8 seconds."""
        return self.clicks_in(8.0, now) / 8.0

    def seconds_since(self, now: float) -> float:
        return now - self.last_click_at if self.last_click_at > 0 else 999.0

    # ---- recording --------------------------------------------------------------------
    def record(self, now: float) -> int:
        self.total += 1
        self.recent.append(now)
        if len(self.recent) > 400:
            del self.recent[:200]
        self.last_click_at = now
        return self.total


# --------------------------------------------------------------------------------------
# Conditions at the moment of contact
# --------------------------------------------------------------------------------------
@dataclass
class ClickContext:
    """The world as it was when the hand landed."""

    owner_health: float = 1.0
    owner_under_attack: bool = False
    owner_bleeding: bool = False
    owner_plagued: bool = False
    owner_drowning: bool = False
    underground: bool = False
    dark: bool = False
    night: bool = False
    mobs_nearby: int = 0
    just_leveled_up: bool = False
    just_received_gift: bool = False
    owner_afk: bool = False
    owner_sleeping: bool = False
    holding_food: bool = False
    sneaking: bool = False
    in_combat: bool = False
    nearby_other_players: int = 0


# --------------------------------------------------------------------------------------
# Reactions
# --------------------------------------------------------------------------------------
# A reaction is a named outcome: it says what the click *meant*, which drives it moves, and
# which emotional register her generated line should take.
@dataclass(frozen=True)
class Reaction:
    key: str
    meaning: str            # what the click meant to her
    register: str           # the emotional colour of her reply
    attitude: str           # the emotional colour of her voice
    drive_shift: dict[str, float]
    cooldown: float = 0.0   # seconds before the same reaction can repeat

    def apply(self, drives: drv.Drives) -> None:
        for name, delta in self.drive_shift.items():
            if name in drv.DRIVE_NAMES:
                drives.nudge(name, delta)


REACTIONS: dict[str, Reaction] = {}


def _r(key, meaning, register, attitude, shift, cooldown=0.0):
    REACTIONS[key] = Reaction(key, meaning, register, attitude, shift, cooldown)


# --- ordinary, welcome contact -------------------------------------------------------
_r("pleased", "happy to be noticed", "warm", "HAPPY",
   {"attachment": +0.06, "attention_hunger": -0.12, "irritation": -0.02})
_r("startled", "not expecting it", "warm", "THINK",
   {"attachment": +0.04, "vigilance": +0.06, "attention_hunger": -0.08})
_r("shy", "embarrassed by the attention", "warm", "THINK",
   {"attachment": +0.05, "confidence": -0.03, "attention_hunger": -0.10})

# --- the click has a purpose --------------------------------------------------------
_r("urgent", "there is no time for this", "cold", "ANGRY",
   {"irritation": +0.04, "protectiveness": +0.05})
_r("hush", "keep quiet, something is listening", "hollow", "ANGRY",
   {"vigilance": +0.05, "irritation": +0.05})
_r("tender", "she takes the touch as comfort for the owner", "warm", "HAPPY",
   {"attachment": +0.08, "protectiveness": +0.06})
_r("proud", "she thinks she is being congratulated", "proud", "PROUD",
   {"confidence": +0.10, "attachment": +0.05})

# --- the click is unwelcome ---------------------------------------------------------
_r("pestered", "being poked too often", "cold", "ANNOYED",
   {"irritation": +0.10, "patience": -0.12, "attention_hunger": +0.02}, cooldown=1.5)
_r("pushed", "this has gone past teasing", "cold", "ANGRY",
   {"irritation": +0.18, "patience": -0.20, "attachment": -0.04}, cooldown=3.0)
_r("snapped", "she has had enough", "cold", "INSULT",
   {"irritation": +0.30, "confidence": +0.05, "attachment": -0.10, "patience": -0.30},
   cooldown=8.0)
_r("recoil", "she wants distance now", "cold", "INSULT",
   {"irritation": +0.14, "attachment": -0.06}, cooldown=2.0)

# --- she is not in a state to be touched -------------------------------------------
_r("exhausted_flinch", "she has nothing left", "tired", "EXHAUSTED",
   {"irritation": +0.06, "fatigue": +0.03})
_r("asleep_hush", "the owner is asleep", "hollow", "TALK",
   {"irritation": +0.02, "attention_hunger": +0.04})
_r("afk_sigh", "talking to someone who is not there", "hollow", "TALK",
   {"attention_hunger": +0.06, "patience": +0.02})

# --- rare, earned moments -----------------------------------------------------------
_r("soulbond", "the touch means something more", "warm", "SOULBOND",
   {"attachment": +0.16, "confidence": +0.06}, cooldown=120.0)
_r("gift_glad", "she thinks the click is a thank-you", "warm", "HAPPY",
   {"attachment": +0.10, "confidence": +0.04})


def choose_reaction(drives: drv.Drives, contact: ContactRecord, ctx: ClickContext,
                    now: float, last_fired: dict[str, float]) -> Reaction:
    """Decides what this click means.

    Priority is deliberate: a click that arrives during a life-threatening moment is *never*
    read as affection, however many clicks came before it. Only if nothing in the world demands
    attention does the accumulated spam history decide the response.
    """
    def available(key: str) -> bool:
        cooldown = REACTIONS[key].cooldown
        return now - last_fired.get(key, -999.0) >= cooldown

    rate = contact.spam_rate(now)
    since = contact.seconds_since(now)

    # 1. survival beats affection.
    if ctx.owner_drowning or ctx.owner_under_attack:
        return REACTIONS["urgent"]
    if ctx.owner_bleeding and available("urgent"):
        return REACTIONS["urgent"]
    if ctx.owner_plagued and available("tender"):
        return REACTIONS["tender"]

    # 2. danger in the dark: she needs quiet.
    if (ctx.underground or ctx.dark or ctx.night) and ctx.mobs_nearby > 0 and available("hush"):
        return REACTIONS["hush"]

    # 3. she is too tired to play.
    if drives.get("fatigue") >= 0.85:
        return REACTIONS["exhausted_flinch"]
    if ctx.owner_sleeping:
        return REACTIONS["asleep_hush"]
    if ctx.owner_afk and available("afk_sigh"):
        return REACTIONS["afk_sigh"]

    # 4. earned moments, which only exist if the relationship is deep.
    if (drives.get("attachment") >= 0.85 and drives.get("patience") >= 0.5
            and contact.total >= 40 and available("soulbond")):
        return REACTIONS["soulbond"]
    if ctx.just_leveled_up and available("proud"):
        return REACTIONS["proud"]
    if ctx.just_received_gift and available("gift_glad"):
        return REACTIONS["gift_glad"]

    # 5. accumulated pestering - the spam scale.
    #
    # Cooldowns must fall back to a *weaker annoyance*, never to a warmer reaction. The first
    # version let a cooldown skip `snapped` and then match `shy`, so a Pip being clicked 2.5
    # times a second politely blushed. Once the rate is high, every branch below stays annoyed.
    if rate >= 1.2:
        contact.during_annoyance += 1
        if available("snapped"):
            return REACTIONS["snapped"]
        # While `snapped` cools down she keeps pushing back, she does not soften. Sustained
        # spamming therefore reads as a continuous angry state rather than a flicker between
        # rage and shyness.
        return REACTIONS["pushed"]
    if rate >= 0.6:
        if available("pushed"):
            return REACTIONS["pushed"]
        return REACTIONS["pestered"]
    if rate >= 0.25:
        if available("pestered"):
            return REACTIONS["pestered"]
        return REACTIONS["recoil"]
    if contact.total > 8 and since < 1.0:
        return REACTIONS["recoil"] if available("recoil") else REACTIONS["pestered"]

    # 6. exhaustion of patience from cumulative poking, even at a slow rate.
    if contact.during_annoyance >= 3 and available("recoil"):
        return REACTIONS["recoil"]

    # 7. ordinary welcome contact.
    if since < 2.0 and available("shy"):
        return REACTIONS["shy"]
    if drives.get("attention_hunger") >= 0.7:
        return REACTIONS["pleased"]
    return REACTIONS["startled"]


# --------------------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------------------
def _demo() -> None:
    drives = drv.Drives()
    contact = ContactRecord()
    fired: dict[str, float] = {}
    now = 0.0

    scenarios = [
        ("calm, first ever click", ClickContext(), 0.4),
        ("clicked again quickly", ClickContext(), 0.6),
        ("clicked 12 times in 8s", ClickContext(), 0.6),
        ("still spamming", ClickContext(), 0.5),
        ("click while owner bleeding", ClickContext(owner_health=0.2, owner_bleeding=True), 0.8),
        ("click in a dark cave, mobs about", ClickContext(underground=True, dark=True,
                                                          mobs_nearby=3), 0.8),
        ("click after a level up", ClickContext(just_leveled_up=True), 1.5),
        ("click while owner is asleep", ClickContext(owner_sleeping=True), 2.0),
    ]

    print(f"{'situation':34s} {'meaning':34s} {'register':9s} {'line'}")
    print("-" * 110)
    for label, ctx, gap in scenarios:
        now += gap
        contact.record(now)
        reaction = choose_reaction(drives, contact, ctx, now, fired)
        fired[reaction.key] = now
        reaction.apply(drives)
        print(f"{label:34s} {reaction.meaning:34s} {reaction.register:9s} "
              f"irritation={drives.get('irritation'):.2f} patience={drives.get('patience'):.2f}")


if __name__ == "__main__":
    _demo()
