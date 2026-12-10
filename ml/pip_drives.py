#!/usr/bin/env python3
"""Pip's drives: biological parameters that make the companion feel alive.

Every drive is a continuous value in [0, 1], but what matters to behaviour is its *level*:

    LOW (0.00-0.30)      the drive is quiet, it barely colours anything
    MEDIUM (0.30-0.60)   present, shapes tone
    HIGH (0.60-0.85)     dominant, drives decisions and dialogue
    EXTREME (0.85-1.00)  overrides everything, Pip acts even when it should not

Drives are not inputs for a classifier to memorise. They:

  * drift every tick (decay toward a baseline, or grow with exposure)
  * respond to events with different weightings per drive
  * compete for control: the strongest drive picks the *urge*, the urge must clear a
    threshold before Pip acts at all
  * colour speech: the dominant drive selects the emotional register, the event picks the
    subject

That separation is the point. Pip can *know* the player was hit and still decide not to
react, because the urge it produces did not beat the threshold set by its other drives.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------
# Levels
# --------------------------------------------------------------------------------------
LEVEL_LOW = 0
LEVEL_MEDIUM = 1
LEVEL_HIGH = 2
LEVEL_EXTREME = 3

LEVEL_NAMES = ["low", "medium", "high", "extreme"]

# Boundaries between levels. A drive sitting exactly on a boundary is reported as the higher
# level, so crossing it is felt as a change rather than silently rounding away.
LEVEL_THRESHOLDS = (0.30, 0.60, 0.85)


def level_of(value: float) -> int:
    if value >= LEVEL_THRESHOLDS[2]:
        return LEVEL_EXTREME
    if value >= LEVEL_THRESHOLDS[1]:
        return LEVEL_HIGH
    if value >= LEVEL_THRESHOLDS[0]:
        return LEVEL_MEDIUM
    return LEVEL_LOW


def level_name(value: float) -> str:
    return LEVEL_NAMES[level_of(value)]


# --------------------------------------------------------------------------------------
# The drives
# --------------------------------------------------------------------------------------
DRIVE_NAMES = [
    "attachment",       # how bonded Pip feels to this player
    "protectiveness",   # how strongly Pip wants this player to survive
    "vigilance",        # how alert Pip is to danger
    "irritation",       # how much the player's behaviour grates
    "attention_hunger", # how much Pip wants to be noticed
    "confidence",       # how sure Pip is of its own judgement
    "curiosity",        # how much Pip wants to explore and comment
    "fatigue",          # how worn down she is
    "patience",         # her capacity to wait without acting
    "sanity",           # how well her mind is holding together
]
NUM_DRIVES = len(DRIVE_NAMES)
D = {name: i for i, name in enumerate(DRIVE_NAMES)}

# Baseline each drive relaxes toward when nothing is happening. These are not arbitrary:
# a fresh companion starts slightly curious and slightly protective, with little irritation.
BASELINE = {
    "attachment": 0.40,
    "protectiveness": 0.50,
    "vigilance": 0.25,
    "irritation": 0.10,
    "attention_hunger": 0.35,
    "confidence": 0.45,
    "curiosity": 0.55,
    "fatigue": 0.15,
    # Patience *rises* while waiting and is spent the instant she acts, so a long silence ends in
    # either calm or a snap. It rests high: a companion is patient by nature.
    "patience": 0.60,
    # Sanity rests high and recovers slowly. It is the slowest drive in the system, so a
    # breakdown feels earned rather than random.
    "sanity": 0.80,
}

# How fast each drive returns to baseline per minute of quiet. Small numbers = slow moods,
# which is what makes a companion feel like it has a temperament instead of a state machine.
RECOVERY_PER_MINUTE = {
    "attachment": 0.02,
    "protectiveness": 0.05,
    "vigilance": 0.12,
    "irritation": 0.10,
    "attention_hunger": 0.03,
    "confidence": 0.04,
    "curiosity": 0.06,
    "fatigue": 0.08,
    "patience": 0.04,     # slow to change: moods of patience linger
    "sanity": 0.015,      # the slowest recovery; damage to composure stays
}


# --------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------
# Every event Pip can perceive. `perceive()` applies a per-drive delta, so an event is not a
# switch that triggers a response - it is something that changes how Pip feels.
EVENTS = [
    "owner_joined", "owner_left", "owner_bed_entered",
    "owner_damaged", "owner_damaged_by_player", "owner_damaged_by_mob",
    "owner_healed", "owner_died", "owner_respawned",
    "owner_health_low", "owner_health_critical",
    "owner_stamina_empty", "owner_sprinting_hard",
    "owner_ate", "owner_used_item", "owner_interacted_with_pip",
    "owner_crafted", "owner_mined", "owner_enchanting",
    "friend_logged_in", "friend_nearby", "friend_left",
    "mob_spawned_near", "mob_targeting_owner", "mob_killed",
    "owner_killed_mob", "owner_fled_combat",
    "plague_onset", "plague_worsened", "plague_cured",
    "day_began", "night_fell", "weather_storm", "weather_clear",
    "entered_cave", "reached_deep", "returned_surface",
    "inventory_full", "money_spent", "money_earned", "trade_completed",
    "job_changed", "job_level_up",
    "owner_afk_start", "owner_afk_end",
    "milestone_reached", "sleep_obtained",
]
E = {name: i for i, name in enumerate(EVENTS)}


@dataclass(frozen=True)
class EventImpact:
    """How one event moves each drive. Values are deltas per occurrence."""

    deltas: dict[str, float]


# The weights encode a creature's appraisal. Being hit by a *player* hurts more than a
# random zombie - it feels personal. Being healed by the owner builds attachment more than
# healing in general.
EVENT_IMPACTS: dict[str, EventImpact] = {
    "owner_joined": EventImpact({"attachment": +0.10, "attention_hunger": -0.15}),
    "owner_left": EventImpact({"attachment": -0.05, "attention_hunger": +0.12}),
    "owner_bed_entered": EventImpact({"fatigue": +0.02, "vigilance": -0.20}),

    "owner_damaged": EventImpact({"vigilance": +0.22, "protectiveness": +0.12}),
    "owner_damaged_by_player": EventImpact({"vigilance": +0.30, "protectiveness": +0.22,
                                            "irritation": +0.06}),
    "owner_damaged_by_mob": EventImpact({"vigilance": +0.20, "protectiveness": +0.14}),
    "owner_healed": EventImpact({"attachment": +0.06, "confidence": +0.04}),
    "owner_died": EventImpact({"attachment": -0.04, "confidence": -0.18,
                               "irritation": +0.12, "protectiveness": +0.10}),
    "owner_respawned": EventImpact({"attachment": +0.05, "vigilance": +0.05}),

    "owner_health_low": EventImpact({"vigilance": +0.18, "protectiveness": +0.16}),
    "owner_health_critical": EventImpact({"vigilance": +0.32, "protectiveness": +0.30}),
    "owner_stamina_empty": EventImpact({"vigilance": +0.06, "irritation": +0.04}),
    "owner_sprinting_hard": EventImpact({"irritation": +0.03}),

    "owner_ate": EventImpact({"attention_hunger": -0.04}),
    "owner_used_item": EventImpact({"curiosity": +0.03}),
    "owner_interacted_with_pip": EventImpact({"attachment": +0.14, "attention_hunger": -0.22,
                                              "irritation": -0.02}),
    "owner_crafted": EventImpact({"curiosity": +0.05, "confidence": +0.02}),
    "owner_mined": EventImpact({"curiosity": +0.02, "fatigue": +0.01}),
    "owner_enchanting": EventImpact({"curiosity": +0.06}),

    "friend_logged_in": EventImpact({"attention_hunger": -0.06, "attachment": +0.02}),
    "friend_nearby": EventImpact({"attention_hunger": -0.10}),
    "friend_left": EventImpact({"attention_hunger": +0.08}),

    "mob_spawned_near": EventImpact({"vigilance": +0.10}),
    "mob_targeting_owner": EventImpact({"vigilance": +0.24, "protectiveness": +0.18}),
    "mob_killed": EventImpact({"vigilance": -0.10, "confidence": +0.02}),
    "owner_killed_mob": EventImpact({"confidence": +0.08, "protectiveness": -0.02}),
    "owner_fled_combat": EventImpact({"confidence": -0.06, "irritation": +0.05}),

    # NobleVitality describes the OWNER, not Pip. These events therefore move the drives Pip
    # feels *about her owner* - worry and the urge to help - and never Pip's own body.
    # An earlier version raised her `fatigue` when the owner was infected, which implied the
    # player's plague was somehow draining a ghast. It is not: she is healthy, and she is
    # worried about someone else.
    "plague_onset": EventImpact({"vigilance": +0.18, "protectiveness": +0.14,
                                 "attachment": +0.04, "irritation": +0.03}),
    "plague_worsened": EventImpact({"vigilance": +0.16, "protectiveness": +0.18,
                                    "irritation": +0.04}),
    "plague_cured": EventImpact({"vigilance": -0.14, "protectiveness": -0.10,
                                 "confidence": +0.06, "attachment": +0.03}),

    "day_began": EventImpact({"vigilance": -0.10, "fatigue": -0.04}),
    "night_fell": EventImpact({"vigilance": +0.14}),
    "weather_storm": EventImpact({"vigilance": +0.06, "fatigue": +0.03}),
    "weather_clear": EventImpact({"vigilance": -0.04}),

    "entered_cave": EventImpact({"vigilance": +0.10, "curiosity": +0.08}),
    "reached_deep": EventImpact({"vigilance": +0.14, "curiosity": +0.10}),
    "returned_surface": EventImpact({"vigilance": -0.12, "fatigue": -0.03}),

    "inventory_full": EventImpact({"irritation": +0.10}),
    "money_spent": EventImpact({"irritation": +0.05}),
    "money_earned": EventImpact({"confidence": +0.04, "curiosity": +0.02}),
    "trade_completed": EventImpact({"attention_hunger": -0.03}),

    "job_changed": EventImpact({"curiosity": +0.06, "confidence": +0.03}),
    "job_level_up": EventImpact({"confidence": +0.10, "attachment": +0.04}),

    "owner_afk_start": EventImpact({"attention_hunger": +0.10, "attachment": -0.06}),
    "owner_afk_end": EventImpact({"attention_hunger": -0.08, "attachment": +0.05}),

    "milestone_reached": EventImpact({"attachment": +0.12, "confidence": +0.12}),
    "sleep_obtained": EventImpact({"fatigue": -0.18, "confidence": +0.04}),
}


# --------------------------------------------------------------------------------------
# The drive state
# --------------------------------------------------------------------------------------
@dataclass
class Drives:
    values: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.values:
            self.values = [BASELINE[name] for name in DRIVE_NAMES]
        if len(self.values) != NUM_DRIVES:
            raise ValueError(f"expected {NUM_DRIVES} drives, got {len(self.values)}")
        for i, v in enumerate(self.values):
            self.values[i] = _clamp(v)

    # ---- access --------------------------------------------------------------------
    def get(self, name: str) -> float:
        return self.values[D[name]]

    def level(self, name: str) -> int:
        return level_of(self.get(name))

    def level_name(self, name: str) -> str:
        return level_name(self.get(name))

    def as_dict(self) -> dict[str, float]:
        return {name: round(self.values[i], 4) for i, name in enumerate(DRIVE_NAMES)}

    def levels(self) -> dict[str, str]:
        return {name: self.level_name(name) for name in DRIVE_NAMES}

    def dominant(self) -> str:
        """The drive currently most in charge. Drives at rest do not compete for control."""
        best = DRIVE_NAMES[0]
        best_score = -1.0
        for name in DRIVE_NAMES:
            # A drive's authority is its value above its baseline: a habitually protective
            # Pip is not "dominated" by protectiveness, only an unusually protective one is.
            score = self.get(name) - BASELINE[name]
            score = max(-1.0, min(1.0, score * 3.0))
            if score > best_score:
                best_score = score
                best = name
        return best

    # ---- dynamics ------------------------------------------------------------------
    def perceive(self, event: str, strength: float = 1.0) -> dict[str, float]:
        """Applies an event. Returns the deltas that were applied (for logging/debugging).

        A drive already pinned at 1.0 cannot rise further, so without the spillover below a
        terrified Pip would stop responding to escalating danger - it would hit its ceiling
        and flatline exactly when things got worse. Real nervous systems cross-saturate: when
        one pathway maxes out, the pressure goes somewhere else. Here, the excess of a drive
        that cannot rise is transferred to its natural neighbours, so EXTREME states escalate
        into *different* behaviour instead of freezing.
        """
        impact = EVENT_IMPACTS.get(event)
        if impact is None:
            return {}
        applied: dict[str, float] = {}
        spillover: dict[str, float] = {}
        for name, delta in impact.deltas.items():
            before = self.get(name)
            after = _clamp(before + delta * strength)
            self.values[D[name]] = after
            applied[name] = round(after - before, 4)
            wanted = before + delta * strength
            if wanted > 1.0 and delta > 0:
                spillover[name] = wanted - 1.0

        if spillover:
            for source, excess in spillover.items():
                for target, share in SPILLOVER[source].items():
                    before = self.get(target)
                    self.values[D[target]] = _clamp(before + excess * share)
                    moved = round(self.get(target) - before, 4)
                    if moved:
                        applied[target] = round(applied.get(target, 0.0) + moved, 4)
        return applied

    def drift(self, minutes: float, suppress: dict[str, float] | None = None) -> None:
        """Relaxes each drive toward baseline.

        A drive held high by an ongoing situation (the owner bleeding, a storm) should not
        relax as if nothing were happening, so `suppress` can name drives to hold.
        """
        suppress = suppress or {}
        for name in DRIVE_NAMES:
            if suppress.get(name):
                continue
            base = BASELINE[name]
            current = self.get(name)
            rate = RECOVERY_PER_MINUTE[name] * minutes
            if current > base:
                current = max(base, current - rate)
            elif current < base:
                current = min(base, current + rate)
            self.values[D[name]] = _clamp(current)

    def nudge(self, name: str, delta: float) -> None:
        self.values[D[name]] = _clamp(self.get(name) + delta)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


# When a drive is already at maximum and an event pushes it further, the excess bleeds into
# these drives. The pairings are psychological: fear feeds resentment, over-attachment turns
# into desperation for attention, exhaustion breeds irritation.
SPILLOVER: dict[str, dict[str, float]] = {
    "protectiveness": {"vigilance": 0.4, "fatigue": 0.4, "attachment": 0.2},
    "irritation": {"attachment": -0.4, "confidence": -0.2, "attention_hunger": 0.2},
    "attachment": {"attention_hunger": 0.5, "protectiveness": 0.3},
    "attention_hunger": {"irritation": 0.3, "attachment": -0.2},
    "fatigue": {"irritation": 0.5, "vigilance": -0.3, "confidence": -0.3},
    "confidence": {"protectiveness": 0.3},
    "curiosity": {"attention_hunger": 0.3},
    # Panic erodes composure; so does being pushed past endurance.
    "vigilance": {"protectiveness": 0.6, "irritation": 0.3, "fatigue": 0.3,
                  "confidence": -0.2, "sanity": -0.25},
}


# --------------------------------------------------------------------------------------
# Urges: what a drive pushes Pip to do
# --------------------------------------------------------------------------------------
# An urge is a proposal. It is only carried out if its strength beats the threshold that the
# other drives impose - which is how "Pip knows, but chooses not to act" is implemented.
@dataclass(frozen=True)
class Urge:
    name: str
    drive: str          # which drive generates it
    base_strength: float
    min_level: int      # the drive must reach this level for the urge to exist at all
    action: str         # the world action it maps to


URGES = [
    # protectiveness.
    #
    # Ordering matters. A protective creature escalates from *warning* to *intervening* to
    # *taking the blow*, so the strong urges are the ones that act. An earlier version had
    # retreat outrank intervention, and a Pip watching its owner being beaten by another
    # player would advise running away - technically protective, emotionally wrong.
    Urge("rescue", "protectiveness", 0.90, LEVEL_HIGH, "HEAL_URGENT"),
    Urge("intervene", "protectiveness", 0.88, LEVEL_HIGH, "INTERVENE"),
    Urge("shield", "protectiveness", 0.75, LEVEL_HIGH, "COMBAT_SUPPORT"),
    Urge("warn_danger", "protectiveness", 0.45, LEVEL_HIGH, "WARN_DANGER"),
    Urge("urge_retreat", "protectiveness", 0.40, LEVEL_MEDIUM, "TACTICAL_RETREAT"),
    # vigilance
    Urge("light_the_way", "vigilance", 0.55, LEVEL_HIGH, "LIGHT_UP"),
    Urge("alert_owner", "vigilance", 0.60, LEVEL_HIGH, "WARN_DANGER"),
    Urge("mention_plague", "vigilance", 0.65, LEVEL_HIGH, "CURE_PLAGUE"),
    # attachment
    Urge("greet", "attachment", 0.55, LEVEL_HIGH, "SOCIAL_GREET"),
    Urge("soulbond_moment", "attachment", 0.70, LEVEL_EXTREME, "SOULBOND_ACKNOWLEDGE"),
    Urge("comfort", "attachment", 0.45, LEVEL_MEDIUM, "COMFORT"),
    # irritation
    Urge("scold", "irritation", 0.60, LEVEL_HIGH, "SCOLD"),
    Urge("refuse", "irritation", 0.85, LEVEL_EXTREME, "REFUSE_HEAL"),
    Urge("steal", "irritation", 0.50, LEVEL_HIGH, "STEAL_COIN_TAX"),
    # attention
    Urge("demand_attention", "attention_hunger", 0.50, LEVEL_HIGH, "DEMAND_ATTENTION"),
    Urge("miss_you", "attention_hunger", 0.45, LEVEL_HIGH, "COMMENT_MISSING_FRIEND"),
    # curiosity
    Urge("comment", "curiosity", 0.40, LEVEL_MEDIUM, "COMMENT_GENERIC"),
    Urge("fetch", "curiosity", 0.45, LEVEL_MEDIUM, "FETCH_ITEM"),
    # fatigue
    Urge("complain", "fatigue", 0.45, LEVEL_HIGH, "COMPLAIN"),
]
URGE_BY_NAME = {u.name: u for u in URGES}


def urge_strength(drives: Drives, urge: Urge, context: dict[str, float]) -> float:
    """How strongly this urge presses right now (0..1), or 0 if the drive is too quiet.

    `context` carries situational multipliers such as {"owner_health": 0.1} or
    {"hostiles": 1.0} - the urge only makes sense if the world supports it.
    """
    value = drives.get(urge.drive)
    if level_of(value) < urge.min_level:
        return 0.0

    # Map the drive's level into a multiplier so HIGH is genuinely pressing and EXTREME is
    # overwhelming rather than a small step further.
    level = level_of(value)
    level_multiplier = {LEVEL_LOW: 0.15, LEVEL_MEDIUM: 0.55,
                        LEVEL_HIGH: 1.0, LEVEL_EXTREME: 1.45}[level]
    strength = urge.base_strength * level_multiplier

    # Situational relevance. Missing context means the urge is less justified.
    relevance = context.get(urge.name, context.get("default", 1.0))
    return _clamp(strength * relevance)


def threshold_for(drives: Drives, urge: Urge) -> float:
    """The bar an urge must clear before Pip acts.

    The threshold is raised by drives that make Pip more cautious or more stubborn, and
    lowered by drives that make it bolder or more desperate. This is the core of
    "knows the event, decides whether to act".
    """
    base = 0.35
    # A confident creature needs less provocation to act.
    base += (0.50 - drives.get("confidence")) * 0.30
    # A tired one needs much more.
    base += drives.get("fatigue") * 0.35
    # Being irritated makes Pip act on *scolding* sooner but on *helping* later.
    if urge.action in ("HEAL_URGENT", "COMBAT_SUPPORT", "TACTICAL_RETREAT", "CURE_PLAGUE"):
        base += drives.get("irritation") * 0.40
        base -= drives.get("protectiveness") * 0.15
    else:
        base -= drives.get("irritation") * 0.20
    # An attention-starved Pip speaks up with very little excuse.
    if urge.drive == "attention_hunger":
        base -= (drives.get("attention_hunger") - 0.5) * 0.30
    return max(0.05, min(0.95, base))


def select_urge(drives: Drives, context: dict[str, float]) -> tuple[Urge | None, float, float]:
    """Picks the urge with the largest margin over its threshold.

    Returns (urge or None, best_margin, best_strength). None means Pip perceived everything
    and chose to do nothing - a valid, common outcome.
    """
    best: Urge | None = None
    best_margin = 0.0
    best_strength = 0.0
    for urge in URGES:
        strength = urge_strength(drives, urge, context)
        if strength <= 0.0:
            continue
        threshold = threshold_for(drives, urge)
        margin = strength / max(0.01, threshold) - 1.0
        if margin > best_margin:
            best = urge
            best_margin = margin
            best_strength = strength
    return best, best_margin, best_strength


# --------------------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------------------
def _demo() -> None:
    d = Drives()
    print("fresh Pip:", d.levels())
    print("dominant:", d.dominant())
    print()

    print("owner is hit by another player:")
    print("  deltas:", d.perceive("owner_damaged_by_player"))
    print("  levels:", d.levels())
    urge, margin, strength = select_urge(d, {"rescue": 1.0, "default": 1.0})
    print(f"  urge: {urge.name if urge else 'none'} strength={strength:.2f} margin={margin:.2f}")
    print()

    print("same hit, but Pip is exhausted and irritated to the brim:")
    tired = Drives([0.2, 0.9, 0.9, 0.95, 0.3, 0.2, 0.3, 0.95])
    tired.perceive("owner_damaged_by_player")
    urge2, margin2, strength2 = select_urge(tired, {"rescue": 1.0, "default": 1.0})
    print("  levels:", tired.levels())
    print(f"  urge: {urge2.name if urge2 else 'none - knows, does not act'}"
          f" strength={strength2:.2f} margin={margin2:.2f}")


if __name__ == "__main__":
    _demo()
