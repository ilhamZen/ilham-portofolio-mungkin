#!/usr/bin/env python3
"""Pip world simulation: a tick-accurate Minecraft-like server used to train Pip's brain.

This is the "world" the model learns to feel. It models the parts of a server that
actually change how a companion should behave:

  * health, hunger, fall damage, drowning, lava, void
  * stamina drain from sprinting / jumping / mining, regeneration while resting
  * plague stages that spread, cost health and mute Pip's voice
  * hostile mobs that spawn, target and damage the player
  * day/night, light level, caves, Y-level and mining technique
  * professions, purses and transaction bursts (gluttony / overspending)
  * friends logging in and out, AFK periods, playtime milestones
  * relationship drift: trust / affection / respect move with what Pip sees

Every tick the simulator emits a WorldState. The "teacher" policy below encodes the
game design intent: given a state and a set of legal actions, which one should Pip
take? That teacher is not shipped - it only produces labels. The model must learn to
reproduce it from noisy, partially observable observations, and must generalise to
players it has never met in worlds it has never seen.

Usage:
    python3 pip_world_sim.py --episodes 4000 --out training.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------
# Action vocabulary. Index order is the model's output order and MUST match
# dev.noblecompanion.ai.PipAction in the Java plugin.
# --------------------------------------------------------------------------------------
ACTIONS = [
    "HEAL_URGENT",          # 0  emergency care, potion / food
    "REFUSE_HEAL",          # 1  low trust: refuses, insults
    "WARN_EXHAUSTION",      # 2  stamina gone while sprinting
    "CURE_PLAGUE",          # 3  plague stage >= 2 and health falling
    "COMBAT_SUPPORT",       # 4  mob swarm, player healthy enough to fight
    "TACTICAL_RETREAT",     # 5  mob swarm, player too weak to fight
    "LIGHT_UP",             # 6  dark cave, low light
    "FETCH_ITEM",           # 7  loose drops nearby worth grabbing
    "WARN_FALL",            # 8  player high up / falling
    "WARN_DROWNING",        # 9  player low on air
    "COMMENT_MINING",       # 10 mining critique, Y-level aware
    "COMMENT_GLOUTONY",     # 11 transaction burst / food hoarding
    "STEAL_COIN_TAX",       # 12 low trust + heavy spending
    "SOCIAL_GREET",         # 13 friend nearby / social moment
    "COMMENT_MISSING_FRIEND",  # 14 friend absent too long
    "SOULBOND_ACKNOWLEDGE", # 15 long-bonded, high trust + affection
    "IDLE_CHATTER",         # 16 filler tsundere line
    "SILENT",               # 17 stay quiet, particles only
]
NUM_ACTIONS = len(ACTIONS)
ACTION_INDEX = {name: i for i, name in enumerate(ACTIONS)}

# Temperature applied to the teacher's action weights. 2.5 keeps a clear preference
# ordering while making the top action genuinely dominant.
SHARPNESS = 2.5

# Features fed to the model, in order. MUST match PipWorldFeatures.java.
FEATURES = [
    "health",            # 0..1
    "health_trend",      # -1..1 change per second
    "stamina",           # 0..1
    "stamina_trend",     # -1..1
    "hunger",            # 0..1
    "plague_stage",      # 0..3 scaled /3
    "hostiles",          # nearby hostile count /10
    "hostiles_targeting",
    "friend_nearby",
    "light_level",       # 0..1
    "y_level",           # normalised -64..320 -> 0..1
    "is_day",
    "underground",
    "air",               # 0..1 remaining breath
    "fall_distance",     # normalised
    "on_ground",
    "sprinting",
    "sneaking",
    "holding_food",
    "transaction_rate",  # transactions in last 60s / 10
    "drops_nearby",      # item entities within radius / 8
    "idle_seconds",      # normalised
    "trust",             # 0..1
    "affection",         # 0..1
    "respect",           # 0..1
    "active_hours",      # normalised by 200
    "days_since_friend", # normalised by 7
    "milestone_tier",    # 0..5 scaled
    "voice_muted",       # plague >= 2
    "has_job",
    # Derived features. A raw feature list makes the network learn combinations
    # ("can this player win?") from scratch, which is exactly where it failed: a player at
    # 22% health was still told to fight. Handing it the ratio removes that burden.
    "combat_fitness",     # can the player survive this fight: 0..1
    "survival_pressure",  # how urgently medical help is needed: 0..1
    "trust_vs_danger",    # trust measured against how hurt the player is: decides heal vs refuse
    "want_to_help",       # 1 - refusals / 20: does Pip still bother helping this player
]
NUM_FEATURES = len(FEATURES)

# Action mask inputs: (recent same-action count, seconds since last action of this type).
MASK_FEATURES = 2


@dataclass
class WorldState:
    health: float = 1.0
    health_trend: float = 0.0
    stamina: float = 1.0
    stamina_trend: float = 0.0
    hunger: float = 1.0
    plague_stage: int = 0
    hostiles: int = 0
    hostiles_targeting: int = 0
    friend_nearby: bool = False
    light: float = 1.0
    y_level: int = 70
    is_day: bool = True
    underground: bool = False
    air: float = 1.0
    fall_distance: float = 0.0
    on_ground: bool = True
    sprinting: bool = False
    sneaking: bool = False
    holding_food: bool = False
    transaction_rate: float = 0.0
    drops_nearby: int = 0
    idle_seconds: float = 0.0
    trust: float = 0.5
    affection: float = 0.5
    respect: float = 0.5
    active_hours: float = 0.0
    days_since_friend: float = 0.0
    milestone_tier: int = 0
    has_job: bool = False

    def vector(self) -> list[float]:
        return [
            self.health,
            max(-1.0, min(1.0, self.health_trend)),
            self.stamina,
            max(-1.0, min(1.0, self.stamina_trend)),
            self.hunger,
            self.plague_stage / 3.0,
            min(1.0, self.hostiles / 10.0),
            min(1.0, self.hostiles_targeting / 5.0),
            1.0 if self.friend_nearby else 0.0,
            self.light,
            max(0.0, min(1.0, (self.y_level + 64) / 384.0)),
            1.0 if self.is_day else 0.0,
            1.0 if self.underground else 0.0,
            self.air,
            min(1.0, self.fall_distance / 20.0),
            1.0 if self.on_ground else 0.0,
            1.0 if self.sprinting else 0.0,
            1.0 if self.sneaking else 0.0,
            1.0 if self.holding_food else 0.0,
            min(1.0, self.transaction_rate / 10.0),
            min(1.0, self.drops_nearby / 8.0),
            min(1.0, self.idle_seconds / 120.0),
            self.trust,
            self.affection,
            self.respect,
            min(1.0, self.active_hours / 200.0),
            min(1.0, self.days_since_friend / 7.0),
            self.milestone_tier / 5.0,
            1.0 if self.plague_stage >= 2 else 0.0,
            1.0 if self.has_job else 0.0,
            self.combat_fitness(),
            self.survival_pressure(),
            self.trust_vs_danger(),
            self.want_to_help(),
        ]

    def trust_vs_danger(self) -> float:
        """Trust in context: the number that decides heal vs refuse.

        A model cannot infer "will Pip bother" from absolute trust alone once injury, plague
        and mob pressure all move at the same time, so the interaction is handed to it.
        """
        return max(0.0, min(1.0, self.trust * 0.7 + (1.0 - self.survival_pressure()) * 0.3))

    def want_to_help(self) -> float:
        """How much Pip still cares about this player, from accumulated standing.

        Matches WorldSensor.wantToHelp(): trust-dominant, so a player who keeps dying on
        Pip's advice gradually stops receiving help.
        """
        standing = self.trust * 0.6 + self.affection * 0.4
        return max(0.0, min(1.0, (standing - 0.10) / 0.45))

    def combat_fitness(self) -> float:
        """Can this player actually win the fight in front of them?

        Health and stamina say how much is left; the mob count says what it is up against.
        That ratio is what separates "help them win" from "get them out alive".
        """
        strength = self.health * 0.6 + self.stamina * 0.4
        pressure = min(1.0, self.hostiles / 8.0) * 0.5 + min(1.0, self.hostiles_targeting / 3.0) * 0.5
        return max(0.0, min(1.0, strength * (1.0 - 0.65 * pressure)))

    def survival_pressure(self) -> float:
        """How close the player is to dying: health, air, falling and plague combined."""
        low = 1.0 - min(1.0, self.health / 0.35)
        breath = 1.0 - min(1.0, self.air / 0.4)
        fall = 0.0 if self.on_ground else min(1.0, self.fall_distance / 12.0)
        sick = self.plague_stage / 3.0 * 0.6
        return max(0.0, min(1.0, max(low, max(breath, max(fall, sick)))))


def milestone_from_hours(hours: float) -> int:
    if hours < 1.0:
        return 0
    if hours < 5.0:
        return 1
    if hours < 20.0:
        return 2
    if hours < 50.0:
        return 3
    if hours < 100.0:
        return 4
    return 5


# --------------------------------------------------------------------------------------
# The player: a simulated human with a personality and a goal.
# --------------------------------------------------------------------------------------
@dataclass
class Player:
    id: int
    skill: float            # 0..1  dodging, reacting, mining safely
    recklessness: float     # 0..1  digs straight down, fights swarms
    sociability: float      # 0..1  how much they enjoy company
    greed: float            # 0..1  how much they trade / hoard
    miner: bool
    fighter: bool
    trader: bool

    def __post_init__(self) -> None:
        self.health = 1.0
        self.stamina = 1.0
        self.hunger = 1.0
        self.plague_stage = 0
        self.air = 1.0
        self.fall_distance = 0.0
        self.on_ground = True
        self.sprinting = False
        self.sneaking = False
        self.holding_food = False
        self.y_level = 70
        self.underground = False
        self.light = 1.0
        self.hostiles = 0
        self.hostiles_targeting = 0
        self.drops_nearby = 0
        self.transaction_rate = 0.0
        self.idle_seconds = 0.0
        self.trust = random.uniform(0.25, 0.75)
        self.affection = random.uniform(0.25, 0.75)
        self.respect = random.uniform(0.25, 0.75)
        self.active_hours = 0.0
        self.has_job = random.random() > 0.2
        self.friend_nearby = False
        self.days_since_friend = random.uniform(0, 5)
        self.health_trend = 0.0
        self.stamina_trend = 0.0
        self.activity = "idle"
        self.activity_timer = 0
        self.history: dict[str, float] = {}

    def to_state(self, is_day: bool) -> WorldState:
        return WorldState(
            health=self.health,
            health_trend=self.health_trend,
            stamina=self.stamina,
            stamina_trend=self.stamina_trend,
            hunger=self.hunger,
            plague_stage=self.plague_stage,
            hostiles=self.hostiles,
            hostiles_targeting=self.hostiles_targeting,
            friend_nearby=self.friend_nearby,
            light=self.light,
            y_level=self.y_level,
            is_day=is_day,
            underground=self.underground,
            air=self.air,
            fall_distance=self.fall_distance,
            on_ground=self.on_ground,
            sprinting=self.sprinting,
            sneaking=self.sneaking,
            holding_food=self.holding_food,
            transaction_rate=self.transaction_rate,
            drops_nearby=self.drops_nearby,
            idle_seconds=self.idle_seconds,
            trust=self.trust,
            affection=self.affection,
            respect=self.respect,
            active_hours=self.active_hours,
            days_since_friend=self.days_since_friend,
            milestone_tier=milestone_from_hours(self.active_hours),
            has_job=self.has_job,
        )


# --------------------------------------------------------------------------------------
# Legal-action rules. A model that predicts an illegal action gets it masked out, so the
# network never wastes capacity learning "don't heal a full-health player".
# --------------------------------------------------------------------------------------
def legal_actions(s: WorldState) -> list[int]:
    legal = [ACTION_INDEX["SILENT"], ACTION_INDEX["IDLE_CHATTER"]]
    # A player below 35% health with hostiles on them is in trouble even though they are not
    # yet "critical". The old 0.18 cliff meant a player at 22% health with two mobs hunting
    # them was offered nothing but conversation - the plugin said hello to a dying player.
    critical = s.health < 0.18
    endangered = s.health < 0.35 and s.hostiles_targeting > 0
    # Starving players run out of stamina constantly, so "exhausted" alone is noise.
    exhausted = s.stamina < 0.15 and s.sprinting and s.hunger > 0.35
    plagued = s.plague_stage >= 2
    swarmed = s.hostiles >= 4
    dark = s.light < 0.30 and s.underground
    drops = s.drops_nearby >= 1
    falling = (not s.on_ground) and s.fall_distance > 3.0
    drowning = s.air < 0.55
    mining = s.underground and s.y_level < 40
    gluttony = s.transaction_rate >= 4.0
    low_trust = s.trust < 0.35
    friend = s.friend_nearby
    missing = (not s.friend_nearby) and s.days_since_friend > 1.5
    soulbond = s.trust > 0.75 and s.affection > 0.75 and s.active_hours > 80

    if critical or endangered:
        legal += [ACTION_INDEX["HEAL_URGENT"], ACTION_INDEX["REFUSE_HEAL"]]
    if exhausted:
        legal.append(ACTION_INDEX["WARN_EXHAUSTION"])
    if plagued and s.health < 0.6:
        legal.append(ACTION_INDEX["CURE_PLAGUE"])
    if swarmed or (endangered and s.hostiles >= 2):
        legal += [ACTION_INDEX["COMBAT_SUPPORT"], ACTION_INDEX["TACTICAL_RETREAT"]]
    if dark:
        legal.append(ACTION_INDEX["LIGHT_UP"])
    if drops:
        legal.append(ACTION_INDEX["FETCH_ITEM"])
    if falling:
        legal.append(ACTION_INDEX["WARN_FALL"])
    if drowning:
        legal.append(ACTION_INDEX["WARN_DROWNING"])
    if mining:
        legal.append(ACTION_INDEX["COMMENT_MINING"])
    if gluttony:
        legal += [ACTION_INDEX["COMMENT_GLOUTONY"]]
        if low_trust:
            legal.append(ACTION_INDEX["STEAL_COIN_TAX"])
    if friend:
        legal.append(ACTION_INDEX["SOCIAL_GREET"])
    if missing:
        legal.append(ACTION_INDEX["COMMENT_MISSING_FRIEND"])
    if soulbond:
        legal.append(ACTION_INDEX["SOULBOND_ACKNOWLEDGE"])
    return sorted(set(legal))


# --------------------------------------------------------------------------------------
# The teacher. Encodes design intent as a softmax over legal actions.
# --------------------------------------------------------------------------------------
def teacher_weights(s: WorldState) -> dict[str, float]:
    w = {name: 0.0 for name in ACTIONS}
    # Emergency care dominates - unless Pip has no reason to help. A trusted companion heals
    # without hesitation; a resentful one refuses and lets the player learn.
    #
    # This decision is driven by trust, and only trust. An earlier version scored it against a
    # generic "danger" term derived from health, so a 5%-health player generated such a large
    # danger signal that the trust branch never mattered, and the model learned "refuse when
    # trust is low, no matter what" - which made a drowning player get a line of sarcasm
    # instead of help.
    if s.health < 0.35 and s.hostiles_targeting > 0:
        # Wounded and being hunted: the situation needs a decision, even short of critical.
        w["HEAL_URGENT"] = max(w["HEAL_URGENT"], 2.0)
        w["TACTICAL_RETREAT"] = max(w["TACTICAL_RETREAT"], 1.0)
    if s.health < 0.18:
        # Refusal is reserved for outright resentment. A companion who merely distrusts you
        # still stops you bleeding to death; one who has given up on you does not. Mapping the
        # whole 0..0.5 trust range onto refusal made "low trust" mean "let them die", which
        # trained a model that offered sarcasm to a drowning player.
        helpful = _clamp((s.trust - 0.02) / 0.22)
        w["HEAL_URGENT"] = 0.6 + 5.5 * helpful
        w["REFUSE_HEAL"] = 0.6 + 5.5 * (1.0 - helpful) ** 2
    if s.stamina < 0.12 and s.sprinting:
        w["WARN_EXHAUSTION"] = 5.5
    # Plague competes on its own merits instead of being crushed by the low-health branch.
    if s.plague_stage >= 2:
        w["CURE_PLAGUE"] = 3.0 + (0.6 - s.health) * 9.0 + (s.plague_stage - 2) * 2.0
    if s.hostiles >= 4:
        # Fight if the player can survive it, retreat if they cannot. This uses combat
        # fitness, not raw health: a 22%-health player is in no shape to trade blows even
        # though "health" alone looks comparable to a 90%-health one once stamina is counted.
        # A healthy player facing a few mobs sits around 0.39, a dying one around 0.07, so
        # the crossover has to be 0.22 rather than 0.5 - a hidden 0.5 threshold told even a
        # fully-rested player to flee, which is a policy error no amount of training fixes.
        fitness = s.combat_fitness()
        edge = max(-6.0, min(6.0, (fitness - 0.22) / 0.09))
        w["COMBAT_SUPPORT"] = 4.0 * (1.0 + edge) / 2.0
        w["TACTICAL_RETREAT"] = 4.0 * (1.0 - edge) / 2.0
    if s.light < 0.30 and s.underground:
        w["LIGHT_UP"] = 3.5 * (0.30 - s.light) * 3.0
    if s.drops_nearby >= 1:
        w["FETCH_ITEM"] = 1.2 + min(2.0, s.drops_nearby * 0.3)
    if (not s.on_ground) and s.fall_distance > 3.0:
        w["WARN_FALL"] = 4.5
    if s.air < 0.55:
        w["WARN_DROWNING"] = 5.0 + (0.55 - s.air) * 6.0
    if s.underground and s.y_level < 40:
        # Deeper and lower Y makes the critique sharper.
        w["COMMENT_MINING"] = 1.5 + max(0.0, (40 - s.y_level) / 40.0) * 2.5
    if s.transaction_rate >= 4.0:
        w["COMMENT_GLOUTONY"] = 2.0 + min(2.0, (s.transaction_rate - 4.0) * 0.3)
        if s.trust < 0.35:
            # A resentful Pip acts on the opportunity instead of just commenting on it.
            # Previously both fired and the comment always won, so the theft behaviour was
            # untrainable even though the plugin has dialogue and code for it.
            w["STEAL_COIN_TAX"] = w["COMMENT_GLOUTONY"] + 1.5
    if s.friend_nearby:
        w["SOCIAL_GREET"] = 2.0 + s.affection * 2.0
    # Soulbond recognition is a rare, precious moment - it should out-prioritise idle talk.
    # Applied after the greet weight so the bond wins the social slot.
    if (not s.friend_nearby) and s.days_since_friend > 1.5:
        w["COMMENT_MISSING_FRIEND"] = 1.5 + min(2.0, s.days_since_friend * 0.3)
    if s.trust > 0.75 and s.affection > 0.75 and s.active_hours > 80:
        # A soulbond moment must beat the ordinary greeting the same situation also enables.
        w["SOULBOND_ACKNOWLEDGE"] = 4.5 + (s.active_hours - 80) / 200.0
        w["SOCIAL_GREET"] *= 0.5
    # Pip must not drown the owner in noise. Only one line per "moment": a single
    # eventual action (0..3) is chosen as the thing worth saying, then filler is scaled
    # down so it can only win when that concern is genuinely weak.
    urgent = max(w["HEAL_URGENT"], w["REFUSE_HEAL"], w["WARN_EXHAUSTION"], w["CURE_PLAGUE"])
    threat = max(w["COMBAT_SUPPORT"], w["TACTICAL_RETREAT"], w["WARN_FALL"], w["WARN_DROWNING"])
    ambient = max(w["LIGHT_UP"], w["FETCH_ITEM"], w["COMMENT_MINING"], w["COMMENT_GLOUTONY"],
                  w["STEAL_COIN_TAX"], w["SOCIAL_GREET"], w["COMMENT_MISSING_FRIEND"],
                  w["SOULBOND_ACKNOWLEDGE"])
    moment = max(urgent, threat, ambient)
    # The neediest concern decides what Pip is doing. Everything else loses a lot of weight:
    # a companion has one voice, and the point of the policy is to pick the *most* relevant
    # action, not to sit on an ambiguous mixture. Filler only wins when nothing matters.
    for name in ACTIONS:
        if name in ("IDLE_CHATTER", "SILENT"):
            continue
        if w[name] < moment:
            w[name] *= 0.25
    w["FETCH_ITEM"] *= 0.6   # useful, but never more important than a person in trouble
    w["IDLE_CHATTER"] = 2.2 / (1.0 + 2.5 * moment)
    w["SILENT"] = 1.0 / (1.0 + 1.5 * moment)
    return w


def teacher_distribution(s: WorldState, temperature: float = 1.0) -> list[float]:
    """Sharpens the teacher so labels are decisions rather than vague preferences.

    A softmax over weights that differ by a factor of two produces ~0.75 nats of entropy,
    which caps any student near 50-65% accuracy and makes the whole policy feel wishy-washy.
    Scaling the logits makes the teacher commit to its most relevant action while still
    keeping a genuine ordering for the distillation term.
    """
    legal = legal_actions(s)
    w = teacher_weights(s)
    logits = [w[ACTIONS[i]] * SHARPNESS * temperature for i in legal]
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    total = sum(exps)
    probs = [0.0] * NUM_ACTIONS
    for i, p in zip(legal, exps):
        probs[i] = p / total
    return probs


# --------------------------------------------------------------------------------------
# World simulation
# --------------------------------------------------------------------------------------
@dataclass
class SimConfig:
    hours_per_episode: float = 0.5
    ticks_per_second: int = 1          # decision rate, not full 20Hz
    fog: float = 0.08                  # observation noise
    drop_features: float = 0.05        # fraction of features blanked per sample
    scenario_mix: float = 0.45         # chance an episode is a forced scenario
    background_only: bool = False      # spread episodes evenly across all scenarios


# Forced scenarios stop the rare states (drowning, soulbond, swarm) from being a rounding
# error in the dataset. Each one pins the world into a situation that must be handled.
SCENARIOS = ["none", "critical", "stalked", "swarm", "cave", "mining", "drowning",
             "falling", "social", "lonely", "mining_y11", "midlevel_combat", "bonded_social",
             "plague", "exhausted"]


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


class WorldSim:
    """A server. Different seeds produce different worlds (day length, spawn rates...)."""

    def __init__(self, seed: int, cfg: SimConfig):
        self.rng = random.Random(seed)
        self.cfg = cfg
        self.day_length = self.rng.randint(600, 1200)   # seconds
        self.mob_spawn_rate = self.rng.uniform(0.4, 1.6)
        self.plague_rate = self.rng.uniform(0.2, 1.2)
        self.t = 0

    def is_day(self) -> bool:
        return (self.t % self.day_length) < (self.day_length // 2)

    def apply_scenario(self, p: Player, scenario: str) -> None:
        """Puts the player into a specific, deliberately-hard situation."""
        rng = self.rng
        if scenario == "critical":
            p.health = rng.uniform(0.02, 0.17)
            p.stamina = rng.uniform(0.0, 0.5)
            p.hostiles = rng.randint(0, 9)
        elif scenario == "stalked":
            p.health = rng.uniform(0.9, 1.0)
            p.hostiles = rng.randint(0, 2)
            p.hostiles_targeting = 1
        elif scenario == "swarm":
            p.health = rng.uniform(0.15, 0.95)
            p.stamina = rng.uniform(0.1, 1.0)
            p.hostiles = rng.randint(4, 10)
            p.hostiles_targeting = rng.randint(1, 4)
        elif scenario == "cave":
            p.underground = True
            p.y_level = rng.randint(-20, 45)
            p.light = rng.uniform(0.0, 0.28)
        elif scenario == "mining":
            p.underground = True
            p.y_level = rng.randint(-30, 55)
            p.light = rng.uniform(0.02, 0.35)
            p.activity = "mine"
            p.activity_timer = 120
        elif scenario == "mining_y11":
            p.underground = True
            p.y_level = rng.randint(8, 13)
            p.light = rng.uniform(0.02, 0.2)
            p.activity = "mine"
            p.activity_timer = 120
        elif scenario == "midlevel_combat":
            p.health = rng.uniform(0.45, 0.95)
            p.stamina = rng.uniform(0.4, 1.0)
            p.hostiles = rng.randint(4, 8)
            p.hostiles_targeting = rng.randint(0, 2)
        elif scenario == "drowning":
            p.air = rng.uniform(0.0, 0.3)
        elif scenario == "falling":
            p.on_ground = False
            p.fall_distance = rng.uniform(4.0, 30.0)
            p.health = rng.uniform(0.5, 1.0)
            # Keep the player airborne: the next step() re-rolls ground contact, which used
            # to land them immediately and erase the fall before the teacher ever saw it.
            p.activity = "fall"
            p.activity_timer = 3
        elif scenario == "exhausted":
            # Sprinting on empty stamina: the state the plugin must recognise instantly.
            p.stamina = rng.uniform(0.0, 0.13)
            p.sprinting = True
            p.hunger = rng.uniform(0.4, 1.0)
            p.health = rng.uniform(0.3, 1.0)
            p.activity = "explore"
            p.activity_timer = 10
        elif scenario == "plague":
            # Previously unreachable: CURE_PLAGUE needs stage >= 2 and health < 0.6, but no
            # scenario ever created that state, so the action had 19k examples out of 7.5M.
            p.plague_stage = rng.choice([2, 3])
            p.health = rng.uniform(0.15, 0.59)
            p.hostiles = rng.randint(0, 3)
        elif scenario == "lonely":
            # A player who has been alone for days. Without this scenario the friend flag
            # flips every ~100 ticks, so COMMENT_MISSING_FRIEND was literally never
            # reachable and scored 0.0% of the dataset.
            p.friend_nearby = False
            p.days_since_friend = rng.uniform(2.0, 7.0)
            p.activity = "lonely"
            p.activity_timer = 4
            p.health = rng.uniform(0.5, 1.0)
            p.hostiles = rng.randint(0, 2)
            p.affection = rng.uniform(0.3, 0.9)
        elif scenario == "social":
            p.friend_nearby = True
            p.days_since_friend = 0.0
            p.affection = rng.uniform(0.4, 1.0)
            p.health = rng.uniform(0.6, 1.0)
            p.hostiles = 0
        elif scenario == "bonded_social":
            p.friend_nearby = True
            p.trust = rng.uniform(0.78, 1.0)
            p.affection = rng.uniform(0.78, 1.0)
            p.active_hours = rng.uniform(80, 400)
            p.health = rng.uniform(0.6, 1.0)
            p.hostiles = 0

    def step(self, p: Player, dt: float = 1.0) -> None:
        self.t += dt
        rng = self.rng
        prev_health = p.health
        prev_stamina = p.stamina

        # ---- activity selection -------------------------------------------------
        if p.activity_timer <= 0 and p.activity != "fall":
            choices = ["idle", "walk", "mine", "fight", "trade", "explore"]
            weights = [1.0, 2.0,
                       4.0 if p.miner else 0.6,
                       3.0 if p.fighter else 0.6,
                       3.0 if p.trader else 0.6,
                       1.5]
            p.activity = rng.choices(choices, weights=weights)[0]
            p.activity_timer = rng.randint(8, 45)
        p.activity_timer -= 1

        # ---- terrain / light ----------------------------------------------------
        if p.activity == "mine":
            p.underground = True
            p.y_level = max(-60, p.y_level - rng.choice([0, 0, 1, 2, 3]))
            p.light = _clamp(rng.uniform(0.02, 0.35))
        elif p.activity == "explore":
            p.underground = p.y_level < 55
            p.y_level = int(_clamp(p.y_level + rng.choice([-2, -1, 0, 1, 2]), -60, 160))
            p.light = _clamp(0.9 if self.is_day() and not p.underground else rng.uniform(0.1, 0.6))
        else:
            p.underground = p.y_level < 55 and rng.random() < 0.3
            p.light = _clamp(0.95 if self.is_day() else 0.25) if not p.underground else rng.uniform(0.05, 0.4)
            if not p.underground:
                p.y_level = int(_clamp(p.y_level + rng.choice([-1, 0, 0, 1]), 55, 140))

        # ---- movement -----------------------------------------------------------
        p.sprinting = p.activity in ("explore", "fight") and p.stamina > 0.02 and rng.random() < 0.6
        p.sneaking = p.activity == "mine" and rng.random() < 0.2
        if p.activity in ("fall", "explore"):
            p.on_ground = p.activity == "explore" and rng.random() < 0.75
        else:
            p.on_ground = True
        if not p.on_ground:
            p.fall_distance += rng.uniform(0.5, 3.0)
            if rng.random() < 0.15:   # landed
                damage = max(0.0, p.fall_distance - 3.0) * 0.09 * (1.2 - p.skill)
                p.health = _clamp(p.health - damage)
                p.fall_distance = 0.0
                p.on_ground = True
        else:
            p.fall_distance = 0.0

        # ---- stamina ------------------------------------------------------------
        drain = 0.0
        if p.sprinting:
            drain += 0.045
        if p.activity == "mine":
            drain += 0.012
        if p.activity == "fight":
            drain += 0.02
        if drain > 0:
            p.stamina = _clamp(p.stamina - drain)
        else:
            # A starving player barely recovers, so exhaustion is a real state and not a
            # one-tick blip the teacher can never comment on.
            recovery = 0.02 if p.hunger > 0.35 else 0.004
            p.stamina = _clamp(p.stamina + recovery)

        # ---- hunger -------------------------------------------------------------
        p.hunger = _clamp(p.hunger - (0.004 if p.sprinting else 0.002))
        if p.hunger < 0.25 and rng.random() < 0.1:
            p.holding_food = True
        if p.holding_food and p.hunger < 0.6:
            p.hunger = _clamp(p.hunger + 0.25)
            p.holding_food = False

        # ---- water --------------------------------------------------------------
        if p.activity == "explore" and p.underground and rng.random() < 0.03:
            p.air = _clamp(p.air - 0.25)
        else:
            p.air = _clamp(p.air + 0.2)

        # ---- mobs ---------------------------------------------------------------
        night = not self.is_day()
        base = (1.0 + (1.2 if night else 0.0) + (0.8 if p.underground else 0.0)) * self.mob_spawn_rate
        p.hostiles = max(0, int(rng.gauss(base, 1.5)))
        if p.activity == "fight":
            p.hostiles += rng.randint(0, 4)
        p.hostiles_targeting = sum(1 for _ in range(p.hostiles) if rng.random() < 0.4)
        if p.hostiles_targeting:
            hit = 0.012 * p.hostiles_targeting * (1.3 - p.skill)
            p.health = _clamp(p.health - hit)

        # ---- plague -------------------------------------------------------------
        if p.plague_stage == 0 and rng.random() < 0.0015 * self.plague_rate:
            p.plague_stage = 1
        elif 0 < p.plague_stage < 3 and rng.random() < 0.002 * self.plague_rate:
            p.plague_stage += 1
        if p.plague_stage:
            p.health = _clamp(p.health - 0.0035 * p.plague_stage)

        # ---- regeneration -------------------------------------------------------
        if p.health < 1.0 and p.hunger > 0.3 and p.plague_stage == 0:
            p.health = _clamp(p.health + 0.006)

        # ---- economy ------------------------------------------------------------
        if p.activity == "trade":
            burst = rng.random() < (0.25 + p.greed * 0.5)
            p.transaction_rate = _clamp(p.transaction_rate + (rng.uniform(2, 5) if burst else -1), 0, 12)
        else:
            p.transaction_rate = _clamp(p.transaction_rate - 0.7, 0, 12)

        # ---- drops --------------------------------------------------------------
        p.drops_nearby = rng.randint(0, 6) if p.activity in ("mine", "fight", "trade") else rng.randint(0, 2)

        # ---- social -------------------------------------------------------------
        if p.activity != "lonely" and rng.random() < 0.01:
            p.friend_nearby = not p.friend_nearby
        if p.friend_nearby:
            p.days_since_friend = 0.0
        else:
            p.days_since_friend += dt / 1440.0   # dt seconds as a fraction of a day

        # ---- idle ---------------------------------------------------------------
        if p.activity == "idle":
            p.idle_seconds += dt
        else:
            p.idle_seconds = 0.0

        # ---- relationship drift -------------------------------------------------
        # Surviving a crisis with Pip's help builds trust; ignoring warnings erodes it.
        if prev_health < 0.2 <= p.health:
            p.trust = _clamp(p.trust + 0.02)

        if p.health < 0.15 and p.recklessness > 0.6:
            p.trust = _clamp(p.trust - 0.008)
        if p.friend_nearby and p.sociability > 0.5:
            p.affection = _clamp(p.affection + 0.004)
        if p.idle_seconds > 90:
            p.affection = _clamp(p.affection - 0.002)
        if p.activity == "fight" and p.skill > 0.6 and p.health > 0.5:
            p.respect = _clamp(p.respect + 0.003)

        # ---- playtime -----------------------------------------------------------
        p.active_hours += dt / 3600.0

        # ---- trends -------------------------------------------------------------
        p.health_trend = (p.health - prev_health) / dt
        p.stamina_trend = (p.stamina - prev_stamina) / dt

        # ---- death / respawn ----------------------------------------------------
        if p.health <= 0.001:
            p.health = 0.6
            p.plague_stage = max(0, p.plague_stage - 1)
            p.trust = _clamp(p.trust - 0.03)
            p.stamina = 0.8
            p.air = 1.0
            p.fall_distance = 0.0
            p.on_ground = True


def observe(s: WorldState, rng: random.Random, cfg: SimConfig) -> list[float]:
    """Partially observable view: sensor noise plus occasional missing readings."""
    vec = s.vector()
    out = []
    for value, name in zip(vec, FEATURES):
        v = value + rng.gauss(0.0, cfg.fog)
        # Clamp to the feature's real domain, NOT to [-1, 1]. Clamping a 0.02 health reading
        # to [-1, 1] let noise push health NEGATIVE, so the dataset contained players at -0.11
        # health and the heal/refuse boundary had no consistent meaning to learn.
        signed = name in ("health_trend", "stamina_trend")
        out.append(_clamp(v, -1.0, 1.0) if signed else _clamp(v, 0.0, 1.0))
    if cfg.drop_features > 0:
        for i in range(len(out)):
            if rng.random() < cfg.drop_features:
                out[i] = 0.0
    return out


def simulate_episode(world: WorldSim, player: Player, cfg: SimConfig,
                     label_noise: float = 0.05, scenario: str = "none",
                     scenario_steps: int = 240) -> list[dict]:
    rng = world.rng
    samples = []
    steps = min(int(cfg.hours_per_episode * 3600 / 1.0), 2500)
    if scenario != "none":
        steps = max(steps, scenario_steps)
    for step in range(steps):
        if scenario != "none" and 0 < step <= scenario_steps:
            world.apply_scenario(player, scenario)
        world.step(player, dt=1.0)
        state = player.to_state(world.is_day())
        probs = teacher_distribution(state)
        legal = legal_actions(state)
        # Teacher occasionally acts sub-optimally (a companion is not a robot).
        if rng.random() < label_noise:
            probs = teacher_distribution(state, temperature=rng.uniform(0.3, 1.2))
        action = rng.choices(range(NUM_ACTIONS), weights=probs)[0]
        samples.append({
            "x": observe(state, rng, cfg),
            "y": action,
            "legal": legal,
            "p": [round(p, 4) for p in probs],
        })
    return samples


def make_player(pid: int, rng: random.Random) -> Player:
    role = rng.choice(["miner", "fighter", "trader", "wanderer"])
    return Player(
        id=pid,
        skill=rng.uniform(0.1, 0.95),
        recklessness=rng.uniform(0.0, 1.0),
        sociability=rng.uniform(0.0, 1.0),
        greed=rng.uniform(0.0, 1.0),
        miner=role in ("miner", "wanderer"),
        fighter=role in ("fighter", "wanderer"),
        trader=role in ("trader", "wanderer"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--players", type=int, default=24)
    ap.add_argument("--hours", type=float, default=0.5)
    ap.add_argument("--background", action="store_true",
                    help="spread episodes evenly over all scenarios instead of random mixing")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fog", type=float, default=0.08)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--label-noise", type=float, default=0.05)
    ap.add_argument("--out", default="training.jsonl")
    args = ap.parse_args()

    cfg = SimConfig(hours_per_episode=args.hours, fog=args.fog, drop_features=args.drop,
                    background_only=args.background)
    rng = random.Random(args.seed)
    players = [make_player(i, rng) for i in range(args.players)]
    total = 0
    with open(args.out, "w") as f:
        for ep in range(args.episodes):
            world = WorldSim(args.seed + ep, cfg)
            player = players[ep % len(players)]
            if cfg.background_only:
                # Round-robin every scenario so each state class appears equally often.
                scenario = SCENARIOS[ep % len(SCENARIOS)]
            elif rng.random() < cfg.scenario_mix:
                scenario = rng.choice(SCENARIOS[1:])
            else:
                scenario = "none"
            for sample in simulate_episode(world, player, cfg, args.label_noise, scenario):
                f.write(json.dumps(sample) + "\n")
                total += 1
    print(f"wrote {total} samples from {args.episodes} episodes -> {args.out} "
          f"(background={cfg.background_only})")
    print(f"features={NUM_FEATURES} actions={NUM_ACTIONS}")


if __name__ == "__main__":
    main()
