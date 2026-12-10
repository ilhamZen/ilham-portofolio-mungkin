#!/usr/bin/env python3
"""Pip's perception: everything on the player side and the server side that Pip can notice.

The distinction that matters is **perceive vs. react**. Pip notices a great deal and reacts to
very little. Perception posts events into the drive model; the drive model decides whether any
of them become an urge worth acting on.

Three sources, all merged into one sense stream:

  PLAYER side   health, hunger, air, fall, sprint, inventory, hands, XP, position, rotation,
                block being looked at, damage taken and its cause, deaths, sleep
  SERVER side   time, weather, light, biome, dimension, mobs and their targets, other players,
                item drops, block changes nearby, structure/level, TPS pressure
  SOCIAL side   friends online, name familiarity, milestone hours, recent Pip interactions

Each observation is turned into zero or more events with a strength, so "the player was hit"
becomes a specific event with a specific magnitude rather than a boolean.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pip_drives as drv

# --------------------------------------------------------------------------------------
# Raw observations
# --------------------------------------------------------------------------------------
@dataclass
class PlayerSide:
    """Everything the plugin can read about the player."""
    name: str = "owner"
    health: float = 20.0
    max_health: float = 20.0
    absorption: float = 0.0
    food: int = 20
    saturation: float = 5.0
    air: int = 300
    max_air: int = 300
    xp_level: int = 0
    fire_ticks: int = 0
    fall_distance: float = 0.0
    on_ground: bool = True
    sprinting: bool = False
    sneaking: bool = False
    flying: bool = False
    swimming: bool = False
    in_water: bool = False
    vehicle: bool = False
    main_hand: str = "air"
    off_hand: str = "air"
    inventory_full: bool = False
    hotbar_full: bool = False
    looking_at_block: str = "air"
    sleep_ticks: int = 0
    alive_seconds: float = 0.0
    deaths: int = 0
    last_damage_cause: str | None = None
    last_damage_amount: float = 0.0
    last_attacker_is_player: bool = False
    last_attacker_name: str | None = None

    @property
    def health_fraction(self) -> float:
        return 0.0 if self.max_health <= 0 else max(0.0, min(1.0, self.health / self.max_health))

    @property
    def air_fraction(self) -> float:
        return 0.0 if self.max_air <= 0 else max(0.0, min(1.0, self.air / self.max_air))

    @property
    def hunger_fraction(self) -> float:
        return max(0.0, min(1.0, self.food / 20.0))


@dataclass
class ServerSide:
    """Everything the plugin can read about the world."""
    world_name: str = "world"
    dimension: str = "overworld"
    time_of_day: int = 6000
    storm: bool = False
    thundering: bool = False
    light_level: int = 15
    block_light: int = 0
    sky_light: int = 15
    y_level: int = 70
    biome: str = "plains"
    underground: bool = False
    mobs_nearby: int = 0
    mobs_targeting_owner: int = 0
    mobs_hostile_types: list[str] = field(default_factory=list)
    other_players: list[str] = field(default_factory=list)
    items_on_ground: int = 0
    tps: float = 20.0
    difficulty: str = "normal"
    is_raining: bool = False
    deep_since: float = 0.0


@dataclass
class SocialSide:
    """What Pip remembers about the relationship."""
    active_hours: float = 0.0
    trust: float = 0.5
    affection: float = 0.5
    respect: float = 0.5
    days_since_friend: float = 0.0
    friend_online: bool = False
    times_helped: int = 0
    times_refused: int = 0
    last_interaction_seconds: float = 999.0
    known_name: bool = True


# --------------------------------------------------------------------------------------
# Perceptions produced from observations
# --------------------------------------------------------------------------------------
@dataclass
class Perception:
    event: str
    strength: float
    detail: str = ""


class PerceptionEngine:
    """Turns observations into events. Stateful: it detects *changes*, not steady states."""

    def __init__(self) -> None:
        self.plague_stage = 0
        self.prev_health = None
        self.prev_food = None
        self.prev_air = None
        self.prev_mobs = 0
        self.prev_underground = False
        self.prev_night = False
        self.prev_storm = False
        self.prev_deep = False
        self.prev_friend_online = False
        self.prev_sprinting = False
        self.was_critical = False
        self.was_afk = False
        self.seen_owner = False

    # ---- main entry ----------------------------------------------------------------
    def sense(self, p: PlayerSide, s: ServerSide, so: SocialSide,
              plague_stage: int = 0) -> list[Perception]:
        self.plague_stage = plague_stage
        out: list[Perception] = []

        # --- damage ---------------------------------------------------------------
        # The single most important perception: did the owner just take damage, from what?
        if self.prev_health is not None and p.health < self.prev_health - 0.01:
            lost = self.prev_health - p.health
            strength = min(2.0, 0.4 + lost / 6.0)
            cause = (p.last_damage_cause or "unknown").lower()
            if p.last_attacker_is_player:
                out.append(Perception("owner_damaged_by_player", strength,
                                      f"hit by {p.last_attacker_name or 'another player'} for {lost:.1f}"))
            elif "mob" in cause or "entity" in cause or "zombie" in cause or "skeleton" in cause \
                    or "creeper" in cause or "spider" in cause or "attack" in cause:
                out.append(Perception("owner_damaged_by_mob", strength, f"{cause} for {lost:.1f}"))
            else:
                out.append(Perception("owner_damaged", strength, f"{cause} for {lost:.1f}"))
        # --- critical thresholds (edge triggered) --------------------------------
        hf = p.health_fraction
        if hf < 0.20 and not self.was_critical:
            out.append(Perception("owner_health_critical", 1.0 + (0.20 - hf) * 3.0,
                                  f"health {hf:.0%}"))
            self.was_critical = True
        elif hf >= 0.35:
            self.was_critical = False
        elif hf < 0.40:
            out.append(Perception("owner_health_low", 0.5, f"health {hf:.0%}"))

        # Record health *after* the comparisons, so the next call diffs against this value.
        self.prev_health = p.health

        if p.air_fraction < 0.15:
            out.append(Perception("owner_stamina_empty", 0.6, "drowning"))
        if p.sprinting and not self.prev_sprinting:
            out.append(Perception("owner_sprinting_hard", 0.3))
        self.prev_sprinting = p.sprinting

        # --- food ---------------------------------------------------------------
        if self.prev_food is not None and p.food > self.prev_food:
            out.append(Perception("owner_ate", 0.6, f"food {self.prev_food}->{p.food}"))
        self.prev_food = p.food

        # --- hands / inventory ---------------------------------------------------
        if p.inventory_full:
            out.append(Perception("inventory_full", 0.2))

        # --- death ---------------------------------------------------------------
        # (handled by the plugin directly, since health passes through 0)

        # --- world: time / weather ------------------------------------------------
        night = not (0 <= s.time_of_day < 12000)
        if night and not self.prev_night:
            out.append(Perception("night_fell", 0.8))
        elif not night and self.prev_night:
            out.append(Perception("day_began", 0.6))
        self.prev_night = night

        storm = s.storm or s.thundering
        if storm and not self.prev_storm:
            out.append(Perception("weather_storm", 1.0 if s.thundering else 0.6))
        elif not storm and self.prev_storm:
            out.append(Perception("weather_clear", 0.4))
        self.prev_storm = storm

        # --- world: mobs ----------------------------------------------------------
        if s.mobs_targeting_owner > 0 and self.prev_mobs == 0:
            out.append(Perception("mob_targeting_owner",
                                  min(2.0, 0.6 + s.mobs_targeting_owner * 0.3),
                                  f"{s.mobs_targeting_owner} targeting"))
        elif s.mobs_nearby > self.prev_mobs:
            out.append(Perception("mob_spawned_near", 0.3, f"mobs {self.prev_mobs}->{s.mobs_nearby}"))
        elif s.mobs_nearby == 0 and self.prev_mobs > 0:
            out.append(Perception("mob_killed", 0.5))
        self.prev_mobs = s.mobs_nearby

        # --- world: depth ---------------------------------------------------------
        if s.underground and not self.prev_underground:
            out.append(Perception("entered_cave", 0.5, f"y={s.y_level}"))
        elif not s.underground and self.prev_underground:
            out.append(Perception("returned_surface", 0.5))
        self.prev_underground = s.underground

        deep = s.y_level < 0
        if deep and not self.prev_deep:
            out.append(Perception("reached_deep", 0.7, f"y={s.y_level}"))
        self.prev_deep = deep

        # --- social ---------------------------------------------------------------
        if so.friend_online and not self.prev_friend_online:
            out.append(Perception("friend_logged_in", 0.8))
            self.prev_friend_online = True
        elif not so.friend_online and self.prev_friend_online:
            out.append(Perception("friend_left", 0.5))
            self.prev_friend_online = False

        # AFK detection from inactivity.
        # A player who just joined has no interaction history to measure, and
        # last_interaction_seconds defaults high - so the first observation always looked
        # like AFK. Perception only starts judging inactivity once it has seen the player
        # present at least once.
        afk = self.seen_owner and so.last_interaction_seconds > 120.0
        self.seen_owner = True
        if afk and not self.was_afk:
            out.append(Perception("owner_afk_start", 0.6))
            self.was_afk = True
        elif not afk and self.was_afk:
            out.append(Perception("owner_afk_end", 0.5))
            self.was_afk = False

        return out

    # ---- context for urge relevance -------------------------------------------------
    def context(self, p: PlayerSide, s: ServerSide, so: SocialSide,
                recent: list[Perception]) -> dict[str, float]:
        """How relevant each urge is, given the world. Missing = less justified."""
        seen = {r.event for r in recent}
        hf = p.health_fraction
        return {
            "rescue": 1.0 if hf < 0.45 else (0.55 if hf < 0.6 else 0.0),
            "intervene": 1.0 if p.last_attacker_is_player else 0.0,
            "shield": 1.0 if s.mobs_targeting_owner > 0 else 0.3,
            "warn_danger": 1.0 if p.last_attacker_is_player else (0.5 if s.mobs_nearby else 0.0),
            "light_the_way": 1.0 if s.light_level < 7 else 0.0,
            "alert_owner": 1.0 if s.mobs_targeting_owner else 0.0,
            "mention_plague": 1.0 if getattr(self, "plague_stage", 0) >= 2 else 0.0,
            "urge_retreat": 1.0 if hf < 0.25 and s.mobs_targeting_owner > 2 else 0.0,
            "greet": 1.0 if "friend_logged_in" in seen or "owner_joined" in seen else 0.3,
            "soulbond_moment": 1.0 if so.active_hours > 80 else 0.0,
            "comfort": 1.0 if hf < 0.5 else (0.4 if so.affection > 0.6 else 0.0),
            # Scolding needs a reason, but an EXTREME drive should not need a *good* one.
            # A Pip this irritated finds fault with standing still; context only sets the
            # strength, and the threshold check decides whether it actually speaks up.
            "scold": 1.0 if (p.fall_distance > 5 or hf < 0.5 or "owner_damaged" in seen) else 0.55,
            "refuse": 1.0 if hf < 0.2 else 0.0,
            "steal": 1.0 if p.inventory_full or "money_spent" in seen else 0.0,
            "demand_attention": 1.0 if so.last_interaction_seconds > 60 else 0.2,
            "miss_you": 1.0 if so.days_since_friend > 1.5 else 0.0,
            "comment": 1.0 if s.light_level < 10 or s.y_level < 40 or s.storm else 0.4,
            "fetch": 1.0 if s.items_on_ground > 0 else 0.0,
            "complain": 1.0 if s.tps < 15 or so.active_hours > 40 else 0.55,
            "default": 0.6,
        }





# --------------------------------------------------------------------------------------
# Demo: a session with a full sense stream
# --------------------------------------------------------------------------------------
def _demo() -> None:
    eng = PerceptionEngine()
    drives = drv.Drives()

    print("=== a short session ===")
    print("start:", drives.levels(), "| dominant:", drives.dominant())
    print()

    steps = [
        ("owner joins", PlayerSide(), ServerSide(time_of_day=6000), SocialSide()),
        ("night falls, mobs appear",
         PlayerSide(), ServerSide(time_of_day=14000, light_level=3, mobs_nearby=4,
                                  mobs_targeting_owner=2), SocialSide()),
        ("owner is hit by another player",
         PlayerSide(health=12.0, last_damage_cause="player",
                    last_attacker_is_player=True, last_attacker_name="Griefer"),
         ServerSide(time_of_day=14000), SocialSide()),
        ("owner bleeding out",
         PlayerSide(health=2.0), ServerSide(time_of_day=14000, mobs_nearby=3,
                                            mobs_targeting_owner=1), SocialSide()),
    ]

    for label, p, s, so in steps:
        perceptions = eng.sense(p, s, so)
        print(f"--- {label}")
        for per in perceptions:
            deltas = drives.perceive(per.event, per.strength)
            print(f"    sensed {per.event:26s} x{per.strength:.1f}  ({per.detail})")
            if deltas:
                print(f"           drives move: {deltas}")
        ctx = eng.context(p, s, so, perceptions)
        urge, margin, strength = drv.select_urge(drives, ctx)
        levels = drives.levels()
        print(f"    levels: " + ", ".join(f"{k}={v}" for k, v in levels.items()))
        print(f"    dominant: {drives.dominant()}")
        if urge is None:
            print("    decided: NOTHING (every urge below its threshold)")
        else:
            print(f"    decided: {urge.action}  (urge={urge.name} strength={strength:.2f} "
                  f"margin={margin:.2f})")
        print()


if __name__ == "__main__":
    _demo()
