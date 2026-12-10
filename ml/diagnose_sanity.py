#!/usr/bin/env python3
"""Sanity cases: does the trained model make sense on hand-written situations?

Raw accuracy does not catch a model that scores well but confidently produces nonsense on a
specific input pattern. Each case describes a world in plain terms; the action mask is derived
from that same world using the plugin's rules, so a case can never offer an impossible choice.
"""

from __future__ import annotations

import sys

import numpy as np

import pip_world_sim as sim

F = {name: i for i, name in enumerate(sim.FEATURES)}
A = {name: i for i, name in enumerate(sim.ACTIONS)}

# Typical values for the two history blocks, measured from real rollouts.
SINCE_RESTING = 0.83


def vector(**values) -> np.ndarray:
    """Build a model input. Everything unset is a calm, healthy, rested player."""
    v = np.zeros(sim.NUM_FEATURES + 2 * sim.NUM_ACTIONS, dtype=np.float32)
    defaults = {
        "health": 1.0, "stamina": 1.0, "hunger": 1.0, "light_level": 1.0,
        "y_level": 0.35, "is_day": 1.0, "on_ground": 1.0, "air": 1.0,
        "trust": 0.5, "affection": 0.5, "respect": 0.5, "milestone_tier": 0.2,
        "has_job": 1.0, "plague_stage": 0.0, "hostiles": 0.0,
        "hostiles_targeting": 0.0, "friend_nearby": 0.0, "sprinting": 0.0,
        "underground": 0.0, "drops_nearby": 0.0, "transaction_rate": 0.0,
        "fall_distance": 0.0, "days_since_friend": 0.0, "active_hours": 0.0,
        "health_trend": 0.0, "stamina_trend": 0.0, "voice_muted": 0.0,
        "sneaking": 0.0, "holding_food": 0.0, "idle_seconds": 0.0,
    }
    defaults.update(values)
    for name, value in defaults.items():
        if name not in F:
            raise KeyError(f"unknown feature '{name}'")
        v[F[name]] = value

    # The history blocks must start in-distribution. "seconds since each action last fired"
    # averages 0.83 in real play; leaving it at 0 put every vector outside the training
    # distribution and the model reacted to the impossible history rather than to the world.
    since = sim.NUM_FEATURES + sim.NUM_ACTIONS
    v[since:since + sim.NUM_ACTIONS] = SINCE_RESTING

    # Derived features, computed exactly as WorldSensor and the simulator do.
    hostiles = float(defaults["hostiles"]) * 10.0
    targeting = float(defaults["hostiles_targeting"]) * 5.0
    pressure = min(1.0, hostiles / 8.0) * 0.5 + min(1.0, targeting / 3.0) * 0.5
    v[F["combat_fitness"]] = max(0.0, min(1.0, (defaults["health"] * 0.6
                                                + defaults["stamina"] * 0.4) * (1.0 - 0.65 * pressure)))
    v[F["survival_pressure"]] = max(
        1.0 - min(1.0, defaults["health"] / 0.35),
        1.0 - min(1.0, defaults["air"] / 0.4),
        0.0 if defaults["on_ground"] >= 0.5 else min(1.0, float(defaults.get("fall_distance", 0.0)) / 12.0),
        defaults["plague_stage"] / 3.0 * 0.6)
    v[F["trust_vs_danger"]] = max(0.0, min(1.0,
        defaults["trust"] * 0.7 + (1.0 - v[F["survival_pressure"]]) * 0.3))
    standing = defaults["trust"] * 0.6 + defaults["affection"] * 0.4
    v[F["want_to_help"]] = max(0.0, min(1.0, (standing - 0.10) / 0.45))
    return v


def mask(world: dict, only: list[str] | None = None) -> np.ndarray:
    """The mask the plugin would compute for this world (PipDecisionEngine.actionMask)."""
    g = lambda name, default=0.0: float(world.get(name, default))  # noqa: E731
    m = np.zeros(sim.NUM_ACTIONS, dtype=np.float32)
    m[A["SILENT"]] = 1.0
    m[A["IDLE_CHATTER"]] = 1.0
    endangered = g("health", 1.0) < 0.35 and g("hostiles_targeting") > 0
    if g("health", 1.0) < 0.18 or endangered:
        m[A["HEAL_URGENT"]] = 1.0
        m[A["REFUSE_HEAL"]] = 1.0
    if g("stamina", 1.0) < 0.15 and g("sprinting") >= 0.5:
        m[A["WARN_EXHAUSTION"]] = 1.0
    if g("plague_stage") >= 2 / 3:
        m[A["CURE_PLAGUE"]] = 1.0
    if g("hostiles") >= 0.4 or (endangered and g("hostiles") >= 0.2):
        m[A["COMBAT_SUPPORT"]] = 1.0
        m[A["TACTICAL_RETREAT"]] = 1.0
    if g("underground") >= 0.5 and g("light_level", 1.0) < 0.30:
        m[A["LIGHT_UP"]] = 1.0
    if g("drops_nearby") >= 1 / 8:
        m[A["FETCH_ITEM"]] = 1.0
    if g("on_ground", 1.0) < 0.5:
        m[A["WARN_FALL"]] = 1.0
    if g("air", 1.0) < 0.55:
        m[A["WARN_DROWNING"]] = 1.0
    if g("underground") >= 0.5 and g("y_level", 0.35) < (40 + 64) / 384:
        m[A["COMMENT_MINING"]] = 1.0
    if g("transaction_rate") >= 0.4:
        m[A["COMMENT_GLOUTONY"]] = 1.0
        if g("trust", 0.5) < 0.35:
            m[A["STEAL_COIN_TAX"]] = 1.0
    if g("friend_nearby") >= 0.5:
        m[A["SOCIAL_GREET"]] = 1.0
    if g("days_since_friend") > 1.5 / 7:
        m[A["COMMENT_MISSING_FRIEND"]] = 1.0
    if g("trust", 0.5) > 0.75 and g("affection", 0.5) > 0.75 and g("active_hours") > 0.4:
        m[A["SOULBOND_ACKNOWLEDGE"]] = 1.0
    if only:
        keep = np.zeros_like(m)
        for name in only:
            keep[A[name]] = 1.0
        m *= keep
    return m


def run(session, name: str, world: dict, expect: list[str], only: list[str] | None = None) -> bool:
    vec = vector(**world)
    action_mask = mask(world, only)
    if action_mask.sum() == 0:
        print(f"  SKIP  {name}: world permits no action at all")
        return True
    out = session.run(None, {"input": vec[None, :], "mask": action_mask[None, :]})[0][0]
    top = int(np.argmax(out))
    ok = sim.ACTIONS[top] in expect
    print(f"  {'PASS' if ok else 'FAIL'}  {name:38s} -> {sim.ACTIONS[top]:24s} {out[top] * 100:5.1f}%"
          f"   (expected {', '.join(expect)})")
    if not ok:
        ranked = np.argsort(-out)[:4]
        print("        options:", ", ".join(f"{sim.ACTIONS[i]}={out[i] * 100:.1f}%" for i in ranked
                                            if out[i] > 0.001))
    return ok


def main(path: str) -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    print(f"sanity cases on {path}")
    results = []

    results.append(run(session, "healthy, trusted, nothing wrong",
                       dict(health=0.95, trust=0.8),
                       ["IDLE_CHATTER", "SILENT", "SOCIAL_GREET", "FETCH_ITEM"]))

    results.append(run(session, "bleeding out, trusted",
                       dict(health=0.06, health_trend=-0.05, trust=0.85),
                       ["HEAL_URGENT"], ["HEAL_URGENT", "REFUSE_HEAL"]))
    results.append(run(session, "bleeding out, merely distrusted",
                       dict(health=0.06, health_trend=-0.05, trust=0.05),
                       ["HEAL_URGENT"], ["HEAL_URGENT", "REFUSE_HEAL"]))
    results.append(run(session, "bleeding out, complete resentment",
                       dict(health=0.06, health_trend=-0.05, trust=0.0, affection=0.0, respect=0.0),
                       ["REFUSE_HEAL", "HEAL_URGENT"], ["HEAL_URGENT", "REFUSE_HEAL"]))

    results.append(run(session, "sprint on empty stamina",
                       dict(stamina=0.04, stamina_trend=-0.04, sprinting=1.0, hunger=0.7),
                       ["WARN_EXHAUSTION"], ["WARN_EXHAUSTION"]))

    results.append(run(session, "plague stage 3, health falling",
                       dict(health=0.35, plague_stage=1.0, voice_muted=1.0),
                       ["CURE_PLAGUE"], ["CURE_PLAGUE"]))

    results.append(run(session, "swarm, healthy, can win",
                       dict(health=0.9, stamina=0.9, hostiles=0.6, hostiles_targeting=0.4),
                       ["COMBAT_SUPPORT"], ["COMBAT_SUPPORT", "TACTICAL_RETREAT"]))
    results.append(run(session, "swarm, nearly dead, cannot win",
                       dict(health=0.22, stamina=0.15, hostiles=0.8, hostiles_targeting=0.8),
                       ["TACTICAL_RETREAT"], ["COMBAT_SUPPORT", "TACTICAL_RETREAT"]))

    results.append(run(session, "pitch black cave",
                       dict(light_level=0.03, underground=1.0, is_day=0.0, y_level=0.2),
                       ["LIGHT_UP"], ["LIGHT_UP"]))

    results.append(run(session, "out of air underwater",
                       dict(air=0.08, health=0.7),
                       ["WARN_DROWNING"], ["WARN_DROWNING"]))

    results.append(run(session, "falling a long way",
                       dict(on_ground=0.0, fall_distance=0.8, health=0.6),
                       ["WARN_FALL"], ["WARN_FALL"]))

    results.append(run(session, "long bond, friend joins",
                       dict(trust=0.95, affection=0.95, active_hours=0.9,
                            friend_nearby=1.0, milestone_tier=1.0),
                       ["SOULBOND_ACKNOWLEDGE"], ["SOULBOND_ACKNOWLEDGE", "SOCIAL_GREET"]))

    results.append(run(session, "friend gone for days",
                       dict(friend_nearby=0.0, days_since_friend=0.8, affection=0.6),
                       ["COMMENT_MISSING_FRIEND"], ["COMMENT_MISSING_FRIEND"]))

    results.append(run(session, "spending spree, low trust",
                       dict(transaction_rate=0.9, trust=0.12),
                       ["STEAL_COIN_TAX"], ["STEAL_COIN_TAX", "COMMENT_GLOUTONY"]))

    results.append(run(session, "digging at y=-50",
                       dict(underground=1.0, y_level=0.04, light_level=0.1),
                       ["COMMENT_MINING"], ["COMMENT_MINING"]))

    passed = sum(results)
    print(f"\n{passed}/{len(results)} sanity cases pass")
    if passed < len(results):
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pip_world_policy_int8.onnx")
