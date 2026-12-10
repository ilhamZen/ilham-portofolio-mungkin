package dev.noblecompanion.ai;

import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Pip's emotional state, with decay and post-action relief.
 *
 * <h2>The bug this replaces</h2>
 * The previous build reported identical emotions on every turn - boredom stuck at 0.698 - because
 * nothing ever wrote back to the state after a decision. A creature whose boredom cannot fall
 * after she does something interesting is not bored, she is broken: she will choose the same
 * action forever and her dialogue will repeat with it.
 *
 * <h2>Model</h2>
 * Four feelings, each in [0,1]:
 * <ul>
 *   <li><b>boredom</b> - rises slowly while nothing happens, falls when she does something</li>
 *   <li><b>tiredness</b> - rises with activity, falls with rest</li>
 *   <li><b>happiness</b> - rises with company and success, falls with neglect</li>
 *   <li><b>curiosity</b> - rises with novelty, falls when sated</li>
 * </ul>
 * Each action satisfies the desire that motivated it. Doing the same thing twice satisfies less,
 * which is what stops her looping on one behaviour.
 */
public final class PipEmotionEngine {

    /** What she just did. */
    public enum Action { LEARN, SOCIALIZE, EXPLORE, REST, CREATE, FIGHT, IDLE }

    /** One player's feelings. Mutable, but only on the server thread. */
    public static final class State {
        private double boredom;
        private double tiredness;
        private double happiness;
        private double curiosity;
        private long lastTick;
        private long lastDecision;
        private Action lastAction = Action.IDLE;
        private double lastSatisfaction = 1.0D;

        private State() {
            // A fresh companion starts mildly bored and curious, never desperate.
            this.boredom = 0.35D;
            this.tiredness = 0.15D;
            this.happiness = 0.55D;
            this.curiosity = 0.60D;
            this.lastTick = System.currentTimeMillis();
        }

        public double boredom() {
            return boredom;
        }

        public double tiredness() {
            return tiredness;
        }

        public double happiness() {
            return happiness;
        }

        public double curiosity() {
            return curiosity;
        }

        public long lastDecision() {
            return lastDecision;
        }

        public Action lastAction() {
            return lastAction;
        }

        /** Desires are derived, not stored: whatever she wants most is what she lacks. */
        public double desire(Action action) {
            return switch (action) {
                case LEARN -> this.curiosity * (0.5D + this.boredom * 0.5D);
                case SOCIALIZE -> (0.35D + this.boredom * 0.45D) * (1.0D - this.happiness * 0.4D);
                case EXPLORE -> this.boredom * (0.6D + this.curiosity * 0.6D);
                case REST -> this.tiredness;
                case CREATE -> this.curiosity * 0.7D + this.happiness * 0.3D;
                case FIGHT -> 0.25D;
                case IDLE -> 1.0D - this.boredom;
            };
        }
    }

    private final Map<UUID, State> states = new ConcurrentHashMap<>();
    private static final long DECISION_COOLDOWN_MS = 5_000L;
    private static final long BOREDOM_OVERRIDE = 0L;

    public State state(UUID id) {
        return states.computeIfAbsent(id, key -> new State());
    }

    // ---- per-tick drift -------------------------------------------------------------
    /**
     * Advances the slow drift. Called once per second per player.
     *
     * <p>Boredom and tiredness creep up, happiness and curiosity settle toward neutral. The rates
     * are small on purpose: a feeling that changes every tick is noise, not a mood.
     */
    public void tick(UUID id) {
        State state = state(id);
        long now = System.currentTimeMillis();
        double seconds = Math.max(0.0D, (now - state.lastTick) / 1000.0D);
        state.lastTick = now;

        // Rates are PER SECOND and tiny. The first version scaled by a minutes factor and then by
        // 0.0166, which compounded to almost nothing: 200 ticks moved boredom by 0.00 instead of
        // filling toward the override threshold, so she could never become bored enough to act.
        state.boredom = clamp(state.boredom + 0.004D * seconds);
        state.tiredness = clamp(state.tiredness + 0.002D * seconds);
        state.happiness = drift(state.happiness, 0.5D, 0.0005D * seconds);
        state.curiosity = drift(state.curiosity, 0.5D, 0.0008D * seconds);
    }

    private static double drift(double value, double target, double rate) {
        if (value > target) {
            return Math.max(target, value - rate);
        }
        return Math.min(target, value + rate);
    }

    // ---- post-action relief ---------------------------------------------------------
    /**
     * Applies the emotional consequence of doing something.
     *
     * <p>Satisfaction is scaled by how long it has been since the same action: repeating an action
     * produces diminishing relief, so she cannot farm one behaviour forever.
     */
    public void onAction(UUID id, Action action) {
        State state = state(id);
        double repetition = state.lastAction == action ? 0.45D : 1.0D;

        switch (action) {
            case LEARN -> {
                state.boredom = clamp(state.boredom - 0.15D * repetition);
                state.curiosity = clamp(state.curiosity + 0.10D * repetition);
            }
            case SOCIALIZE -> {
                state.boredom = clamp(state.boredom - 0.20D * repetition);
                state.happiness = clamp(state.happiness + 0.15D * repetition);
            }
            case EXPLORE -> {
                state.boredom = clamp(state.boredom - 0.25D * repetition);
                state.curiosity = clamp(state.curiosity + 0.20D * repetition);
                state.tiredness = clamp(state.tiredness + 0.05D);
            }
            case REST -> {
                state.tiredness = clamp(state.tiredness - 0.30D * repetition);
                state.boredom = clamp(state.boredom + 0.05D);
            }
            case CREATE -> {
                state.boredom = clamp(state.boredom - 0.10D * repetition);
                state.happiness = clamp(state.happiness + 0.05D * repetition);
            }
            case FIGHT -> {
                state.tiredness = clamp(state.tiredness + 0.10D);
                state.happiness = clamp(state.happiness + 0.03D);
            }
            case IDLE -> {
                state.boredom = clamp(state.boredom + 0.03D);
            }
        }
        state.lastAction = action;
        state.lastSatisfaction = repetition;
        state.lastDecision = System.currentTimeMillis();
    }

    // ---- decision gate ---------------------------------------------------------------
    /** Whether she may make a new decision, given the 5-second cooldown. */
    public boolean ready(UUID id) {
        State state = state(id);
        return System.currentTimeMillis() - state.lastDecision >= DECISION_COOLDOWN_MS;
    }

    /**
     * Boredom and exhaustion override normal desire.
     *
     * <p>A creature that is bored past 0.6 will seek stimulation regardless of mood, and one that
     * is exhausted past 0.7 will rest regardless of anything. Returning null means no override.
     */
    public Action override(UUID id) {
        State state = state(id);
        if (state.tiredness > 0.70D) {
            return Action.REST;
        }
        if (state.boredom > 0.60D) {
            // Whichever of explore/socialize she wants more, so the override is still *hers*.
            return state.desire(Action.EXPLORE) >= state.desire(Action.SOCIALIZE)
                    ? Action.EXPLORE : Action.SOCIALIZE;
        }
        return null;
    }

    /** The action she most wants right now, ignoring overrides. */
    public Action strongestDesire(UUID id) {
        State state = state(id);
        Action best = Action.IDLE;
        double bestValue = -1.0D;
        for (Action action : Action.values()) {
            double value = state.desire(action);
            if (value > bestValue) {
                bestValue = value;
                best = action;
            }
        }
        return best;
    }

    public String describe(UUID id) {
        State state = state(id);
        return String.format("bored=%.2f tired=%.2f happy=%.2f curious=%.2f desire=%s",
                state.boredom, state.tiredness, state.happiness, state.curiosity,
                strongestDesire(id));
    }

    public void forget(UUID id) {
        states.remove(id);
    }

    public void clear() {
        states.clear();
    }

    private static double clamp(double value) {
        return Math.max(0.0D, Math.min(1.0D, value));
    }
}
