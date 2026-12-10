package dev.noblecompanion.ai;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

public final class PipFeelingTracker {

    public enum FeelingMetric {
        TRUST,
        AFFECTION,
        RESPECT
    }

    public enum EventType {
        LISTEN_ADVICE,
        SURVIVE_AFTER_HELP,
        IGNORE_WARNING,
        DIE_STUPIDLY,
        DISABLE_FREQUENTLY,
        RIGHT_CLICK,
        ACTIVE_PLAYTIME,
        AFK_EXCESSIVE,
        MILESTONE,
        IMPRESSIVE_SKILL
    }

    public record FeelingState(int trust, int affection, int respect, long updatedAtMillis) {
        public FeelingState {
            trust = clamp(trust);
            affection = clamp(affection);
            respect = clamp(respect);
        }

        private static int clamp(int value) {
            return Math.max(0, Math.min(100, value));
        }
    }

    private final Map<UUID, FeelingState> states = new ConcurrentHashMap<>();
    private final Map<UUID, Deque<EventType>> history = new ConcurrentHashMap<>();

    public PipFeelingTracker() {
        // intentionally lightweight, deterministic and persisted by the owning plugin
    }

    public void registerEvent(UUID playerId, EventType eventType) {
        if (playerId == null) {
            return;
        }
        FeelingState current = states.getOrDefault(playerId, new FeelingState(50, 50, 50, System.currentTimeMillis()));
        int trust = current.trust();
        int affection = current.affection();
        int respect = current.respect();

        switch (eventType) {
            case LISTEN_ADVICE -> trust += 7;
            case SURVIVE_AFTER_HELP -> trust += 6;
            case IGNORE_WARNING -> trust -= 9;
            case DIE_STUPIDLY -> trust -= 12;
            case DISABLE_FREQUENTLY -> affection -= 10;
            case RIGHT_CLICK -> affection += 5;
            case ACTIVE_PLAYTIME -> affection += 4;
            case AFK_EXCESSIVE -> affection -= 9;
            case MILESTONE -> respect += 8;
            case IMPRESSIVE_SKILL -> respect += 10;
        }

        states.put(playerId, new FeelingState(trust, affection, respect, System.currentTimeMillis()));

        Deque<EventType> events = history.computeIfAbsent(playerId, key -> new ArrayDeque<>());
        events.addLast(eventType);
        while (events.size() > 100) {
            events.removeFirst();
        }
    }

    public FeelingState get(UUID playerId) {
        return states.getOrDefault(playerId, new FeelingState(50, 50, 50, System.currentTimeMillis()));
    }

    public void updateFromHistory(UUID playerId) {
        Deque<EventType> events = history.get(playerId);
        if (events == null || events.isEmpty()) {
            return;
        }
        FeelingState base = get(playerId);
        int trust = base.trust();
        int affection = base.affection();
        int respect = base.respect();

        long listens = events.stream().filter(type -> type == EventType.LISTEN_ADVICE).count();
        long ignored = events.stream().filter(type -> type == EventType.IGNORE_WARNING).count();
        long deaths = events.stream().filter(type -> type == EventType.DIE_STUPIDLY).count();
        long skills = events.stream().filter(type -> type == EventType.IMPRESSIVE_SKILL).count();

        trust += (int) listens * 3 - (int) ignored * 4 - (int) deaths * 5;
        affection += (int) events.stream().filter(type -> type == EventType.RIGHT_CLICK).count() * 2
                - (int) events.stream().filter(type -> type == EventType.DISABLE_FREQUENTLY).count() * 3;
        respect += (int) skills * 4 - (int) events.stream().filter(type -> type == EventType.DIE_STUPIDLY).count() * 3;

        states.put(playerId, new FeelingState(trust, affection, respect, System.currentTimeMillis()));
    }

    /**
     * The parts of the player's state the world sensor needs, plus the VitalityBridge readings.
     * Keeping it as a record keeps the sensor deterministic and testable.
     */
    public record Snapshot(int trust, int affection, int respect,
                           double staminaPercent, int plagueStage) {
    }
}
