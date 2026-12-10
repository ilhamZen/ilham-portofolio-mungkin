package dev.noblecompanion.companion;

import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.Bukkit;
import org.bukkit.entity.Player;
import org.bukkit.plugin.Plugin;
import org.bukkit.scheduler.BukkitTask;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.ai.ActivePlaytimeTracker;
import dev.noblecompanion.ai.PipAction;
import dev.noblecompanion.ai.PipBrainInference;
import dev.noblecompanion.ai.PipDecisionEngine;
import dev.noblecompanion.ai.PipFeelingTracker;
import dev.noblecompanion.ai.PipWorldFeatures;
import dev.noblecompanion.ai.WorldSensor;
import dev.noblecompanion.bridge.ProfessionsBridge;
import dev.noblecompanion.bridge.VitalityBridge;

import dev.noblecompanion.data.CompanionData;
import dev.noblecompanion.dialogue.TsundereDialogueSystem;

/**
 * Samples the world and asks Pip's brain what to do.
 *
 * <p>Cost control matters here: this runs for every online player forever, so the scheduler
 * is deliberately cheap. Sensors are read once per second, the network does one 66-value
 * forward pass, and cooldowns stop Pip from commenting on the same thing twice. All the
 * Bukkit work happens on the main thread; nothing is touched from async.
 */
public final class PipBrainScheduler {

    private static final long TICK_MILLIS = 1_000L;
    private static final long SPEECH_COOLDOWN_MILLIS = 45_000L;
    private static final long URGENT_COOLDOWN_MILLIS = 8_000L;

    private final NobleCompanion plugin;
    private final CompanionManager manager;
    private final PipDecisionEngine decisions;
    private final PipBrainInference brain;

    private final VitalityBridge vitality;
    private final ProfessionsBridge professions;
    private final PipFeelingTracker feelings;
    private final ActivePlaytimeTracker playtime;
    private final Map<UUID, Memory> memory = new ConcurrentHashMap<>();
    private BukkitTask task;

    public PipBrainScheduler(NobleCompanion plugin, CompanionManager manager,
                             TsundereDialogueSystem dialogue,
                             VitalityBridge vitality, ProfessionsBridge professions,
                             PipFeelingTracker feelings, ActivePlaytimeTracker playtime,
                             PipDecisionEngine decisions, PipBrainInference brain) {
        this.plugin = plugin;
        this.manager = manager;
        this.decisions = decisions;
        this.brain = brain;
        this.vitality = vitality;
        this.professions = professions;
        this.feelings = feelings;
        this.playtime = playtime;
    }

    public void start() {
        stop();
        task = Bukkit.getScheduler().runTaskTimer(plugin, this::tick, 60L, 20L);
    }

    public void stop() {
        if (task != null) {
            task.cancel();
            task = null;
        }
        memory.clear();
    }

    private void tick() {
        long now = System.currentTimeMillis();
        for (Player player : Bukkit.getOnlinePlayers()) {
            CompanionData data = manager.data(player);
            if (!data.active() || data.disabled() || manager.companion(player) == null) {
                memory.remove(player.getUniqueId());
                continue;
            }
            try {
                think(player, data, now);
            } catch (RuntimeException exception) {
                // One bad player must never take the scheduler down for everybody else.
                plugin.getLogger().warning("Pip brain tick failed for " + player.getName() + ": "
                        + exception);
            }
        }
        memory.keySet().removeIf(id -> Bukkit.getPlayer(id) == null);
    }

    private void think(Player player, CompanionData data, long now) {
        Memory state = memory.computeIfAbsent(player.getUniqueId(), id -> new Memory(now));
        double elapsed = Math.max(0.001D, (now - state.lastSampleMillis) / 1000.0D);
        if (now - state.lastSampleMillis < TICK_MILLIS) {
            return;
        }
        state.lastSampleMillis = now;
        state.features.tick();

        // Advance the active-playtime counter. This was never called from anywhere, so every
        // player's total stayed at zero, the milestone engine kept returning STRANGER, and Pip's
        // tone never changed no matter how long anyone played. The tracker already handles deep
        // AFK by pausing itself, so a plain per-second tick is correct here.
        playtime.tick(player);

        UUID id = player.getUniqueId();
        PipFeelingTracker.FeelingState feeling = feelings.get(id);
        PipFeelingTracker.Snapshot snapshot = new PipFeelingTracker.Snapshot(
                feeling.trust(), feeling.affection(), feeling.respect(),
                vitality.staminaPercent(player), vitality.plagueStage(player));
        double hours = playtime.getActiveHours(id);
        String job = professions.activeJob(player);

        state.updateIdle(player.getLocation(), now);
        WorldSensor sensor = WorldSensor.sample(player, state.lastHealth, state.lastStamina,
                elapsed, snapshot, hours, state.daysSinceFriend,
                professions.transactionCount(player), state.idleSeconds);
        // Track how long the owner has been without company. This was previously hardcoded
        // to zero, which made the model's "missing friend" action unreachable in real play.
        if (sensor.friendNearby()) {
            state.daysSinceFriend = 0.0D;
        } else {
            state.daysSinceFriend = Math.min(30.0D, state.daysSinceFriend + elapsed / 86_400.0D);
        }
        state.lastHealth = sensor.health();
        state.lastStamina = sensor.stamina();
        // Cached for the animation layer, which runs on the faster movement tick and must not
        // re-sample the world.
        state.lastHostiles = sensor.hostiles();
        state.lastLight = sensor.light();
        state.hasFeelings = true;

        float[] input = state.features.build(sensor, job != null);
        PipDecisionEngine.Decision decision = decisions.decide(player, sensor, input);
        if (decision == null) {
            return;
        }

        boolean urgent = !decision.action().isSpeechOnly();
        long cooldown = urgent ? URGENT_COOLDOWN_MILLIS : SPEECH_COOLDOWN_MILLIS;
        if (!urgent && now < state.nextSpeechMillis) {
            return;
        }
        if (urgent && now < state.nextUrgentMillis) {
            return;
        }
        if (urgent) {
            state.nextUrgentMillis = now + cooldown;
            state.nextSpeechMillis = now + cooldown;
        } else {
            state.nextSpeechMillis = now + cooldown;
        }

        state.features.record(decision.action());
        state.lastDecision = decision.action() + " (" + decision.reason() + ")";
        // Urgent body language holds for a few seconds, then Pip relaxes back to its stance.
        // Without a hold window, one bleed at hour two leaves Pip permanently in alert pose.
        manager.setIntent(player, intentFor(decision.action(), sensor),
                intentHoldMillis(decision.action()));
        plugin.getLogger().fine("Pip [" + player.getName() + "] " + state.lastDecision);
    }

    private long intentHoldMillis(PipAction action) {
        return switch (action) {
            case HEAL_URGENT, CURE_PLAGUE, COMBAT_SUPPORT, TACTICAL_RETREAT -> 6_000L;
            case WARN_FALL, WARN_DROWNING, WARN_EXHAUSTION -> 4_000L;
            case SILENT, IDLE_CHATTER -> 0L;
            default -> 2_500L;
        };
    }

    /**
     * Translates a decision into body language.
     *
     * <p>Motion is the half of a companion's personality that a player notices first. A Pip
     * that announces "you are bleeding out" while gliding serenely in formation reads as
     * broken, so every urgent decision also changes how Pip flies.
     */
    private PipFlightController.Intent intentFor(PipAction action, WorldSensor sensor) {
        return switch (action) {
            case HEAL_URGENT, CURE_PLAGUE -> PipFlightController.Intent.ALERT;
            case REFUSE_HEAL -> PipFlightController.Intent.RETREAT;
            case COMBAT_SUPPORT -> PipFlightController.Intent.PROTECT;
            case TACTICAL_RETREAT, WARN_FALL, WARN_DROWNING -> PipFlightController.Intent.RETREAT;
            case FETCH_ITEM -> PipFlightController.Intent.WANDER;
            case SOULBOND_ACKNOWLEDGE, SOCIAL_GREET, IDLE_CHATTER -> PipFlightController.Intent.PLAY;
            case SILENT -> sensor.trust() < 30
                    ? PipFlightController.Intent.DEJECTED
                    : PipFlightController.Intent.ORBIT;
            default -> PipFlightController.Intent.ORBIT;
        };
    }

    /**
     * Current drive values in the order the speech policy was trained on: attachment,
     * protectiveness, vigilance, irritation, attention_hunger, confidence, curiosity,
     * fatigue, patience, sanity.
     *
     * <p>Derived from the same feelings the brain uses, so the body can never disagree with the
     * voice. Returns {@code null} for a player the scheduler has not seen yet.
     */
    /**
     * The drive vector as the speech model expects it (float, 10 values).
     *
     * <p>Kept as a separate accessor rather than changing {@link #driveSnapshot} so the animation
     * layer keeps reading the eight values it was written for.
     */
    public float[] driveVector(Player player) {
        double[] snapshot = driveSnapshot(player);
        if (snapshot == null) {
            return null;
        }
        float[] vector = new float[snapshot.length];
        for (int i = 0; i < snapshot.length; i++) {
            vector[i] = (float) snapshot[i];
        }
        return vector;
    }

    public double[] driveSnapshot(Player player) {
        Memory state = memory.get(player.getUniqueId());
        if (state == null || !state.hasFeelings) {
            return null;
        }
        PipFeelingTracker.FeelingState feeling = feelings.get(player.getUniqueId());
        double trust = feeling.trust() / 100.0D;
        double affection = feeling.affection() / 100.0D;
        double respect = feeling.respect() / 100.0D;
        double stamina = vitality.staminaPercent(player);
        double health = player.getMaxHealth() <= 0 ? 1.0D
                : Math.min(1.0D, player.getHealth() / player.getMaxHealth());
        double hours = playtime.getActiveHours(player.getUniqueId());

        double attachment = clamp01(affection * 0.7D + trust * 0.3D);
        double protectiveness = clamp01((1.0D - health) * 1.4D + state.lastHostiles * 0.08D);
        double vigilance = clamp01(state.lastHostiles * 0.12D + (1.0D - state.lastLight) * 0.5D);
        double irritation = clamp01((1.0D - trust) * 0.8D + (1.0D - stamina) * 0.3D);
        double attention = clamp01(state.idleSeconds / 90.0D);
        double confidence = clamp01(respect * 0.6D + trust * 0.4D);
        double curiosity = clamp01(0.4D + (hours < 2.0D ? 0.3D : 0.0D));
        double fatigue = clamp01(hours / 6.0D * 0.5D + (1.0D - stamina) * 0.5D);
        // The speech policy was trained on all ten drives, including the two slow ones the
        // animation layer never needed. Patience sags when she is irritated and rises with
        // trust; sanity is composure under pain, fatigue and friction.
        double patience = clamp01(0.55D + trust * 0.25D - irritation * 0.45D
                + (1.0D - fatigue) * 0.10D);
        double sanity = clamp01(0.85D - irritation * 0.45D - (1.0D - health) * 0.25D
                - (1.0D - stamina) * 0.15D);
        return new double[]{attachment, protectiveness, vigilance, irritation,
                attention, confidence, curiosity, fatigue, patience, sanity};
    }

    private static double clamp01(double value) {
        return Math.max(0.0D, Math.min(1.0D, value));
    }

    /** What Pip decided most recently - used by {@code /pip why}. */
    public String lastDecision(Player player) {
        Memory state = memory.get(player.getUniqueId());
        return state == null ? "Pip has not thought about you yet." : state.lastDecision;
    }

    public boolean brainHealthy() {
        return brain != null && brain.healthy();
    }

    public String brainStatus() {
        if (brain == null) {
            return "not initialised";
        }
        return brain.healthy()
                ? "world model online (" + brain.inputSize() + " inputs, " + brain.outputSize() + " actions)"
                : "world model offline: " + brain.failureReason();
    }

    private static final class Memory {
        private final PipWorldFeatures features = new PipWorldFeatures();
        private long lastSampleMillis;
        private double lastHealth = Double.NaN;
        private double lastStamina = Double.NaN;
        private double daysSinceFriend = 0.0D;
        private double idleSeconds;
        private org.bukkit.Location lastLocation;
        private long nextUrgentMillis;
        private long nextSpeechMillis;
        private String lastDecision = "idle";
        private boolean hasFeelings;
        private int lastHostiles;
        private double lastLight = 1.0D;

        private Memory(long now) {
            this.lastSampleMillis = now;
        }

        /** Counts how long the owner has been standing still; resets the moment they move. */
        private void updateIdle(org.bukkit.Location now, long nowMillis) {
            if (lastLocation != null && lastLocation.getWorld() != null
                    && lastLocation.getWorld().equals(now.getWorld())
                    && lastLocation.getYaw() == now.getYaw()
                    && lastLocation.getPitch() == now.getPitch()
                    && lastLocation.distanceSquared(now) < 0.0025D) {
                idleSeconds += 1.0D;
            } else {
                idleSeconds = 0.0D;
            }
            lastLocation = now.clone();
        }
    }
}
