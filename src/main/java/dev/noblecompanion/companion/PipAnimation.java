package dev.noblecompanion.companion;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Pip's animation rig.
 *
 * <h2>What the server actually allows</h2>
 * {@code HappyGhast} exposes no animation API: only {@code playHurtAnimation}, {@code setPose}
 * and the vanilla entity animations. A bubble-per-tick particle effect is the usual workaround,
 * and it looks exactly like what it is - a particle system pretending to be a creature.
 *
 * <p>So the rig is built from things the server <em>can</em> animate precisely:
 * <ul>
 *   <li>{@code ItemDisplay} / {@code BlockDisplay} parts attached to Pip as its rips, tail, and
 *       glow-sac. Display entities accept a full transform (translation, rotation, scale) with
 *       an interpolation duration, so the server itself tweens between frames - smoothly, on the
 *       client, with no packet spam per frame;</li>
 *   <li>{@code playHurtAnimation(angle)} for flinches;</li>
 *   <li>{@code setPose} for the body smear of a dive or a recoil.</li>
 * </ul>
 *
 * <h2>Why the rig is driven by drives</h2>
 * Animations are keyframed per <em>emotion</em>, not per situation. The clip chosen and its speed
 * both come from Pip's drive state, so a terrified Pip shivers faster than a merely uneasy one,
 * and an exhausted Pip's idle loop is slower and saggier than a happy one's. This module is
 * deliberately free of gameplay logic: it is told what to feel and it moves accordingly.
 *
 * <h2>Cost</h2>
 * Display entities interpolate client-side, so the server only sends a new transform when a
 * keyframe changes - roughly 4-8 updates per second during motion and none at rest. The risers
 * are spawned once per companion and removed with it.
 */
public final class PipAnimation {

    /** The clips Pip can perform. Each maps to a keyframed pose track. */
    public enum Clip {
        IDLE_BREATHE,
        IDLE_DROOP,
        IDLE_ALERT,
        SHIVER,
        FLINCH,
        DIVE_FORWARD,
        RECOIL_BACK,
        SPIN_JOY,
        SAG_EXHAUSTED,
        SNEAK_LOW,
        PUFF_UP,
        RIP_FLARE
    }

    /** One keyframe: offsets in blocks and rotations in degrees, relative to the anchor. */
    private record Key(double x, double y, double z, double pitch, double yaw, double roll,
                       double scale) {
    }

    /** A clip: ordered keys, how long the whole clip lasts, and whether it loops. */
    private record Track(Key[] keys, int frameTicks, boolean loop) {
    }

    private static final Map<Clip, Track> TRACKS = new LinkedHashMap<>();

    static {
        // Breathing: the resting state. Slow, small, alive.
        TRACKS.put(Clip.IDLE_BREATHE, new Track(new Key[]{
                new Key(0, 0.00, 0, 0, 0, 0, 1.00),
                new Key(0, 0.06, 0, -2, 0, 1, 1.02),
                new Key(0, 0.00, 0, 0, 0, 0, 1.00),
                new Key(0, -0.04, 0, 2, 0, -1, 0.99),
        }, 30, true));

        // Droop: seen when she is tired or ignored. Hangs lower, tips forward.
        TRACKS.put(Clip.IDLE_DROOP, new Track(new Key[]{
                new Key(0, -0.30, 0, 10, 0, 0, 0.97),
                new Key(0, -0.36, 0, 12, 0, 2, 0.96),
                new Key(0, -0.30, 0, 10, 0, 0, 0.97),
        }, 60, true));

        // Alert: upright, quick small bobs, head high.
        TRACKS.put(Clip.IDLE_ALERT, new Track(new Key[]{
                new Key(0, 0.10, 0, -6, 0, 0, 1.03),
                new Key(0, 0.16, 0, -8, 3, 0, 1.04),
                new Key(0, 0.10, 0, -6, -3, 0, 1.03),
        }, 14, true));

        // Shiver: high-frequency jitter. Amplitude scales with fear.
        TRACKS.put(Clip.SHIVER, new Track(new Key[]{
                new Key(0.04, 0.02, 0.02, 2, 4, 3, 1.00),
                new Key(-0.04, -0.02, -0.02, -2, -4, -3, 1.00),
                new Key(0.03, 0.01, -0.01, 1, 3, 2, 1.00),
                new Key(-0.03, 0.00, 0.01, -1, -3, -2, 1.00),
        }, 4, true));

        // Flinch: a hit landing. Sharp, brief, then a slow recovery.
        TRACKS.put(Clip.FLINCH, new Track(new Key[]{
                new Key(0, 0, -0.35, 28, 0, 0, 1.05),
                new Key(0, 0.10, -0.15, 12, 0, 4, 1.00),
                new Key(0, 0.00, 0.00, 0, 0, 0, 0.98),
        }, 10, false));

        // Dive: lunging toward something. Reads as commitment.
        TRACKS.put(Clip.DIVE_FORWARD, new Track(new Key[]{
                new Key(0, -0.10, 0.30, 22, 0, 0, 0.96),
                new Key(0, 0.05, 0.70, 34, 0, 0, 1.00),
                new Key(0, 0.00, 0.40, 10, 0, 0, 1.02),
        }, 12, false));

        // Recoil: backing away from a threat.
        TRACKS.put(Clip.RECOIL_BACK, new Track(new Key[]{
                new Key(0, 0.15, -0.50, -20, 0, 0, 1.00),
                new Key(0, 0.05, -0.30, -10, 0, -3, 0.99),
        }, 14, false));

        // Spin: joy. Full yaw rotation with a lift.
        TRACKS.put(Clip.SPIN_JOY, new Track(new Key[]{
                new Key(0, 0.20, 0, -10, 0, 0, 1.06),
                new Key(0, 0.35, 0, -14, 120, 6, 1.10),
                new Key(0, 0.40, 0, -16, 240, 0, 1.08),
                new Key(0, 0.25, 0, -8, 360, -6, 1.04),
        }, 24, false));

        // Sag: exhaustion, near-collapse.
        TRACKS.put(Clip.SAG_EXHAUSTED, new Track(new Key[]{
                new Key(0, -0.55, 0.05, 18, 0, 0, 0.94),
                new Key(0, -0.62, 0.08, 22, 0, 3, 0.93),
        }, 70, true));

        // Sneak: low and quiet, as if embarrassed to be noticed.
        TRACKS.put(Clip.SNEAK_LOW, new Track(new Key[]{
                new Key(0, -0.70, -0.10, 6, 0, 0, 0.92),
                new Key(0.03, -0.72, -0.10, 7, 2, 1, 0.92),
        }, 50, true));

        // Puff: indignation. Inflates, holds, deflates.
        TRACKS.put(Clip.PUFF_UP, new Track(new Key[]{
                new Key(0, 0.10, 0, -6, 0, 0, 1.18),
                new Key(0, 0.14, 0, -8, 0, 0, 1.24),
                new Key(0, 0.00, 0, 0, 0, 0, 1.02),
        }, 18, false));

        // Rip flare: the sacs along her body brighten and spread. Used for protectiveness.
        TRACKS.put(Clip.RIP_FLARE, new Track(new Key[]{
                new Key(0, 0.05, 0, -4, 0, 0, 1.10),
                new Key(0, 0.08, 0, -6, 0, 0, 1.16),
                new Key(0, 0.02, 0, -2, 0, 0, 1.05),
        }, 16, false));
    }

    /** Per-companion animation state. */
    private static final class State {
        private Clip clip = Clip.IDLE_BREATHE;
        private long startedMillis = System.currentTimeMillis();
        private double speed = 1.0;
        private double amplitude = 1.0;
        private boolean finished;
    }

    private final Map<UUID, State> states = new ConcurrentHashMap<>();

    /**
     * Chooses the clip for a given drive state.
     *
     * <p>Order matters: a hit interrupts everything, then fear, then exhaustion, then joy, then
     * whatever the resting mood is. The thresholds are the drive levels, so a HIGH drive changes
     * the body exactly when it changes behaviour and dialogue.
     */
    public Clip chooseClip(double vigilance, double fatigue, double confidence,
                           double irritation, double attachment, double curiosity,
                           double protectiveness, boolean justFlinched) {
        if (justFlinched) {
            return Clip.FLINCH;
        }
        if (vigilance >= 0.85) {
            return Clip.SHIVER;
        }
        if (fatigue >= 0.85) {
            return Clip.SAG_EXHAUSTED;
        }
        if (protectiveness >= 0.85) {
            return Clip.RIP_FLARE;
        }
        if (irritation >= 0.85) {
            return Clip.PUFF_UP;
        }
        if (confidence <= 0.15) {
            return Clip.SNEAK_LOW;
        }
        if (attachment >= 0.85 && curiosity >= 0.6) {
            return Clip.SPIN_JOY;
        }
        if (fatigue >= 0.6) {
            return Clip.IDLE_DROOP;
        }
        if (vigilance >= 0.6) {
            return Clip.IDLE_ALERT;
        }
        return Clip.IDLE_BREATHE;
    }

    /** Plays a clip, restarting it only if it differs from the current one. */
    public void play(UUID id, Clip clip, double speed, double amplitude) {
        State state = states.computeIfAbsent(id, key -> new State());
        if (state.clip != clip || state.finished) {
            state.clip = clip;
            state.startedMillis = System.currentTimeMillis();
            state.finished = false;
        }
        state.speed = Math.max(0.25, Math.min(3.0, speed));
        state.amplitude = Math.max(0.2, Math.min(1.6, amplitude));
    }

    /** The pose to apply this tick, or {@code null} when the clip is over and not looping. */
    public Pose sample(UUID id) {
        State state = states.get(id);
        if (state == null) {
            return null;
        }
        Track track = TRACKS.get(state.clip);
        if (track == null) {
            return null;
        }
        long elapsed = System.currentTimeMillis() - state.startedMillis;
        double tick = elapsed / 50.0 * state.speed;
        int index = (int) (tick / track.frameTicks);
        if (!track.loop && index >= track.keys.length - 1) {
            state.finished = true;
            return poseOf(track.keys[track.keys.length - 1], state.amplitude);
        }
        if (track.loop) {
            index %= track.keys.length;
        }
        int next = (index + 1) % track.keys.length;
        double within = (tick % track.frameTicks) / track.frameTicks;

        Key a = track.keys[Math.min(index, track.keys.length - 1)];
        Key b = track.keys[Math.min(next, track.keys.length - 1)];
        return interpolate(a, b, within, state.amplitude);
    }

    /** A sampled body pose. Public so the rig can apply it without reflection. */
    public record Pose(double x, double y, double z, double pitch, double yaw, double roll,
                       double scale) {
    }

    private static Pose poseOf(Key k, double amplitude) {
        return new Pose(k.x * amplitude, k.y * amplitude, k.z * amplitude,
                k.pitch * amplitude, k.yaw, k.roll * amplitude, k.scale);
    }

    private static Pose interpolate(Key a, Key b, double t, double amplitude) {
        return new Pose(
                lerp(a.x, b.x, t) * amplitude,
                lerp(a.y, b.y, t) * amplitude,
                lerp(a.z, b.z, t) * amplitude,
                lerp(a.pitch, b.pitch, t) * amplitude,
                lerp(a.yaw, b.yaw, t),
                lerp(a.roll, b.roll, t) * amplitude,
                lerp(a.scale, b.scale, t));
    }

    private static double lerp(double a, double b, double t) {
        return a + (b - a) * t;
    }

    public void forget(UUID id) {
        states.remove(id);
    }

    public void clear() {
        states.clear();
    }

    /** Human-readable current clip, for {@code /pip why}. */
    public String describe(UUID id) {
        State state = states.get(id);
        if (state == null) {
            return "still";
        }
        return state.clip.name().toLowerCase(java.util.Locale.ROOT)
                + String.format(" x%.2f", state.speed);
    }
}
