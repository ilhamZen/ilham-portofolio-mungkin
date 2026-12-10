package dev.noblecompanion.ai;

import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Parses the inline emotion marker out of a generated line and decides what her body does.
 *
 * <p>The model writes lines like {@code **shy** ...Don't look at me.} The marker is for the
 * runtime, not the player: {@link #strip} removes it before chat, and {@link #actionFor} turns it
 * into a motion command. That keeps the words natural while making her body agree with them.
 *
 * <h3>The emotions, and why the set is narrow</h3>
 * Every emotion here is a *tsundere* beat - prickly on the surface, warm underneath. There is no
 * disgust, contempt or cruelty in the set: those read as abuse rather than affection, and a
 * companion who makes a player feel bad is a companion people mute. What remains is the vocabulary
 * of somebody who cares and is embarrassed about it: shy, flustered, huffy, sulking, indignant,
 * fond, proud, gleeful, worried, alarmed, fearful, exhausted, wistful, lonely, annoyed.
 */
public final class PipEmotionTag {

    private static final Pattern MARKER = Pattern.compile("^\\s*\\*\\*([a-z_]+)\\*\\*\\s*", Pattern.CASE_INSENSITIVE);

    /** A body instruction the flight controller and rig can execute. */
    public record Motion(String name, String description, double lift, double yawOffset,
                         double yawSpeed, double scale, double speed, int durationTicks,
                         String particle) {
    }

    private static final Map<String, Motion> ACTIONS = Map.ofEntries(
            Map.entry("turn_away", new Motion("turn_away",
                    "turns her back and holds it", 0.10, 150.0, 0.0, 1.0, 0.6, 40, "NONE")),
            Map.entry("puff_chest", new Motion("puff_chest",
                    "inflates and lifts, showing off", 0.35, 0.0, 0.0, 1.25, 0.5, 35,
                    "HAPPY_VILLAGER")),
            Map.entry("spin", new Motion("spin",
                    "a full delighted turn", 0.45, 0.0, 24.0, 1.10, 0.7, 48, "FIREWORK")),
            Map.entry("hover_close", new Motion("hover_close",
                    "moves in until almost touching", 1.10, 0.0, 0.0, 1.0, 1.0, 60, "HEART")),
            Map.entry("hover_low", new Motion("hover_low",
                    "sinks below eye level", -0.40, 0.0, 0.0, 0.96, 0.5, 80, "ASH")),
            Map.entry("dive", new Motion("dive",
                    "drops toward the owner fast", -0.60, 0.0, 0.0, 1.0, 1.6, 16, "CRIT")),
            Map.entry("shiver", new Motion("shiver",
                    "rapid small tremor", 0.0, 0.0, 0.0, 1.0, 1.4, 30, "SMOKE")),
            Map.entry("sag", new Motion("sag",
                    "drops and tilts forward", -0.70, 0.0, 0.0, 0.94, 0.3, 90, "ASH")),
            Map.entry("orbit_slow", new Motion("orbit_slow",
                    "circles the owner once", 0.20, 0.0, 3.0, 1.0, 0.4, 100, "END_ROD")),
            Map.entry("drift_slow", new Motion("drift_slow",
                    "drifts sideways, looking at nothing", 0.0, 40.0, 2.0, 1.0, 0.35, 120,
                    "CHERRY_LEAVES")),
            Map.entry("bob_sharp", new Motion("bob_sharp",
                    "two sharp vertical jerks", 0.22, 0.0, 0.0, 1.0, 0.8, 18, "ANGRY_VILLAGER")),
            Map.entry("flit", new Motion("flit",
                    "quick darts left and right", 0.15, 0.0, 0.0, 1.0, 1.4, 24, "NOTE")));

    /** Emotion -> body action. Mirrors {@code pip_emotions.py}. */
    private static final Map<String, String> EMOTION_ACTION = Map.ofEntries(
            Map.entry("shy", "turn_away"),
            Map.entry("flustered", "flit"),
            Map.entry("fond", "orbit_slow"),
            Map.entry("proud", "puff_chest"),
            Map.entry("gleeful", "spin"),
            Map.entry("annoyed", "turn_away"),
            Map.entry("huffy", "puff_chest"),
            Map.entry("sulking", "hover_low"),
            Map.entry("indignant", "bob_sharp"),
            Map.entry("worried", "hover_close"),
            Map.entry("alarmed", "dive"),
            Map.entry("fearful", "shiver"),
            Map.entry("exhausted", "sag"),
            Map.entry("wistful", "drift_slow"),
            Map.entry("lonely", "hover_low"));

    private PipEmotionTag() {
    }

    /** The emotion named in the marker, or null when there is none. */
    public static String emotionOf(String line) {
        if (line == null) {
            return null;
        }
        Matcher matcher = MARKER.matcher(line);
        if (matcher.find()) {
            String name = matcher.group(1).toLowerCase(java.util.Locale.ROOT);
            return EMOTION_ACTION.containsKey(name) ? name : null;
        }
        return null;
    }

    /** The line without its marker, ready to show a player. */
    public static String strip(String line) {
        if (line == null) {
            return "";
        }
        return MARKER.matcher(line).replaceFirst("").trim();
    }

    /** The body motion for the emotion in this line, or null when there is none. */
    public static Motion actionFor(String line) {
        String emotion = emotionOf(line);
        if (emotion == null) {
            return null;
        }
        return ACTIONS.get(EMOTION_ACTION.get(emotion));
    }

    public static Motion action(String name) {
        return ACTIONS.get(name);
    }

    public static int emotionCount() {
        return EMOTION_ACTION.size();
    }
}
