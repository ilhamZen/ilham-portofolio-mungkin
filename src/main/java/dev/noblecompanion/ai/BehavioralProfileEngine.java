package dev.noblecompanion.ai;

import java.util.Locale;

public final class BehavioralProfileEngine {

    public enum FeelingLevel {
        LOW,
        MEDIUM,
        HIGH;

        public static FeelingLevel fromValue(int value) {
            if (value < 35) {
                return LOW;
            }
            if (value > 65) {
                return HIGH;
            }
            return MEDIUM;
        }
    }

    public record BehavioralProfile(
            String key,
            String particleStyle,
            String soundSignature,
            String dialogueTone,
            String actionBias
    ) {
    }

    public BehavioralProfile classify(int trust, int affection, int respect) {
        FeelingLevel trustLevel = FeelingLevel.fromValue(trust);
        FeelingLevel affectionLevel = FeelingLevel.fromValue(affection);
        FeelingLevel respectLevel = FeelingLevel.fromValue(respect);

        String key = trustLevel.name().toLowerCase(Locale.ROOT) + "_"
                + affectionLevel.name().toLowerCase(Locale.ROOT) + "_"
                + respectLevel.name().toLowerCase(Locale.ROOT);

        return switch (key) {
            case "low_low_low" -> new BehavioralProfile("low_low_low", "smoke", "dry_click", "cynical", "punishment");
            case "low_low_medium" -> new BehavioralProfile("low_low_medium", "ash", "short_huff", "mocking", "punishment");
            case "low_low_high" -> new BehavioralProfile("low_low_high", "ash", "sharp_tone", "resentful", "punishment");
            case "low_medium_low" -> new BehavioralProfile("low_medium_low", "smoke", "hallway_tap", "guarded", "punishment");
            case "low_medium_medium" -> new BehavioralProfile("low_medium_medium", "flicker", "soft_tsk", "stiff", "idle");
            case "low_medium_high" -> new BehavioralProfile("low_medium_high", "spark", "hollow_tone", "reluctant", "protective");
            case "low_high_low" -> new BehavioralProfile("low_high_low", "glow", "murmur", "distant", "social");
            case "low_high_medium" -> new BehavioralProfile("low_high_medium", "orbit", "tiny_whistle", "curious", "social");
            case "low_high_high" -> new BehavioralProfile("low_high_high", "orbit", "bright_chime", "warm", "protective");
            case "medium_low_low" -> new BehavioralProfile("medium_low_low", "smoke", "grumble", "dull", "punishment");
            case "medium_low_medium" -> new BehavioralProfile("medium_low_medium", "dust", "dry_click", "annoyed", "idle");
            case "medium_low_high" -> new BehavioralProfile("medium_low_high", "spark", "soft_click", "steady", "protective");
            case "medium_medium_low" -> new BehavioralProfile("medium_medium_low", "flicker", "muted_hum", "guarded", "idle");
            case "medium_medium_medium" -> new BehavioralProfile("medium_medium_medium", "pulse", "gentle_tone", "balanced", "social");
            case "medium_medium_high" -> new BehavioralProfile("medium_medium_high", "glow", "warm_hum", "proud", "protective");
            case "medium_high_low" -> new BehavioralProfile("medium_high_low", "orbit", "soft_tap", "observant", "social");
            case "medium_high_medium" -> new BehavioralProfile("medium_high_medium", "lilt", "light_hum", "playful", "social");
            case "medium_high_high" -> new BehavioralProfile("medium_high_high", "heart", "bright_pulse", "attached", "protective");
            case "high_low_low" -> new BehavioralProfile("high_low_low", "spark", "sharp_cackle", "strict", "punishment");
            case "high_low_medium" -> new BehavioralProfile("high_low_medium", "flare", "dry_chime", "firm", "protective");
            case "high_low_high" -> new BehavioralProfile("high_low_high", "glow", "steady_beep", "resolved", "protective");
            case "high_medium_low" -> new BehavioralProfile("high_medium_low", "pulse", "soft_tune", "considerate", "social");
            case "high_medium_medium" -> new BehavioralProfile("high_medium_medium", "orbit", "gentle_ring", "supportive", "protective");
            case "high_medium_high" -> new BehavioralProfile("high_medium_high", "heart", "warm_bloom", "devoted", "protective");
            case "high_high_low" -> new BehavioralProfile("high_high_low", "orbit", "light_hiss", "nervous", "social");
            case "high_high_medium" -> new BehavioralProfile("high_high_medium", "heart", "cheerful_buzz", "joyful", "social");
            case "high_high_high" -> new BehavioralProfile("high_high_high", "heart", "chorus_bloom", "soulful", "protective");
            default -> new BehavioralProfile("medium_medium_medium", "pulse", "gentle_tone", "balanced", "social");
        };
    }
}
