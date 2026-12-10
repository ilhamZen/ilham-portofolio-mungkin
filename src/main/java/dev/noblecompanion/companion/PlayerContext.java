package dev.noblecompanion.companion;

/** Immutable snapshot of the owner's situation, refreshed once per second. */
public record PlayerContext(
        double healthPercent,
        double staminaPercent,
        int plagueStage,
        int nearbyHostiles,
        int nearbyPlayers,
        String activeJob,
        boolean sprinting,
        boolean blocking,
        boolean inventoryFull,
        boolean purseFull,
        // AI brain features (20 total for ONNX model input)
        int trust,
        int affection,
        int respect,
        int yLevel,
        double activeHours,
        boolean friendNearby,
        double daysSinceFriend,
        int transactionCount,
        int milestoneTier,
        boolean moodContent,
        boolean moodAnnoyed,
        boolean moodWorried,
        boolean moodProud,
        boolean moodLonely,
        boolean moodPlayful
) {
}
