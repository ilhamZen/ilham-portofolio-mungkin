package dev.noblecompanion.ai;

public final class MilestoneEvolutionEngine {

    public enum MilestoneTier {
        STRANGER("Stranger", 0.0D, 1.0D),
        ACQUAINTANCE("Acquaintance", 1.0D, 5.0D),
        COMPANION("Companion", 5.0D, 20.0D),
        PARTNER("Partner", 20.0D, 50.0D),
        BONDED("Bonded", 50.0D, 100.0D),
        SOULBOUND("Soulbound", 100.0D, Double.MAX_VALUE);

        private final String label;
        private final double minHours;
        private final double maxHours;

        MilestoneTier(String label, double minHours, double maxHours) {
            this.label = label;
            this.minHours = minHours;
            this.maxHours = maxHours;
        }

        public String label() {
            return label;
        }

        public double minHours() {
            return minHours;
        }

        public double maxHours() {
            return maxHours;
        }
    }

    public MilestoneTier tierForHours(double activeHours) {
        for (MilestoneTier tier : MilestoneTier.values()) {
            if (activeHours >= tier.minHours && activeHours < tier.maxHours) {
                return tier;
            }
        }
        return MilestoneTier.SOULBOUND;
    }

    public String afkLine(double activeHours) {
        return switch (tierForHours(activeHours)) {
            case STRANGER -> "Whatever, I'll be here.";
            case ACQUAINTANCE -> "Brain give out?";
            case COMPANION -> "Thought you died... NOT!";
            case PARTNER -> "Guarding you.";
            case BONDED -> "Miss the noise... NOT!";
            case SOULBOUND -> "Thank you... now shut up.";
        };
    }

    public String boostSummary(double activeHours) {
        return switch (tierForHours(activeHours)) {
            case STRANGER -> "drop item only";
            case ACQUAINTANCE -> "weak regen";
            case COMPANION -> "moderate regen + plague cleanse";
            case PARTNER -> "auto-heal 30% + full stamina + absorption";
            case BONDED -> "auto-revive once/day + full restore";
            case SOULBOUND -> "intervene in PvP + freeze attacker";
        };
    }
}
