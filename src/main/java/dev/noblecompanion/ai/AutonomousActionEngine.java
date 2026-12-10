package dev.noblecompanion.ai;

import java.util.Locale;

import org.bukkit.entity.Player;

import dev.noblecompanion.ai.MilestoneEvolutionEngine.MilestoneTier;
import dev.noblecompanion.companion.PlayerContext;

public final class AutonomousActionEngine {

    public enum ActionCategory {
        PROTECTIVE,
        PUNISHMENT,
        SOCIAL,
        IDLE
    }

    public record ActionDecision(ActionCategory category, String message, double probability, String reason) {
    }

    public ActionDecision decide(Player player, MilestoneTier tier, PipFeelingTracker.FeelingState feelings,
                                PlayerContext context) {
        if (player == null || context == null) {
            return new ActionDecision(ActionCategory.IDLE, "Pip hovers nearby, unimpressed.", 0.08D, "no context");
        }

        double trust = feelings.trust();
        double affection = feelings.affection();
        double respect = feelings.respect();

        if (context.healthPercent() < 30.0D && trust > 60.0D) {
            return new ActionDecision(ActionCategory.PROTECTIVE,
                    "Pip darts in and throws a desperate little heal your way.",
                    0.80D,
                    "player is bleeding and trusted");
        }
        if (trust < 40.0D && respect < 40.0D) {
            return new ActionDecision(ActionCategory.PUNISHMENT,
                    "Pip steals a coin and mutters about your terrible spending habits.",
                    0.60D,
                    "low trust and respect");
        }
        if (affection > 60.0D && tier.ordinal() >= MilestoneTier.COMPANION.ordinal()) {
            return new ActionDecision(ActionCategory.SOCIAL,
                    "Pip leaves a tiny gift and acts like it was never their idea.",
                    0.75D,
                    "warm affection and loyal tier");
        }

        String reason = switch (tier) {
            case STRANGER -> "people are boring";
            case ACQUAINTANCE -> "your pace is tolerable";
            case COMPANION -> "you are still being watched";
            case PARTNER -> "you have a guardian";
            case BONDED -> "you are not alone";
            case SOULBOUND -> "you belong to each other";
        };

        double idleChance = 0.12D + ((trust + affection + respect) / 300.0D);
        return new ActionDecision(ActionCategory.IDLE,
                "Pip wanders off, returning with a useless trinket and a look of superiority.",
                Math.min(0.85D, idleChance),
                reason.toLowerCase(Locale.ROOT));
    }
}
