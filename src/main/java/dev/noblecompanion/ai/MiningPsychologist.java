package dev.noblecompanion.ai;

import java.util.Locale;

import dev.noblecompanion.ai.MilestoneEvolutionEngine.MilestoneTier;

public final class MiningPsychologist {

    public enum MiningTechnique {
        STRAIGHT_DOWN,
        STRIP_MINING,
        STAIRCASE,
        QUARRY,
        BRANCH
    }

    public enum YLevelBracket {
        HIGH,
        MID,
        DEEP,
        BEDROCK
    }

    public record MiningObservation(MiningTechnique technique, YLevelBracket bracket, String line) {
    }

    public MiningTechnique classify(double pitch, double deltaY, double xDelta, double zDelta, int yLevel) {
        boolean straightDown = pitch > 80.0D && deltaY < -0.4D && yLevel < 64;
        boolean stripMining = Math.abs(deltaY) < 0.5D && (Math.abs(xDelta) > 3.0D || Math.abs(zDelta) > 3.0D);
        boolean staircase = deltaY <= -1.0D && deltaY >= -3.0D && (Math.abs(xDelta) > 0.3D || Math.abs(zDelta) > 0.3D);
        boolean quarry = Math.abs(xDelta) > 2.0D && Math.abs(zDelta) > 2.0D && Math.abs(deltaY) < 0.5D;
        boolean branch = (Math.abs(xDelta) > 0.5D && Math.abs(zDelta) > 0.5D) && yLevel < 60;

        if (straightDown) {
            return MiningTechnique.STRAIGHT_DOWN;
        }
        if (stripMining) {
            return MiningTechnique.STRIP_MINING;
        }
        if (staircase) {
            return MiningTechnique.STAIRCASE;
        }
        if (quarry) {
            return MiningTechnique.QUARRY;
        }
        if (branch) {
            return MiningTechnique.BRANCH;
        }
        return MiningTechnique.STRIP_MINING;
    }

    public YLevelBracket bracketForY(int yLevel) {
        if (yLevel > 60) {
            return YLevelBracket.HIGH;
        }
        if (yLevel >= 0) {
            return YLevelBracket.MID;
        }
        if (yLevel >= -64) {
            return YLevelBracket.DEEP;
        }
        return YLevelBracket.BEDROCK;
    }

    public String lineFor(MiningTechnique technique, YLevelBracket bracket, int trust, MilestoneTier tier) {
        String quiet = switch (technique) {
            case STRAIGHT_DOWN -> "No wonder you are digging like a goblin.";
            case STRIP_MINING -> "That is a proper line, even if it is a bit dull.";
            case STAIRCASE -> "You are making a staircase out of poor decisions.";
            case QUARRY -> "At least you are mining like a person with a plan.";
            case BRANCH -> "You branched too far. The cave has opinions.";
        };

        String depthComment = switch (bracket) {
            case HIGH -> "Only coal and disappointment up here.";
            case MID -> "No diamond here, dummy.";
            case DEEP -> "Right depth, watch the lava.";
            case BEDROCK -> "Bedrock, turn around.";
        };

        String trustTone = trust > 60 ? "You are doing well, keep it up." : "Try not to fall into a pit again.";
        return quiet + " " + depthComment + " " + trustTone + " [" + tier.label() + "]";
    }

    public String classifyAndDescribe(double pitch, double deltaY, double xDelta, double zDelta, int yLevel, int trust, MilestoneTier tier) {
        MiningTechnique technique = classify(pitch, deltaY, xDelta, zDelta, yLevel);
        YLevelBracket bracket = bracketForY(yLevel);
        return lineFor(technique, bracket, trust, tier).toLowerCase(Locale.ROOT);
    }

    /**
     * The Y=19 straight-down rule, played instead of the model.
     *
     * <p>Y=19 is the single most recognisable bad decision a Minecraft player makes: it is the
     * layer where diamond ore first appears *below*, so digging straight down there is both
     * wasteful and how players find lava. The model was asked about it and produced
     * "You can see that the darkness is underground" - grammatical, informative about nothing.
     *
     * <p>This is not a workaround for weak training; it is the one case where a fixed line is the
     * correct design. Recognising a specific, common mistake and naming it is what a companion
     * is for, and no 135M model will reliably beat a rule that fires exactly here.
     *
     * @return her line, or null when this is not the Y=19 straight-down case
     */
    public String straightDownAtY19(MiningTechnique technique, int yLevel) {
        if (technique != MiningTechnique.STRAIGHT_DOWN || yLevel != 19) {
            return null;
        }
        return Y19_LINES[(int) (Math.random() * Y19_LINES.length)];
    }

    /** Fixed pool for the Y=19 straight-down case. Tsundere: mock the choice, not the person. */
    private static final String[] Y19_LINES = {
            "Y19 straight down? Coal only, dummy.",
            "Diamond starts below that, idiot. Dig down further.",
            "Wasting a pickaxe at Y19. Bold. Also pointless.",
            "Y19? That is coal country. Go deeper.",
            "Straight down at Y19. Sure. What could go wrong, lava.",
            "Nothing here but coal and your bad plans.",
    };
}
