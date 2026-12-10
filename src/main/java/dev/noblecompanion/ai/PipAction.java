package dev.noblecompanion.ai;

/**
 * Actions Pip's world policy can produce.
 *
 * <p>The ordinal order is the model's output order and MUST match {@code ACTIONS} in
 * {@code ml/pip_world_sim.py}. Changing the order without retraining silently maps every
 * prediction to the wrong behaviour, so {@link PipBrainInference} verifies the label list
 * that the model carries in its own metadata before it will load.
 */
public enum PipAction {
    HEAL_URGENT("dialogue_pool_emergency_care", "drop food and grant saturation"),
    REFUSE_HEAL("dialogue_pool_hard_insult_refuse", "refuse help, insult the player"),
    WARN_EXHAUSTION("dialogue_pool_worried_stamina", "stop sprinting, restore stamina"),
    CURE_PLAGUE("dialogue_pool_relectant_help_plague", "drop a herbal tonic, cure one plague stage"),
    COMBAT_SUPPORT(null, "strength + speed for a winnable fight"),
    TACTICAL_RETREAT(null, "slowness resistance + cover advice when the fight is lost"),
    LIGHT_UP(null, "night vision in dark places"),
    FETCH_ITEM(null, "collect loose drops"),
    WARN_FALL(null, "slow falling warning"),
    WARN_DROWNING(null, "water breathing warning"),
    COMMENT_MINING("dialogue_pool_mining_specific", "critique the mining technique"),
    COMMENT_GLOUTONY("dialogue_pool_annoyed_transaction", "mock the spending burst"),
    STEAL_COIN_TAX("dialogue_pool_cynical_punishment", "take a coin tax"),
    SOCIAL_GREET("dialogue_pool_proud_social", "greet the player's friend"),
    COMMENT_MISSING_FRIEND("dialogue_pool_lonely_friend", "mention the absent friend"),
    SOULBOND_ACKNOWLEDGE("dialogue_pool_soulbond_rare", "acknowledge the bond"),
    IDLE_CHATTER("idle", "fill the silence"),
    SILENT(null, "particles only");

    private final String dialoguePool;
    private final String effect;

    PipAction(String dialoguePool, String effect) {
        this.dialoguePool = dialoguePool;
        this.effect = effect;
    }

    public String dialoguePool() {
        return dialoguePool;
    }

    public String effect() {
        return effect;
    }

    public boolean hasDialogue() {
        return dialoguePool != null;
    }

    /** True for actions that exist to talk, not to act - these never interrupt a crisis. */
    public boolean isSpeechOnly() {
        return this == IDLE_CHATTER || this == SILENT || this == SOCIAL_GREET
                || this == COMMENT_MISSING_FRIEND || this == SOULBOND_ACKNOWLEDGE
                || this == COMMENT_MINING || this == COMMENT_GLOUTONY;
    }

    public static PipAction fromIndex(int index) {
        PipAction[] values = values();
        if (index < 0 || index >= values.length) {
            return SILENT;
        }
        return values[index];
    }

    public static PipAction parse(String name) {
        if (name == null) {
            return null;
        }
        for (PipAction action : values()) {
            if (action.name().equalsIgnoreCase(name)) {
                return action;
            }
        }
        return null;
    }
}
