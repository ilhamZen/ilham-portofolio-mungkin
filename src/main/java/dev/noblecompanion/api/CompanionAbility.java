package dev.noblecompanion.api;

import java.util.Locale;

public enum CompanionAbility {

    FETCH("fetch", "Collects nearby dropped items for you."),
    LIGHT("light", "Provides light in dark places."),
    HEAL("heal", "Soothes you when your health is low."),
    ALARM("alarm", "Warns you when a hostile mob targets you."),
    SOOTHE("soothe", "Restores a little stamina through NobleVitality.");

    private final String key;
    private final String description;

    CompanionAbility(String key, String description) {
        this.key = key;
        this.description = description;
    }

    public String key() {
        return key;
    }

    public String description() {
        return description;
    }

    public static CompanionAbility parse(String value) {
        if (value == null) {
            return null;
        }
        String normalized = value.toLowerCase(Locale.ROOT);
        for (CompanionAbility ability : values()) {
            if (ability.key.equals(normalized) || ability.name().equalsIgnoreCase(value)) {
                return ability;
            }
        }
        return null;
    }
}
