package dev.noblecompanion.data;

import java.util.EnumMap;
import java.util.Map;

import dev.noblecompanion.api.CompanionAbility;
import dev.noblecompanion.api.CompanionMode;
import dev.noblecompanion.util.Text;

public final class CompanionData {

    private boolean active;
    private String name;
    private CompanionMode mode;
    private boolean disabled;
    private boolean welcomed;
    private final EnumMap<CompanionAbility, Boolean> abilities = new EnumMap<>(CompanionAbility.class);

    public CompanionData(String defaultName) {
        this.active = false;
        this.name = defaultName;
        this.mode = CompanionMode.FOLLOW;
        for (CompanionAbility ability : CompanionAbility.values()) {
            abilities.put(ability, true);
        }
    }

    public boolean active() {
        return active;
    }

    public void active(boolean active) {
        this.active = active;
    }

    public String name() {
        return name;
    }

    public void name(String name) {
        this.name = name == null || name.isBlank() ? "Pip" : Text.plain(Text.mm(name)).trim();
    }

    public boolean disabled() {
        return disabled;
    }

    public void disabled(boolean disabled) {
        this.disabled = disabled;
    }

    public boolean welcomed() {
        return welcomed;
    }

    public void welcomed(boolean welcomed) {
        this.welcomed = welcomed;
    }

    public CompanionMode mode() {
        return mode;
    }

    public void mode(CompanionMode mode) {
        this.mode = mode == null ? CompanionMode.FOLLOW : mode;
    }

    public boolean ability(CompanionAbility ability) {
        return abilities.getOrDefault(ability, true);
    }

    public void ability(CompanionAbility ability, boolean enabled) {
        abilities.put(ability, enabled);
    }

    public Map<CompanionAbility, Boolean> abilities() {
        return Map.copyOf(abilities);
    }
}
