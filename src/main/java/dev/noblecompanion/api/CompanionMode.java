package dev.noblecompanion.api;

public enum CompanionMode {

    FOLLOW("Follow", "Stays close and flies to you when left behind."),
    STAY("Stay", "Holds position and waits for your return."),
    WANDER("Wander", "Drifts around you within a small radius.");

    private final String display;
    private final String description;

    CompanionMode(String display, String description) {
        this.display = display;
        this.description = description;
    }

    public String display() {
        return display;
    }

    public String description() {
        return description;
    }

    public static CompanionMode parse(String value, CompanionMode fallback) {
        if (value == null) {
            return fallback;
        }
        for (CompanionMode mode : values()) {
            if (mode.name().equalsIgnoreCase(value) || mode.display.equalsIgnoreCase(value)) {
                return mode;
            }
        }
        return fallback;
    }
}
