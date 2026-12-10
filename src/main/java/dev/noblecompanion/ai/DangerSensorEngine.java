package dev.noblecompanion.ai;

public final class DangerSensorEngine {

    public enum DangerLevel {
        LOW,
        MEDIUM,
        HIGH,
        CRITICAL
    }

    public static DangerLevel evaluate(int nearbyMobs, int healthPercent, boolean attacking, boolean atRisk) {
        if (healthPercent <= 15 && nearbyMobs >= 3 && attacking) {
            return DangerLevel.CRITICAL;
        }
        if (healthPercent <= 30 && nearbyMobs >= 3) {
            return DangerLevel.HIGH;
        }
        if (nearbyMobs >= 3 || atRisk) {
            return DangerLevel.MEDIUM;
        }
        return DangerLevel.LOW;
    }
}
