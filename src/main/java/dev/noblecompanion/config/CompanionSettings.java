package dev.noblecompanion.config;

import java.util.HashSet;
import java.util.Locale;
import java.util.Set;

import org.bukkit.configuration.file.FileConfiguration;

import dev.noblecompanion.NobleCompanion;

public final class CompanionSettings {

    private final NobleCompanion plugin;
    private FileConfiguration config;

    public CompanionSettings(NobleCompanion plugin) {
        this.plugin = plugin;
        reload();
    }

    public void reload() {
        plugin.reloadConfig();
        this.config = plugin.getConfig();
    }

    public boolean enabled() {
        return config.getBoolean("companion.enabled", true);
    }

    public String defaultName() {
        return config.getString("companion.default-name", "Pip");
    }

    public boolean autoRespawn() {
        return config.getBoolean("companion.auto-respawn", true);
    }

    public int maxNameLength() {
        return Math.max(1, Math.min(32, config.getInt("companion.max-name-length", 24)));
    }

    public double followDistance() {
        return Math.max(1.0D, config.getDouble("follow.distance", 4.0D));
    }

    public double teleportDistance() {
        return Math.max(followDistance() + 1.0D, config.getDouble("follow.teleport-distance", 20.0D));
    }

    public double followSpeed() {
        return Math.max(0.05D, Math.min(1.5D, config.getDouble("follow.speed", 0.45D)));
    }

    public double wanderRadius() {
        return Math.max(2.0D, config.getDouble("follow.wander-radius", 8.0D));
    }

    public double pickupRadius() {
        return Math.max(1.0D, config.getDouble("abilities.fetch.radius", 6.0D));
    }

    public int pickupInterval() {
        return Math.max(10, config.getInt("abilities.fetch.interval-ticks", 40));
    }

    public int lightThreshold() {
        return Math.max(0, Math.min(15, config.getInt("abilities.light.threshold", 7)));
    }

    public int lightDuration() {
        return Math.max(60, config.getInt("abilities.light.duration-ticks", 300));
    }

    public double healThreshold() {
        return Math.max(0.05D, Math.min(0.95D, config.getDouble("abilities.heal.threshold", 0.40D)));
    }

    public int healCooldown() {
        return Math.max(5, config.getInt("abilities.heal.cooldown-seconds", 30));
    }

    public int healAmplifier() {
        return Math.max(0, Math.min(2, config.getInt("abilities.heal.amplifier", 0)));
    }

    public int healDuration() {
        return Math.max(20, config.getInt("abilities.heal.duration-ticks", 80));
    }

    public double alarmRadius() {
        return Math.max(4.0D, config.getDouble("abilities.alarm.radius", 14.0D));
    }

    public int alarmCooldown() {
        return Math.max(2, config.getInt("abilities.alarm.cooldown-seconds", 8));
    }

    public int sootheInterval() {
        return Math.max(20, config.getInt("abilities.soothe.interval-ticks", 100));
    }

    public double sootheAmount() {
        return Math.max(0.1D, config.getDouble("abilities.soothe.stamina", 2.0D));
    }

    public Set<String> disabledWorlds() {
        Set<String> worlds = new HashSet<>();
        for (String value : config.getStringList("disabled-worlds")) {
            worlds.add(value.toLowerCase(Locale.ROOT));
        }
        return worlds;
    }

    public boolean debug() {
        return config.getBoolean("debug", false);
    }
}
