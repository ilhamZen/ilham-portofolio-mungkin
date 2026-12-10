package dev.noblecompanion.ai;

import java.io.File;
import java.io.IOException;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.configuration.file.YamlConfiguration;
import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;

/**
 * Tracks total active playtime while pausing the counter during deep AFK.
 * This is intentionally lightweight, deterministic, and persistent as YAML.
 */
public final class ActivePlaytimeTracker {

    public enum Sensor {
        MOVEMENT,
        INTERACTION,
        HEAD_ROTATION
    }

    private static final long DEEP_AFK_MILLIS = 300_000L;

    private final NobleCompanion plugin;
    private final File dataFile;
    private final Map<UUID, PlaytimeState> states = new ConcurrentHashMap<>();

    public ActivePlaytimeTracker(NobleCompanion plugin) {
        this.plugin = plugin;
        this.dataFile = new File(plugin.getDataFolder(), "pip-activity.yml");
        loadAll();
    }

    public void loadPlayer(Player player) {
        UUID id = player.getUniqueId();
        PlaytimeState state = states.get(id);
        if (state != null) {
            return;
        }
        YamlConfiguration yaml = YamlConfiguration.loadConfiguration(dataFile);
        long total = yaml.getLong("players." + id + ".total_active_seconds", 0L);
        states.put(id, new PlaytimeState(total, System.currentTimeMillis(), false));
    }

    public void touch(Player player, Sensor sensor) {
        if (player == null) {
            return;
        }
        PlaytimeState previous = states.get(player.getUniqueId());
        if (previous == null) {
            previous = new PlaytimeState(0L, System.currentTimeMillis(), false);
        }
        long now = System.currentTimeMillis();
        long elapsed = Math.max(0L, now - previous.lastHeartbeatMillis());
        if (!previous.deepAfk()) {
            long accumulated = previous.totalActiveSeconds() + Math.min(elapsed / 1000L, 60L);
            states.put(player.getUniqueId(),
                    new PlaytimeState(accumulated, now, false));
        } else {
            states.put(player.getUniqueId(),
                    new PlaytimeState(previous.totalActiveSeconds(), now, false));
        }
    }

    public void tick(Player player) {
        if (player == null) {
            return;
        }
        PlaytimeState current = states.get(player.getUniqueId());
        if (current == null) {
            loadPlayer(player);
            current = states.get(player.getUniqueId());
        }
        long now = System.currentTimeMillis();
        if (current.deepAfk()) {
            return;
        }
        long idleFor = now - current.lastHeartbeatMillis();
        if (idleFor > DEEP_AFK_MILLIS) {
            states.put(player.getUniqueId(), new PlaytimeState(current.totalActiveSeconds(), now, true));
            return;
        }
        long elapsed = Math.max(0L, now - current.lastHeartbeatMillis());
        long activeSeconds = Math.max(0L, current.totalActiveSeconds() + elapsed / 1000L);
        states.put(player.getUniqueId(), new PlaytimeState(activeSeconds, now, false));
    }

    public void onPlayerQuit(Player player) {
        if (player == null) {
            return;
        }
        savePlayer(player);
        states.remove(player.getUniqueId());
    }

    public long getTotalActiveSeconds(UUID playerId) {
        return states.getOrDefault(playerId, new PlaytimeState(0L, System.currentTimeMillis(), false))
                .totalActiveSeconds();
    }

    public double getActiveHours(UUID playerId) {
        return getTotalActiveSeconds(playerId) / 3600.0D;
    }

    public boolean isDeepAfk(UUID playerId) {
        PlaytimeState state = states.get(playerId);
        return state != null && state.deepAfk();
    }

    public void savePlayer(Player player) {
        if (player == null) {
            return;
        }
        PlaytimeState state = states.get(player.getUniqueId());
        if (state == null) {
            return;
        }
        YamlConfiguration yaml = YamlConfiguration.loadConfiguration(dataFile);
        yaml.set("players." + player.getUniqueId() + ".total_active_seconds", state.totalActiveSeconds());
        yaml.set("players." + player.getUniqueId() + ".deep_afk", state.deepAfk());
        try {
            yaml.save(dataFile);
        } catch (IOException exception) {
            plugin.getLogger().warning("Could not save Pip playtime for " + player.getName() + ": "
                    + exception.getMessage());
        }
    }

    public void saveAll() {
        for (Map.Entry<UUID, PlaytimeState> entry : states.entrySet()) {
            YamlConfiguration yaml = YamlConfiguration.loadConfiguration(dataFile);
            yaml.set("players." + entry.getKey() + ".total_active_seconds", entry.getValue().totalActiveSeconds());
            yaml.set("players." + entry.getKey() + ".deep_afk", entry.getValue().deepAfk());
            try {
                yaml.save(dataFile);
            } catch (IOException exception) {
                plugin.getLogger().warning("Could not save Pip playtime for " + entry.getKey() + ": "
                        + exception.getMessage());
            }
        }
    }

    private void loadAll() {
        if (!dataFile.exists()) {
            return;
        }
        YamlConfiguration yaml = YamlConfiguration.loadConfiguration(dataFile);
        if (yaml.getConfigurationSection("players") == null) {
            return;
        }
        for (String key : yaml.getConfigurationSection("players").getKeys(false)) {
            UUID id = UUID.fromString(key);
            long total = yaml.getLong("players." + key + ".total_active_seconds", 0L);
            boolean deepAfk = yaml.getBoolean("players." + key + ".deep_afk", false);
            states.put(id, new PlaytimeState(total, System.currentTimeMillis(), deepAfk));
        }
    }

    public record PlaytimeState(long totalActiveSeconds, long lastHeartbeatMillis, boolean deepAfk) {
    }
}
