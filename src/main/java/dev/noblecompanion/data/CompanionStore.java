package dev.noblecompanion.data;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Collection;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

import org.bukkit.configuration.file.YamlConfiguration;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.api.CompanionAbility;
import dev.noblecompanion.api.CompanionMode;

public final class CompanionStore {

    private final NobleCompanion plugin;
    private final File directory;
    private final Map<UUID, CompanionData> cache = new ConcurrentHashMap<>();
    private final Object writeLock = new Object();
    private final AtomicLong sequence = new AtomicLong();
    private final Map<UUID, Long> writtenVersions = new ConcurrentHashMap<>();

    public CompanionStore(NobleCompanion plugin) {
        this.plugin = plugin;
        this.directory = new File(plugin.getDataFolder(), "players");
        if (!directory.exists() && !directory.mkdirs()) {
            plugin.getLogger().warning("Could not create the players data directory.");
        }
    }

    public CompanionData get(UUID playerId) {
        return cache.computeIfAbsent(playerId, this::load);
    }

    private CompanionData load(UUID playerId) {
        CompanionData data = new CompanionData(plugin.settings().defaultName());
        File file = file(playerId);
        if (!file.exists()) {
            return data;
        }
        YamlConfiguration yaml = YamlConfiguration.loadConfiguration(file);
        data.active(yaml.getBoolean("active", false));
        data.name(yaml.getString("name", plugin.settings().defaultName()));
        data.mode(CompanionMode.parse(yaml.getString("mode"), CompanionMode.FOLLOW));
        data.disabled(yaml.getBoolean("disabled", false));
        data.welcomed(yaml.getBoolean("welcomed", false));
        for (CompanionAbility ability : CompanionAbility.values()) {
            data.ability(ability, yaml.getBoolean("abilities." + ability.key(), true));
        }
        return data;
    }

    public void saveAsync(CompanionData data, UUID playerId) {
        YamlConfiguration yaml = snapshot(data);
        long version = sequence.incrementAndGet();
        Thread.ofVirtual().name("NobleCompanion-Save").start(() -> write(playerId, yaml, version));
    }

    public void saveNow(CompanionData data, UUID playerId) {
        write(playerId, snapshot(data), sequence.incrementAndGet());
    }

    public void saveAllNow(Collection<UUID> playerIds) {
        for (UUID playerId : playerIds) {
            CompanionData data = cache.get(playerId);
            if (data != null) {
                saveNow(data, playerId);
            }
        }
    }

    public Collection<UUID> cachedPlayers() {
        return cache.keySet();
    }

    private YamlConfiguration snapshot(CompanionData data) {
        YamlConfiguration yaml = new YamlConfiguration();
        yaml.set("active", data.active());
        yaml.set("name", data.name());
        yaml.set("mode", data.mode().name());
        yaml.set("disabled", data.disabled());
        yaml.set("welcomed", data.welcomed());
        for (Map.Entry<CompanionAbility, Boolean> entry : data.abilities().entrySet()) {
            yaml.set("abilities." + entry.getKey().key(), entry.getValue());
        }
        return yaml;
    }

    private void write(UUID playerId, YamlConfiguration yaml, long version) {
        File file = file(playerId);
        Path target = file.toPath();
        Path temporary = file.toPath().resolveSibling(file.getName() + ".tmp");
        synchronized (writeLock) {
            if (version < writtenVersions.getOrDefault(playerId, -1L)) {
                return;
            }
            try {
                Files.createDirectories(target.getParent());
                yaml.save(temporary.toFile());
                try {
                    Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING,
                            StandardCopyOption.ATOMIC_MOVE);
                } catch (IOException atomicFailure) {
                    Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING);
                }
                writtenVersions.put(playerId, version);
            } catch (IOException exception) {
                plugin.getLogger().warning("Could not save companion data for " + playerId + ": "
                        + exception.getMessage());
            }
        }
    }

    private File file(UUID playerId) {
        return new File(directory, playerId + ".yml");
    }
}
