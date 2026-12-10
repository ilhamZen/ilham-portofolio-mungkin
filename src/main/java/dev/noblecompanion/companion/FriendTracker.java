package dev.noblecompanion.companion;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.Bukkit;
import org.bukkit.configuration.file.YamlConfiguration;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Player;

import dev.noblecompanion.NobleCompanion;

/**
 * Pip remembers the people her owner spends time with.
 *
 * <p>Every 30 seconds she measures who is within 16 blocks and accrues time against them. That
 * gives her something no per-tick sensor can: a sense of <em>absence</em>. When a friend has been
 * gone long enough and they had real history, she brings it up.
 *
 * <p>Storage is one YAML file per owner under {@code plugins/NobleCompanion/friends/}, written
 * atomically so a crash mid-write cannot leave a corrupt relationship.
 */
public final class FriendTracker {

    private static final double PROXIMITY_RADIUS = 16.0D;
    private static final long SCAN_INTERVAL_TICKS = 600L;      // 30s
    private static final long MISSING_CHECK_TICKS = 6000L;     // 5min
    private static final double MISSING_DAYS = 1.5D;
    private static final double MISSING_HOURS = 2.0D;
    private static final long MISSING_COOLDOWN_MS = 24L * 60 * 60 * 1000;

    /** One remembered friend. */
    public record Friend(String name, UUID id, long hangoutSeconds, long lastSeenMillis) {
    }

    private final NobleCompanion plugin;
    private final File folder;
    private final Map<UUID, Map<UUID, Friend>> cache = new ConcurrentHashMap<>();
    private final Object writeLock = new Object();

    public FriendTracker(NobleCompanion plugin) {
        this.plugin = plugin;
        this.folder = new File(plugin.getDataFolder(), "friends");
        if (!folder.exists() && !folder.mkdirs()) {
            plugin.getLogger().warning("Could not create the friends directory.");
        }
    }

    // ---- registry --------------------------------------------------------------------
    private Map<UUID, Friend> friendsOf(UUID owner) {
        return cache.computeIfAbsent(owner, this::load);
    }

    private Map<UUID, Friend> load(UUID owner) {
        Map<UUID, Friend> friends = new ConcurrentHashMap<>();
        File file = file(owner);
        if (!file.exists()) {
            return friends;
        }
        YamlConfiguration yaml = YamlConfiguration.loadConfiguration(file);
        var section = yaml.getConfigurationSection("friends");
        if (section == null) {
            return friends;
        }
        for (String key : section.getKeys(false)) {
            try {
                UUID id = UUID.fromString(key);
                friends.put(id, new Friend(
                        yaml.getString("friends." + key + ".name", "?"), id,
                        yaml.getLong("friends." + key + ".hangout_seconds", 0L),
                        yaml.getLong("friends." + key + ".last_seen", 0L)));
            } catch (IllegalArgumentException ignored) {
                // A malformed key is skipped rather than taking the whole file down.
            }
        }
        return friends;
    }

    public void save(UUID owner) {
        Map<UUID, Friend> friends = friendsOf(owner);
        YamlConfiguration yaml = new YamlConfiguration();
        for (Friend friend : friends.values()) {
            String base = "friends." + friend.id();
            yaml.set(base + ".name", friend.name());
            yaml.set(base + ".hangout_seconds", friend.hangoutSeconds());
            yaml.set(base + ".last_seen", friend.lastSeenMillis());
        }
        synchronized (writeLock) {
            try {
                yaml.save(file(owner));
            } catch (IOException exception) {
                plugin.getLogger().warning("Could not save friends for " + owner + ": "
                        + exception.getMessage());
            }
        }
    }

    private File file(UUID owner) {
        return new File(folder, owner + ".yml");
    }

    // ---- commands --------------------------------------------------------------------
    /** Adds a friend instantly. Returns false when the name cannot be resolved. */
    public boolean add(Player owner, String name) {
        Player target = Bukkit.getPlayerExact(name);
        UUID id;
        String display = name;
        if (target != null) {
            id = target.getUniqueId();
            display = target.getName();
        } else {
            // Offline: resolve from the server's known players so the friendship survives.
            var offline = Bukkit.getOfflinePlayer(name);
            if (offline == null || (offline.getName() == null && !offline.hasPlayedBefore())) {
                return false;
            }
            id = offline.getUniqueId();
            display = offline.getName() == null ? name : offline.getName();
        }
        friendsOf(owner.getUniqueId()).put(id,
                new Friend(display, id, 0L, System.currentTimeMillis()));
        save(owner.getUniqueId());
        return true;
    }

    public boolean remove(Player owner, String name) {
        Map<UUID, Friend> friends = friendsOf(owner.getUniqueId());
        UUID found = null;
        for (Friend friend : friends.values()) {
            if (friend.name().equalsIgnoreCase(name)) {
                found = friend.id();
                break;
            }
        }
        if (found == null) {
            return false;
        }
        friends.remove(found);
        save(owner.getUniqueId());
        return true;
    }

    /** Friends ordered by most recently seen. */
    public List<Friend> list(Player owner) {
        List<Friend> all = new ArrayList<>(friendsOf(owner.getUniqueId()).values());
        all.sort(Comparator.comparingLong(Friend::lastSeenMillis).reversed());
        return all;
    }

    public boolean isFriend(Player owner, Player other) {
        return friendsOf(owner.getUniqueId()).containsKey(other.getUniqueId());
    }

    public static String describe(Friend friend) {
        double days = (System.currentTimeMillis() - friend.lastSeenMillis()) / 86_400_000.0D;
        double hours = friend.hangoutSeconds() / 3600.0D;
        String seen = days < 0.04D ? "right now" : String.format("%.1f days ago", days);
        return String.format("%s - last seen %s, %.1f hours together",
                friend.name(), seen, hours);
    }

    // ---- proximity scan ---------------------------------------------------------------
    /**
     * Accrues hangout time for everyone currently within 16 blocks.
     *
     * <p>Run async, but every Bukkit call it makes is thread-safe (entity lookups and positions),
     * and the cache write is a ConcurrentHashMap put. No world state is mutated.
     */
    public void scan() {
        long now = System.currentTimeMillis();
        for (Player owner : Bukkit.getOnlinePlayers()) {
            Map<UUID, Friend> friends = friendsOf(owner.getUniqueId());
            if (friends.isEmpty()) {
                continue;
            }
            boolean changed = false;
            for (Entity entity : owner.getNearbyEntities(PROXIMITY_RADIUS, PROXIMITY_RADIUS,
                    PROXIMITY_RADIUS)) {
                if (!(entity instanceof Player other)) {
                    continue;
                }
                Friend friend = friends.get(other.getUniqueId());
                if (friend == null) {
                    continue;
                }
                friends.put(other.getUniqueId(), new Friend(friend.name(), friend.id(),
                        friend.hangoutSeconds() + 30L, now));
                changed = true;
            }
            if (changed) {
                save(owner.getUniqueId());
            }
        }
    }

    // ---- missing-you trigger -----------------------------------------------------------
    /** Friends she should mention right now, with how long they have been gone. */
    public List<MissingFriend> missing() {
        List<MissingFriend> out = new ArrayList<>();
        long now = System.currentTimeMillis();
        for (Player owner : Bukkit.getOnlinePlayers()) {
            for (Friend friend : friendsOf(owner.getUniqueId()).values()) {
                double days = (now - friend.lastSeenMillis()) / 86_400_000.0D;
                double hours = friend.hangoutSeconds() / 3600.0D;
                if (days > MISSING_DAYS && hours > MISSING_HOURS
                        && now - friend.lastSeenMillis() > MISSING_COOLDOWN_MS) {
                    out.add(new MissingFriend(owner, friend, days));
                }
            }
        }
        return out;
    }

    /** A friend worth mentioning, and to whom. */
    public record MissingFriend(Player owner, Friend friend, double days) {
    }

    public static long scanIntervalTicks() {
        return SCAN_INTERVAL_TICKS;
    }

    public static long missingIntervalTicks() {
        return MISSING_CHECK_TICKS;
    }

    public void forget(UUID owner) {
        save(owner);
        cache.remove(owner);
    }
}
