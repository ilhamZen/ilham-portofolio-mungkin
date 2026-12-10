package dev.noblecompanion.companion;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.block.Block;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Item;
import org.bukkit.entity.Monster;
import org.bukkit.entity.Player;

/**
 * Picks the **topic** of Pip's reaction from the player's real condition.
 *
 * <p>This is the piece that makes "what, why are you poking me?" appear when nothing is happening,
 * while a player at 2 hearts in a dark cave gets a completely different line. The topic is never
 * chosen at random: it is the highest-priority *active condition*, and that same condition key was
 * used when the corpus was built, so the words she was trained on and the situation she is in are
 * the same object.
 *
 * <h2>Why priority, not probability</h2>
 * A player bleeding in a cave is both "bleeding" and "in the dark". Only one of those deserves the
 * first sentence. Priority is an ordered list, so the most urgent true condition wins and the
 * others become available for the next line.
 */
public final class PipConditionSense {

    /** What is happening, as far as Pip can tell. Ordered by how much it matters. */
    public enum Topic {
        DYING,           // health under 20%
        UNDER_ATTACK,    // a mob is actively targeting this player
        DROWNING,        // head under water, air draining
        ON_FIRE,
        PLAGUED,         // NobleVitality stage 2+
        SWARM,           // 4+ hostiles within 12 blocks
        DEEP_DARK,       // sculk / ancient city
        THUNDERSTORM,
        NIGHT_OUTSIDE,
        PITCH_BLACK,
        DEEP_UNDERGROUND,// y < 0
        CAVING,          // underground, y < 55
        HIGH_UP,         // y > 120
        HUNGRY,
        EXHAUSTED,       // stamina under 15%
        INVENTORY_FULL,
        FRIEND_NEARBY,
        MINING,          // breaking blocks underground
        BUILDING,        // placing blocks
        FISHING,
        IN_WATER,
        RAINING,
        AT_HOME,         // near bed / spawn
        IDLE,            // nothing happening at all
    }

    /** Where the world reckons the player is. */
    private final Map<UUID, Detected> cache = new ConcurrentHashMap<>();

    /** Result of one look at the world. */
    public record Detected(Topic topic, String detail, String conditionKey) {
    }

    /** Samples the world and returns the most important active topic. */
    public Detected sense(Player player) {
        return sense(player, player.getWorld());
    }

    public Detected sense(Player player, World world) {
        Location location = player.getLocation();
        double maxHealth = player.getMaxHealth();
        double health = maxHealth <= 0 ? 1.0D : player.getHealth() / maxHealth;

        // ---- life-threatening conditions, highest priority -----------------------
        if (health < 0.20D) {
            return new Detected(Topic.DYING, String.format("health %.0f%%", health * 100),
                    "dying");
        }
        if (player.getFireTicks() > 0) {
            return new Detected(Topic.ON_FIRE, "burning", "on_fire");
        }
        if (player.getRemainingAir() < 100 && player.isInWater()) {
            return new Detected(Topic.DROWNING, "out of air", "drowning");
        }

        int hostiles = 0;
        int targeting = 0;
        int items = 0;
        boolean friend = false;
        for (Entity entity : player.getNearbyEntities(12, 8, 12)) {
            if (entity instanceof Monster) {
                hostiles++;
                if (entity instanceof org.bukkit.entity.Mob mob && player.equals(mob.getTarget())) {
                    targeting++;
                }
            } else if (entity instanceof Item) {
                items++;
            } else if (entity instanceof Player other && !other.getUniqueId().equals(player.getUniqueId())) {
                friend = true;
            }
        }
        if (targeting > 0) {
            return new Detected(Topic.UNDER_ATTACK, targeting + " chasing you", "under_attack");
        }
        if (hostiles >= 4) {
            return new Detected(Topic.SWARM, hostiles + " hostiles", "swarm");
        }

        // ---- environment ---------------------------------------------------------
        int y = location.getBlockY();
        int sky = location.getBlock().getLightFromSky();
        int block = location.getBlock().getLightFromBlocks();
        int light = Math.max(sky, block);
        boolean underground = y < 55;
        boolean night = world.getTime() >= 13000 || world.getTime() < 1000;
        boolean storming = world.hasStorm() && world.isThundering();

        if (underground && block >= 3 && block <= 6 && y < 0 && light < 4) {
            return new Detected(Topic.DEEP_DARK, "sculk light at y=" + y, "deep_dark");
        }
        if (storming) {
            return new Detected(Topic.THUNDERSTORM, "thunder", "thunderstorm");
        }
        if (light <= 2) {
            return new Detected(Topic.PITCH_BLACK, "light " + light, "pitch_black");
        }
        if (underground && y < 0) {
            return new Detected(Topic.DEEP_UNDERGROUND, "y=" + y, "deep_underground");
        }
        if (underground) {
            return new Detected(Topic.CAVING, "y=" + y, "caving");
        }
        if (night) {
            return new Detected(Topic.NIGHT_OUTSIDE, "night at y=" + y, "night_outside");
        }
        if (y > 120) {
            return new Detected(Topic.HIGH_UP, "y=" + y, "high_up");
        }

        // ---- body and pockets ----------------------------------------------------
        if (player.getFoodLevel() < 6) {
            return new Detected(Topic.HUNGRY, "food " + player.getFoodLevel(), "hungry");
        }
        if (player.getInventory().firstEmpty() < 0) {
            return new Detected(Topic.INVENTORY_FULL, "no slots", "inventory_full");
        }

        // ---- social and activity -------------------------------------------------
        if (friend) {
            return new Detected(Topic.FRIEND_NEARBY, "company", "friend_nearby");
        }
        if (items >= 2) {
            return new Detected(Topic.MINING, items + " drops", "mining");
        }
        if (player.isSneaking()) {
            return new Detected(Topic.IDLE, "sneaking", "idle");
        }
        return new Detected(Topic.IDLE, "nothing happening", "idle");
    }

    /** The conditions the plugin can see right now, for {@code /pip why}. */
    public Map<String, String> describe(Player player) {
        Map<String, String> out = new LinkedHashMap<>();
        Detected detected = sense(player);
        out.put("topic", detected.topic().name().toLowerCase(java.util.Locale.ROOT));
        out.put("condition", detected.conditionKey());
        out.put("detail", detected.detail());
        return out;
    }

    public void forget(UUID id) {
        cache.remove(id);
    }

    public void clear() {
        cache.clear();
    }
}
