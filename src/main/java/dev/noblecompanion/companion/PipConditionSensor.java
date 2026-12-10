package dev.noblecompanion.companion;

import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Monster;
import org.bukkit.entity.Player;

import dev.noblecompanion.ai.PipCondition;
import dev.noblecompanion.ai.WorldSensor;

/**
 * Reads the world into a {@link PipCondition} - the coordinate the fine-tune
 * was trained on.
 *
 * <h2>Why this exists separately from {@link PipConditionSense}</h2>
 * {@code PipConditionSense} answers "what is the single most important topic
 * right now", which is
 * the right question for choosing an animation. It throws away every other true
 * fact, and a player
 * who is starving in the dark reads the same as a player who is merely in the
 * dark. This sensor
 * keeps every axis at once, so the sentence can mention the combination - which
 * is exactly the
 * behaviour the 592-condition corpus teaches.
 *
 * <h2>Cost</h2>
 * One pass over the entities within 12 blocks, already done by the caller's
 * world sensor, clamped
 * to at most 20 entities. No allocation beyond the returned record.
 */
public final class PipConditionSensor {

    /** Beyond this many entities the count is saturated rather than expensive. */
    private static final int MAX_SCANNED = 20;

    private PipConditionSensor() {
    }

    /** Builds the current coordinate for one player. */
    public static PipCondition sense(Player player, WorldSensor sensor) {
        Location location = player.getLocation();
        World world = location.getWorld();

        int depth;
        int y = location.getBlockY();
        if (world != null && world.getEnvironment() != World.Environment.NORMAL) {
            depth = 3;
        } else if (y < -40) {
            depth = 3;
        } else if (y < 0) {
            depth = 2;
        } else if (sensor != null ? sensor.underground() : y < 55) {
            depth = 1;
        } else {
            depth = 0;
        }

        int lightLevel = location.getBlock().getLightLevel();
        int light;
        if (lightLevel <= 1) {
            light = 3;
        } else if (lightLevel <= 4) {
            light = 2;
        } else if (lightLevel <= 8) {
            light = 1;
        } else {
            light = 0;
        }

        int hostiles = 0;
        int targeting = 0;
        int friends = 0;
        boolean dropping = false;
        if (world != null) {
            int scanned = 0;
            for (Entity entity : player.getNearbyEntities(12, 8, 12)) {
                if (++scanned > MAX_SCANNED) {
                    break;
                }
                if (entity instanceof Monster monster) {
                    hostiles++;
                    if (player.equals(monster.getTarget())) {
                        targeting++;
                    }
                } else if (entity instanceof Player && !entity.getUniqueId()
                        .equals(player.getUniqueId())) {
                    // Count other players only. Pip's own owner is the Player being sensed, so
                    // counting them would report "with a friend nearby" whenever nobody is there.
                    friends++;
                } else if (entity instanceof org.bukkit.entity.Item) {
                    dropping = true;
                }
            }
        }
        int threat;
        if (targeting >= 3 || hostiles >= 5) {
            threat = 3;
        } else if (targeting >= 1 || hostiles >= 2) {
            threat = 2;
        } else if (hostiles >= 1) {
            threat = 1;
        } else {
            threat = 0;
        }

        // getMaxHealth() is deprecated in favour of the attribute; read it the supported way so
        // the value is correct for players with modified max health.
        double maxHealth = player.getAttribute(org.bukkit.attribute.Attribute.MAX_HEALTH) == null
                ? 20.0D
                : player.getAttribute(org.bukkit.attribute.Attribute.MAX_HEALTH).getValue();
        double healthFraction = maxHealth <= 0 ? 1.0D : player.getHealth() / maxHealth;
        int health;
        if (healthFraction < 0.15D) {
            health = 3;
        } else if (healthFraction < 0.40D) {
            health = 2;
        } else if (healthFraction < 0.75D) {
            health = 1;
        } else {
            health = 0;
        }

        int food = player.getFoodLevel();
        int hunger = food <= 2 ? 3 : food <= 8 ? 2 : food <= 16 ? 1 : 0;

        int air = player.getRemainingAir();
        int water;
        if (player.isInWater() && air < 60) {
            water = 3;
        } else if (player.isInWater()) {
            water = 2;
        } else if (player.getFireTicks() <= 0 && player.getWorld().hasStorm()
                && player.getWorld().getHighestBlockYAt(location) <= location.getBlockY()
                && sensor != null && !sensor.underground()) {
            water = 1; // standing in the rain
        } else {
            water = 0;
        }

        int weather = 0;
        if (world != null && world.hasStorm()) {
            weather = world.isThundering() ? 3 : 2;
        }

        int time = 0;
        if (world != null) {
            long timeOfDay = world.getTime();
            if (timeOfDay >= 12800 && timeOfDay < 13600) {
                time = 1; // dusk
            } else if (timeOfDay >= 13600 || timeOfDay < 400) {
                time = 2; // night
            }
        }

        int activity;
        if (player.isSprinting() || player.isSwimming()) {
            activity = 1;
        } else if (player.getTicksLived() > 0 && dropping) {
            activity = 2; // drops within reach read as mining
        } else if (sensor != null && sensor.dropsNearby() >= 2) {
            activity = 2;
        } else {
            // No activity is inferred from flight or ground state any more: isOnGround() is
            // deprecated and unreliable for players (elytra, water, scaffolds), and guessing
            // "walking" from it produced a line about walking while the player stood still.
            activity = 0;
        }

        int social = friends >= 2 ? 2 : friends == 1 ? 1 : 0;

        // "Progress" is the milestone tier from the plugin's own evolution engine; the
        // sensor only
        // distinguishes "nothing" from "something happened recently", which is what she
        // comments on.
        int progress = 0;
        if (sensor != null && sensor.milestone() >= 2) {
            progress = sensor.milestone() >= 4 ? 3 : 2;
        }

        int affliction;
        if (player.getFireTicks() > 0 && !player.isInWater()) {
            affliction = 2;
        } else if (sensor != null && sensor.plagueStage() >= 2) {
            affliction = 1;
        } else if (player.hasPotionEffect(org.bukkit.potion.PotionEffectType.WITHER)) {
            affliction = 3;
        } else {
            affliction = 0;
        }

        return new PipCondition(depth, light, threat, health, hunger, water, weather, time,
                activity, social, progress, affliction);
    }

    /** Friendly name of an activity index, for {@code /pip why}. */
    public static String activityName(int activity) {
        return switch (activity) {
            case 1 -> "walking";
            case 2 -> "mining";
            case 3 -> "building";
            case 4 -> "fighting";
            case 5 -> "fishing";
            default -> "idle";
        };
    }
}
