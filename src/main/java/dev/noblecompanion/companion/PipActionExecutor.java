package dev.noblecompanion.companion;

import java.util.EnumMap;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.Particle;
import org.bukkit.Sound;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Mob;
import org.bukkit.entity.Monster;
import org.bukkit.entity.Player;
import org.bukkit.entity.Wolf;
import org.bukkit.inventory.ItemStack;
import org.bukkit.potion.PotionEffect;
import org.bukkit.potion.PotionEffectType;
import org.bukkit.util.Vector;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.util.Text;

/**
 * What Pip actually *does*, as opposed to what she says.
 *
 * <p>
 * The language model decides both the line and, when it chooses to, the action,
 * by emitting a
 * tag the runtime strips:
 *
 * <pre>
 * "Take this. **ACT:give_food**"
 * </pre>
 *
 * <p>
 * That coupling matters. An action invented by a separate rule system would
 * sometimes contradict
 * her sentence - she would say "eat something" and hand you a torch. Because
 * the model picks the
 * tag itself, the help always matches what she just claimed to be doing.
 *
 * <h2>Balance</h2>
 * Every action is small and has a cooldown. A companion who trivialises the
 * game is worse than one
 * who says nothing, so these are nudges: one item, a short effect, a single
 * strike.
 */
public final class PipActionExecutor {

    /** The things she can do. Names must match {@code pip_actions.py}. */
    public enum Act {
        GIVE_FOOD, GIVE_POTION, WARM_YOU, LIGHT_UP, LIFT_YOU,
        STRIKE_ONE, FRIGHTEN, ALLY_HELP, SHIELD_YOU,
        FETCH_ITEM, MARK_ORE, SPEED_YOU, SCOUT_AHEAD
    }

    private static final Map<Act, Integer> COOLDOWNS = new EnumMap<>(Act.class);

    static {
        COOLDOWNS.put(Act.GIVE_FOOD, 90);
        COOLDOWNS.put(Act.GIVE_POTION, 120);
        COOLDOWNS.put(Act.WARM_YOU, 150);
        COOLDOWNS.put(Act.LIGHT_UP, 60);
        COOLDOWNS.put(Act.LIFT_YOU, 90);
        COOLDOWNS.put(Act.STRIKE_ONE, 45);
        COOLDOWNS.put(Act.FRIGHTEN, 75);
        COOLDOWNS.put(Act.ALLY_HELP, 300);
        COOLDOWNS.put(Act.SHIELD_YOU, 120);
        COOLDOWNS.put(Act.FETCH_ITEM, 40);
        COOLDOWNS.put(Act.MARK_ORE, 100);
        COOLDOWNS.put(Act.SPEED_YOU, 150);
        COOLDOWNS.put(Act.SCOUT_AHEAD, 180);
    }

    private final NobleCompanion plugin;
    private final Map<UUID, Map<Act, Long>> cooldowns = new ConcurrentHashMap<>();

    public PipActionExecutor(NobleCompanion plugin) {
        this.plugin = plugin;
    }

    /**
     * Removes the action tag from a line, leaving only what the player should read.
     */
    public static String strip(String line) {
        if (line == null) {
            return "";
        }
        return line.replaceAll("\\*\\*ACT:[a-z_]+\\*\\*", "").trim();
    }

    /** The action named in a line, or null when she is only talking. */
    public static Act actionOf(String line) {
        if (line == null) {
            return null;
        }
        java.util.regex.Matcher matcher = java.util.regex.Pattern.compile("\\*\\*ACT:([a-z_]+)\\*\\*").matcher(line);
        if (!matcher.find()) {
            return null;
        }
        try {
            return Act.valueOf(matcher.group(1).toUpperCase(java.util.Locale.ROOT));
        } catch (IllegalArgumentException unknown) {
            return null;
        }
    }

    /**
     * Performs an action if it is off cooldown.
     *
     * @return true when something actually happened, so the caller can log it
     */
    public boolean perform(Player player, Act act) {
        if (player == null || act == null) {
            return false;
        }
        Map<Act, Long> fired = cooldowns.computeIfAbsent(player.getUniqueId(),
                id -> new ConcurrentHashMap<>());
        long now = System.currentTimeMillis();
        long readyAt = fired.getOrDefault(act, 0L);
        if (now < readyAt) {
            return false;
        }
        fired.put(act, now + COOLDOWNS.getOrDefault(act, 60) * 1000L);

        switch (act) {
            case GIVE_FOOD -> player.getWorld().dropItemNaturally(player.getLocation(),
                    new ItemStack(Material.COOKED_BEEF, 2));
            case GIVE_POTION -> player.getWorld().dropItemNaturally(player.getLocation(),
                    new ItemStack(Material.POTION));
            case WARM_YOU -> player.addPotionEffect(
                    new PotionEffect(PotionEffectType.FIRE_RESISTANCE, 200, 0, true, false, true));
            case LIGHT_UP -> {
                Location at = player.getLocation().add(0, 1, 0);
                player.getWorld().spawnParticle(Particle.END_ROD, at, 20, 1.5, 1.0, 1.5, 0.02);
                player.addPotionEffect(
                        new PotionEffect(PotionEffectType.NIGHT_VISION, 300, 0, true, false, true));
            }
            case LIFT_YOU -> player.addPotionEffect(
                    new PotionEffect(PotionEffectType.SLOW_FALLING, 160, 0, true, false, true));
            case STRIKE_ONE -> strikeNearestHostile(player);
            case FRIGHTEN -> frightenHostiles(player);
            case ALLY_HELP -> summonAlly(player);
            case SHIELD_YOU -> player.addPotionEffect(
                    new PotionEffect(PotionEffectType.ABSORPTION, 240, 1, true, false, true));
            case FETCH_ITEM -> fetchOne(player);
            case MARK_ORE -> markOre(player);
            case SPEED_YOU -> player.addPotionEffect(
                    new PotionEffect(PotionEffectType.SPEED, 200, 0, true, false, true));
            case SCOUT_AHEAD -> {
                Location ahead = player.getLocation().add(
                        player.getLocation().getDirection().setY(0).normalize().multiply(12));
                player.getWorld().spawnParticle(Particle.END_ROD, ahead.add(0, 1, 0), 30,
                        0.4, 0.4, 0.4, 0.05);
                Text.actionBar(player, "<gray>Pip scouted ahead.</gray>");
            }
        }
        player.playSound(player.getLocation(), Sound.ENTITY_HAPPY_GHAST_AMBIENT, 0.5F, 1.5F);
        plugin.getLogger().fine("Pip acted: " + act + " for " + player.getName());
        return true;
    }

    // ---- individual effects
    // ------------------------------------------------------------
    private void strikeNearestHostile(Player player) {
        Monster nearest = null;
        double best = 64.0D;
        for (Entity entity : player.getNearbyEntities(8, 5, 8)) {
            if (entity instanceof Monster monster) {
                double distance = monster.getLocation().distanceSquared(player.getLocation());
                if (distance < best) {
                    best = distance;
                    nearest = monster;
                }
            }
        }
        if (nearest == null) {
            return;
        }
        // One strike, not a kill: enough to break a mob off the player without
        // trivialising combat.
        nearest.damage(4.0D, player);
        nearest.getWorld().spawnParticle(Particle.CRIT, nearest.getLocation().add(0, 1, 0),
                12, 0.3, 0.3, 0.3, 0.05);
    }

    private void frightenHostiles(Player player) {
        int moved = 0;
        for (Entity entity : player.getNearbyEntities(10, 6, 10)) {
            if (entity instanceof Mob mob && mob.getTarget() != null) {
                mob.setTarget(null);
                Vector away = mob.getLocation().toVector()
                        .subtract(player.getLocation().toVector()).normalize().multiply(0.6);
                mob.setVelocity(away);
                mob.getWorld().spawnParticle(Particle.SMOKE, mob.getLocation().add(0, 1, 0),
                        8, 0.3, 0.3, 0.3, 0.02);
                moved++;
                if (moved >= 3) {
                    break;
                }
            }
        }
    }

    private void summonAlly(Player player) {
        Wolf wolf = player.getWorld().spawn(player.getLocation(), Wolf.class, entity -> {
            entity.setOwner(player);
            entity.setTamed(true);
            entity.customName(Text.mm("<gray>Pip's friend</gray>"));
            entity.setCustomNameVisible(true);
        });
        // The ally is temporary and leaves on its own, so it cannot become a permanent
        // army.
        plugin.getServer().getScheduler().runTaskLater(plugin, () -> {
            if (wolf.isValid()) {
                wolf.getWorld().spawnParticle(Particle.CLOUD, wolf.getLocation().add(0, 0.5, 0),
                        12, 0.3, 0.3, 0.3, 0.02);
                wolf.remove();
            }
        }, 30 * 20L);
    }

    private void fetchOne(Player player) {
        for (Entity entity : player.getNearbyEntities(8, 5, 8)) {
            if (entity instanceof org.bukkit.entity.Item drop && drop.getPickupDelay() <= 0) {
                ItemStack stack = drop.getItemStack();
                if (!stack.getType().isAir()
                        && player.getInventory().addItem(stack.clone()).isEmpty()) {
                    drop.remove();
                }
                return;
            }
        }
    }

    private void markOre(Player player) {
        Location at = player.getLocation().add(0, 0.5, 0);
        player.getWorld().spawnParticle(Particle.GLOW, at, 24, 6.0, 3.0, 6.0, 0.05);
    }

    public void forget(UUID id) {
        cooldowns.remove(id);
    }

    public void clear() {
        cooldowns.clear();
    }
}
