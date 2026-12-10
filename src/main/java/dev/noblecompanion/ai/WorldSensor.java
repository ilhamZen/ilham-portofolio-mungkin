package dev.noblecompanion.ai;

import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.World;
import org.bukkit.block.Block;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Item;
import org.bukkit.entity.Mob;
import org.bukkit.entity.Monster;
import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;

/**
 * Reads the live server and produces the same 30 world features the policy was trained on.
 *
 * <p>The feature order and normalisation MUST match {@code FEATURES} in
 * {@code ml/pip_world_sim.py}. Every reading is defensive: a sensor that is not available on
 * this server version yields a neutral value instead of failing the brain.
 */
public final class WorldSensor {

    public static final int FEATURE_COUNT = 34;

    private final Player player;

    private double health;
    private double healthTrend;
    private double stamina;
    private double staminaTrend;
    private double hunger;
    private int plagueStage;
    private int hostiles;
    private int hostilesTargeting;
    private boolean friendNearby;
    private double light;
    private int yLevel;
    private boolean day;
    private boolean underground;
    private double air;
    private double fallDistance;
    private boolean onGround;
    private boolean sprinting;
    private boolean sneaking;
    private boolean holdingFood;
    private double transactionRate;
    private int dropsNearby;
    private double idleSeconds;
    private int trust;
    private int affection;
    private int respect;
    private double activeHours;
    private double daysSinceFriend;

    private WorldSensor(Player player) {
        this.player = player;
    }

    /**
     * Samples the world once per brain tick.
     *
     * @param previousHealth    health at the previous sample, or {@code Double.NaN} on first run
     * @param previousStamina   stamina at the previous sample, or {@code Double.NaN}
     * @param elapsedSeconds    seconds since the previous sample
     */
    public static WorldSensor sample(Player player, double previousHealth, double previousStamina,
                                     double elapsedSeconds, PipFeelingTracker.Snapshot feelings,
                                     double activeHours, double daysSinceFriend, int transactionCount,
                                     double idleSeconds) {
        WorldSensor s = new WorldSensor(player);
        Location location = player.getLocation();
        World world = player.getWorld();

        double maxHealth = player.getMaxHealth();
        s.health = clamp01(maxHealth <= 0.0D ? 1.0D : player.getHealth() / maxHealth);
        s.healthTrend = Double.isNaN(previousHealth) || elapsedSeconds <= 0.0D
                ? 0.0D : clampSigned(s.health - previousHealth);

        s.stamina = feelings.staminaPercent();
        s.staminaTrend = Double.isNaN(previousStamina) || elapsedSeconds <= 0.0D
                ? 0.0D : clampSigned(s.stamina - previousStamina);

        s.hunger = clamp01(player.getFoodLevel() / 20.0D);
        s.plagueStage = Math.max(0, Math.min(3, feelings.plagueStage()));

        int tracked = 0;
        for (Entity entity : player.getNearbyEntities(10.0D, 10.0D, 10.0D)) {
            if (entity instanceof Monster) {
                s.hostiles++;
                if (entity instanceof Mob mob && player.equals(mob.getTarget())) {
                    tracked++;
                }
            } else if (entity instanceof Player other && !other.getUniqueId().equals(player.getUniqueId())) {
                s.friendNearby = true;
            } else if (entity instanceof Item) {
                s.dropsNearby++;
            }
        }
        s.hostilesTargeting = tracked;

        s.yLevel = location.getBlockY();
        s.underground = !world.getHighestBlockAt(location).getLocation()
                .add(0.0D, 1.0D, 0.0D).getBlock().isLiquid()
                && location.getBlockY() < world.getHighestBlockYAt(location) - 3;
        // Sky light plus block light, whichever is relevant for "can I see anything".
        int sky = world.getBlockAt(location).getLightFromSky();
        int blockLight = location.getBlock().getLightFromBlocks();
        s.light = clamp01(Math.max(sky, blockLight) / 15.0D);
        s.day = world.isDayTime();

        s.air = clamp01(player.getRemainingAir() / (double) Math.max(1, player.getMaximumAir()));
        s.fallDistance = clamp01(player.getFallDistance() / 20.0D);
        s.onGround = isOnGround(player);
        s.sprinting = player.isSprinting();
        s.sneaking = player.isSneaking();
        s.holdingFood = isFood(player.getInventory().getItemInMainHand())
                || isFood(player.getInventory().getItemInOffHand());

        s.transactionRate = clamp01(transactionCount / 10.0D);
        // Player exposes no idle-time getter, so the caller tracks stillness and passes it in.
        s.idleSeconds = clamp01(idleSeconds / 120.0D);
        s.daysSinceFriend = daysSinceFriend;

        s.trust = feelings.trust();
        s.affection = feelings.affection();
        s.respect = feelings.respect();
        s.activeHours = activeHours;
        s.daysSinceFriend = daysSinceFriend;
        return s;
    }

    /** The model input, in training order. */
    public double[] features() {
        return new double[]{
                health,
                healthTrend,
                stamina,
                staminaTrend,
                hunger,
                plagueStage / 3.0D,
                Math.min(1.0D, hostiles / 10.0D),
                Math.min(1.0D, hostilesTargeting / 5.0D),
                friendNearby ? 1.0D : 0.0D,
                light,
                clamp01((yLevel + 64) / 384.0D),
                day ? 1.0D : 0.0D,
                underground ? 1.0D : 0.0D,
                air,
                fallDistance,
                onGround ? 1.0D : 0.0D,
                sprinting ? 1.0D : 0.0D,
                sneaking ? 1.0D : 0.0D,
                holdingFood ? 1.0D : 0.0D,
                transactionRate,
                Math.min(1.0D, dropsNearby / 8.0D),
                idleSeconds,
                trust / 100.0D,
                affection / 100.0D,
                respect / 100.0D,
                Math.min(1.0D, activeHours / 200.0D),
                Math.min(1.0D, daysSinceFriend / 7.0D),
                milestone() / 5.0D,
                plagueStage >= 2 ? 1.0D : 0.0D,
                0.0D, // has_job, filled by PipWorldFeatures
                combatFitness(),
                survivalPressure(),
                trustVsDanger(),
                wantToHelp()
        };
    }

    /**
     * Trust measured against how much danger the player is in - the number that decides
     * whether Pip heals or refuses.
     *
     * <p>Absolute trust alone was not enough: injury, plague and mob pressure all move at
     * once, and the model learned a blanket "never heal when trust is low" rule that made it
     * offer sarcasm to a drowning player.
     */
    public double trustVsDanger() {
        return clamp01(trust / 100.0D * 0.7D + (1.0D - survivalPressure()) * 0.3D);
    }

    /**
     * Whether Pip still bothers helping.
     *
     * <p>Derived from the player's accumulated standing rather than a separate counter: a
     * player who keeps dying on Pip's advice loses trust, and a player who keeps that up loses
     * affection. Resentment therefore grows from what actually happened in play.
     */
    public double wantToHelp() {
        double standing = trust * 0.6D + affection * 0.4D;
        return clamp01((standing - 10.0D) / 45.0D);
    }

    /**
     * Can this player actually win the fight in front of them?
     *
     * <p>Health and stamina say how much is left; the mob count says what it is up against.
     * That ratio is what separates "help them win" from "get them out alive" - without it the
     * model was advising a 22%-health player to brawl an eight-mob swarm.
     */
    public double combatFitness() {
        double strength = health * 0.6D + stamina * 0.4D;
        double pressure = Math.min(1.0D, hostiles / 8.0D) * 0.5D
                + Math.min(1.0D, hostilesTargeting / 3.0D) * 0.5D;
        return clamp01(strength * (1.0D - 0.65D * pressure));
    }

    /** How close the player is to dying, blending health, air, falling and plague. */
    public double survivalPressure() {
        double low = 1.0D - clamp01(health / 0.35D);
        double breath = 1.0D - clamp01(air / 0.4D);
        double fall = onGround ? 0.0D : clamp01(fallDistance / 12.0D);
        double sick = plagueStage / 3.0D * 0.6D;
        return clamp01(Math.max(low, Math.max(breath, Math.max(fall, sick))));
    }

    public int milestone() {
        if (activeHours < 1.0D) {
            return 0;
        }
        if (activeHours < 5.0D) {
            return 1;
        }
        if (activeHours < 20.0D) {
            return 2;
        }
        if (activeHours < 50.0D) {
            return 3;
        }
        if (activeHours < 100.0D) {
            return 4;
        }
        return 5;
    }

    private static boolean isOnGround(Player player) {
        for (int dy = -1; dy >= 0; dy--) {
            Block block = player.getLocation().add(0.0D, dy, 0.0D).getBlock();
            if (block.getType().isSolid()) {
                return true;
            }
        }
        return false;
    }

    private static boolean isFood(ItemStack stack) {
        if (stack == null || stack.getType().isAir()) {
            return false;
        }
        Material type = stack.getType();
        return type.isEdible();
    }

    static double clamp01(double value) {
        return Math.max(0.0D, Math.min(1.0D, value));
    }

    static double clampSigned(double value) {
        return Math.max(-1.0D, Math.min(1.0D, value));
    }

    // ---- accessors used by the effect layer -------------------------------------------

    public Player player() {
        return player;
    }

    public double health() {
        return health;
    }

    public double stamina() {
        return stamina;
    }

    public int plagueStage() {
        return plagueStage;
    }

    public int hostiles() {
        return hostiles;
    }

    public int hostilesTargeting() {
        return hostilesTargeting;
    }

    public boolean friendNearby() {
        return friendNearby;
    }

    public double light() {
        return light;
    }

    public int yLevel() {
        return yLevel;
    }

    public boolean underground() {
        return underground;
    }

    public double air() {
        return air;
    }

    public boolean onGround() {
        return onGround;
    }

    public boolean sprinting() {
        return sprinting;
    }

    public double transactionRate() {
        return transactionRate;
    }

    /** Raw transaction count in the window (0..10), before normalisation. */
    public int transactions() {
        return (int) Math.round(transactionRate * 10.0D);
    }

    public double daysSinceFriend() {
        return daysSinceFriend;
    }

    public double activeHours() {
        return activeHours;
    }

    public int affection() {
        return affection;
    }

    public int dropsNearby() {
        return dropsNearby;
    }

    public int trust() {
        return trust;
    }

    public double healthFraction() {
        return health;
    }
}
