package dev.noblecompanion.ai;

import java.util.List;

import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.NamespacedKey;
import org.bukkit.Particle;
import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;
import org.bukkit.inventory.meta.ItemMeta;
import org.bukkit.inventory.meta.PotionMeta;
import org.bukkit.persistence.PersistentDataType;
import org.bukkit.potion.PotionEffect;
import org.bukkit.potion.PotionEffectType;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.bridge.VitalityBridge;
import dev.noblecompanion.companion.CompanionManager;
import dev.noblecompanion.companion.PipVoice;
import dev.noblecompanion.util.Text;

/**
 * Turns the world policy's prediction into actual gameplay.
 *
 * <h2>Why safety rules sit on top of the model</h2>
 * The network is trained on a simulation, and a simulation is never the server. A model can
 * be 95% accurate and still be wrong about a 2-heart player surrounded by mobs. So the
 * decision path is:
 * <ol>
 *   <li><b>Hard safety floor</b> - life-threatening states are handled by deterministic rules
 *       that the model may not override. Pip never stands and watches someone die.</li>
 *   <li><b>Neural policy</b> - everything else is the model's call, using its own view of
 *       health, stamina, light, mobs, economy, social state and recent history.</li>
 *   <li><b>Fallback</b> - if the model is missing, unsure, or predicts an illegal action, the
 *       rule-based instincts take over.</li>
 * </ol>
 * Every decision records which path produced it, so {@code /pip why} can explain Pip's
 * behaviour instead of it being a black box.
 */
public final class PipDecisionEngine {

    private static final double SAFETY_HP = 0.20D;

    private final NobleCompanion plugin;
    private final CompanionManager manager;
    private final VitalityBridge vitality;
    private final PipBrainInference brain;
    private final NamespacedKey tonicKey = new NamespacedKey("noblevitality", "plague_tonic");

    public PipDecisionEngine(NobleCompanion plugin, CompanionManager manager,
                             VitalityBridge vitality, PipBrainInference brain) {
        this.plugin = plugin;
        this.manager = manager;
        this.vitality = vitality;
        this.brain = brain;
    }

    /**
     * Chooses Pip's next behaviour.
     *
     * @param input the 66-value observation from {@link PipWorldFeatures}
     * @return the decision to run, or {@code null} when Pip should simply do nothing
     */
    public Decision decide(Player player, WorldSensor sensor, float[] input) {
        if (player == null || sensor == null) {
            return null;
        }

        Decision safety = safetyFloor(player, sensor);
        if (safety != null) {
            return safety;
        }

        PipBrainInference.Result predicted = brain == null ? null : brain.decide(input, actionMask(sensor));
        if (predicted != null && predicted.confident()) {
            return perform(player, sensor, predicted.action(),
                    "brain:" + predicted.action() + " (" + Math.round(predicted.confidence() * 100) + "%)");
        }
        return instincts(player, sensor);
    }

    /**
     * Life-safety layer. These are not "AI" and are deliberately boring: they are the
     * guarantees the server can rely on even if the model file is corrupted or absent.
     */
    private Decision safetyFloor(Player player, WorldSensor sensor) {
        if (sensor.health() < SAFETY_HP) {
            return perform(player, sensor, sensor.trust() < 30 ? PipAction.REFUSE_HEAL : PipAction.HEAL_URGENT,
                    "safety: critical health");
        }
        if (sensor.air() < 0.15D) {
            return perform(player, sensor, PipAction.WARN_DROWNING, "safety: drowning");
        }
        if (!sensor.onGround() && sensor.health() < 0.45D) {
            return perform(player, sensor, PipAction.WARN_FALL, "safety: falling and hurt");
        }
        return null;
    }

    /**
     * Which actions make sense right now.
     *
     * <p>This mask is fed into the model as an input tensor, so an illegal action is
     * impossible by construction rather than by a check after the fact. The same rules are
     * used by the simulator during training, which is what makes the mask meaningful to the
     * network instead of an unexpected input it has never seen.
     */
    private float[] actionMask(WorldSensor sensor) {
        float[] mask = new float[PipAction.values().length];
        allow(mask, PipAction.SILENT);
        allow(mask, PipAction.IDLE_CHATTER);
        // Wounded AND being hunted counts as endangered even above the critical cliff. Without
        // this, a player at 22% health with two mobs on them was offered only conversation:
        // Pip said hello while they died.
        boolean endangered = sensor.health() < 0.35D && sensor.hostilesTargeting() > 0;
        if (sensor.health() < 0.18D || endangered) {
            allow(mask, PipAction.HEAL_URGENT);
            allow(mask, PipAction.REFUSE_HEAL);
        }
        if (sensor.stamina() < 0.15D && sensor.sprinting()) {
            allow(mask, PipAction.WARN_EXHAUSTION);
        }
        if (sensor.plagueStage() >= 2) {
            allow(mask, PipAction.CURE_PLAGUE);
        }
        if (sensor.hostiles() >= 4 || (endangered && sensor.hostiles() >= 2)) {
            allow(mask, PipAction.COMBAT_SUPPORT);
            allow(mask, PipAction.TACTICAL_RETREAT);
        }
        if (sensor.underground() && sensor.light() < 0.30D) {
            allow(mask, PipAction.LIGHT_UP);
        }
        if (sensor.dropsNearby() >= 1) {
            allow(mask, PipAction.FETCH_ITEM);
        }
        if (!sensor.onGround()) {
            allow(mask, PipAction.WARN_FALL);
        }
        if (sensor.air() < 0.55D) {
            allow(mask, PipAction.WARN_DROWNING);
        }
        if (sensor.underground() && sensor.yLevel() < 40) {
            allow(mask, PipAction.COMMENT_MINING);
        }
        if (sensor.transactions() >= 4) {   // matches the simulator's gluttony threshold
            allow(mask, PipAction.COMMENT_GLOUTONY);
            if (sensor.trust() < 35) {
                allow(mask, PipAction.STEAL_COIN_TAX);
            }
        }
        if (sensor.friendNearby()) {
            allow(mask, PipAction.SOCIAL_GREET);
        }
        if (sensor.daysSinceFriend() > 1.5D) {
            allow(mask, PipAction.COMMENT_MISSING_FRIEND);
        }
        if (sensor.trust() > 75 && sensor.affection() > 75 && sensor.activeHours() > 80.0D) {
            allow(mask, PipAction.SOULBOND_ACKNOWLEDGE);
        }
        return mask;
    }

    private void allow(float[] mask, PipAction action) {
        mask[action.ordinal()] = 1.0F;
    }

    /** The rule-based instincts, used when the brain is unavailable or unsure. */
    private Decision instincts(Player player, WorldSensor sensor) {
        if (sensor.stamina() < 0.12D && sensor.sprinting()) {
            return perform(player, sensor, PipAction.WARN_EXHAUSTION, "rule: stamina");
        }
        if (sensor.plagueStage() >= 2 && sensor.health() < 0.6D) {
            return perform(player, sensor, PipAction.CURE_PLAGUE, "rule: plague");
        }
        if (sensor.hostiles() >= 4) {
            double strength = sensor.health() * 0.6D + sensor.stamina() * 0.4D;
            return perform(player, sensor, strength > 0.5D ? PipAction.COMBAT_SUPPORT : PipAction.TACTICAL_RETREAT,
                    "rule: swarm");
        }
        if (sensor.underground() && sensor.light() < 0.3D) {
            return perform(player, sensor, PipAction.LIGHT_UP, "rule: darkness");
        }
        if (!sensor.onGround()) {
            return perform(player, sensor, PipAction.WARN_FALL, "rule: falling");
        }
        return null;
    }

    // ---- effects -------------------------------------------------------------------------

    private Decision perform(Player player, WorldSensor sensor, PipAction action, String reason) {
        switch (action) {
            case HEAL_URGENT -> healUrgent(player, sensor);
            case REFUSE_HEAL -> {
                speak(player, "critical_alone", PipVoice.INSULT);
            }
            case WARN_EXHAUSTION -> {
                player.setSprinting(false);
                player.addPotionEffect(new PotionEffect(PotionEffectType.SLOWNESS, 60, 0, true, false, true));
                vitality.restore(player, 20.0D);
                speak(player, "exhausted_sprint", PipVoice.EXHAUSTED);
            }
            case CURE_PLAGUE -> curePlague(player);
            case COMBAT_SUPPORT -> {
                player.addPotionEffect(new PotionEffect(PotionEffectType.STRENGTH, 160, 0, true, false, true));
                player.addPotionEffect(new PotionEffect(PotionEffectType.SPEED, 160, 0, true, false, true));
                particles(player, Particle.ANGRY_VILLAGER, 18);
                speak(player, "mob_swarm", PipVoice.ANGRY);
            }
            case TACTICAL_RETREAT -> {
                player.addPotionEffect(new PotionEffect(PotionEffectType.RESISTANCE, 120, 1, true, false, true));
                player.addPotionEffect(new PotionEffect(PotionEffectType.INVISIBILITY, 100, 0, true, false, true));
                particles(player, Particle.SMOKE, 14);
                speak(player, "critical_mobs", PipVoice.ANGRY);
            }
            case LIGHT_UP -> {
                player.addPotionEffect(new PotionEffect(PotionEffectType.NIGHT_VISION, 400, 0, true, false, true));
                particles(player, Particle.END_ROD, 8);
            }
            case FETCH_ITEM -> fetch(player);
            case WARN_FALL -> {
                if (sensor.health() < 0.45D) {
                    player.addPotionEffect(new PotionEffect(PotionEffectType.SLOW_FALLING, 200, 0, true, false, true));
                    speak(player, "critical_alone", PipVoice.EXHAUSTED);
                }
                particles(player, Particle.CLOUD, 6);
            }
            case WARN_DROWNING -> {
                player.addPotionEffect(new PotionEffect(PotionEffectType.WATER_BREATHING, 200, 0, true, false, true));
                particles(player, Particle.BUBBLE_COLUMN_UP, 10);
                if (sensor.air() < 0.2D) {
                    speak(player, "critical_alone", PipVoice.EXHAUSTED);
                }
            }
            case COMMENT_MINING -> speak(player, "dialogue_pool_mining_specific", PipVoice.ANNOYED);
            case COMMENT_GLOUTONY -> speak(player, "dialogue_pool_annoyed_transaction", PipVoice.ANNOYED);
            case STEAL_COIN_TAX -> speak(player, "dialogue_pool_cynical_punishment", PipVoice.CYNICAL);
            case SOCIAL_GREET -> speak(player, "dialogue_pool_proud_social", PipVoice.PROUD);
            case COMMENT_MISSING_FRIEND -> speak(player, "dialogue_pool_lonely_friend", PipVoice.LONELY);
            case SOULBOND_ACKNOWLEDGE -> speak(player, "dialogue_pool_soulbond_rare", PipVoice.SOULBOND);
            case IDLE_CHATTER -> speak(player, "idle", PipVoice.TALK);
            case SILENT -> particles(player, Particle.HAPPY_VILLAGER, 4);
            default -> {
                return null;
            }
        }
        return new Decision(action, reason);
    }

    private void healUrgent(Player player, WorldSensor sensor) {
        if (sensor.hostiles() > 0) {
            player.addPotionEffect(new PotionEffect(PotionEffectType.REGENERATION, 100, 1, true, false, true));
            player.addPotionEffect(new PotionEffect(PotionEffectType.RESISTANCE, 100, 0, true, false, true));
            particles(player, Particle.HEART, 14);
            speak(player, "critical_mobs", PipVoice.ANGRY);
        } else if (sensor.friendNearby()) {
            player.addPotionEffect(new PotionEffect(PotionEffectType.ABSORPTION, 200, 1, true, false, true));
            particles(player, Particle.GLOW, 18);
            speak(player, "critical_players", PipVoice.ANGRY);
        } else {
            player.getWorld().dropItemNaturally(player.getLocation(), new ItemStack(Material.COOKED_BEEF, 2));
            player.addPotionEffect(new PotionEffect(PotionEffectType.SATURATION, 80, 0, true, false, true));
            speak(player, "critical_alone", PipVoice.EXHAUSTED);
        }
    }

    private void curePlague(Player player) {
        player.getWorld().dropItemNaturally(player.getLocation(), createTonic());
        vitality.cureStage(player);
        particles(player, Particle.SPORE_BLOSSOM_AIR, 16);
        speak(player, "plague", PipVoice.EXHAUSTED);
    }

    /** Pip picking things up for the owner - only items it can actually carry. */
    private void fetch(Player player) {
        double radius = 6.0D;
        for (org.bukkit.entity.Entity entity : player.getNearbyEntities(radius, radius, radius)) {
            if (!(entity instanceof org.bukkit.entity.Item drop) || drop.getPickupDelay() > 0) {
                continue;
            }
            ItemStack stack = drop.getItemStack();
            if (stack.getType().isAir()) {
                continue;
            }
            if (player.getInventory().addItem(stack.clone()).isEmpty()) {
                drop.remove();
                particles(player, Particle.HAPPY_VILLAGER, 3);
            }
            return;
        }
    }

    private ItemStack createTonic() {
        ItemStack item = new ItemStack(Material.POTION);
        ItemMeta meta = item.getItemMeta();
        if (meta instanceof PotionMeta potionMeta) {
            potionMeta.displayName(Text.mm("<green>Herbal Tonic</green>"));
            potionMeta.lore(List.of(Text.mm("<gray>Drink to cure one plague stage.</gray>")));
            potionMeta.getPersistentDataContainer().set(tonicKey, PersistentDataType.BYTE, (byte) 1);
            item.setItemMeta(potionMeta);
        }
        return item;
    }

    private void particles(Player player, Particle particle, int count) {
        Location at = player.getLocation().add(0, 1, 0);
        player.getWorld().spawnParticle(particle, at, count, 0.5D, 0.6D, 0.5D, 0.02D);
    }

    private void speak(Player player, String context, PipVoice voice) {
        // Goes through the manager so the embedded speech policy is tried first and the
        // dialogue file is only the fallback.
        manager.say(player, context, voice);
    }

    /** What Pip decided, and why - surfaced by {@code /pip why}. */
    public record Decision(PipAction action, String reason) {
    }
}
