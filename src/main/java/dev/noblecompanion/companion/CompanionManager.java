package dev.noblecompanion.companion;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import net.kyori.adventure.text.Component;

import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.Particle;
import org.bukkit.Sound;
import org.bukkit.World;
import org.bukkit.attribute.Attribute;
import org.bukkit.attribute.AttributeInstance;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Allay;
import org.bukkit.entity.Item;
import org.bukkit.entity.Mob;
import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;
import org.bukkit.potion.PotionEffect;
import org.bukkit.potion.PotionEffectType;
import org.bukkit.scheduler.BukkitTask;
import org.bukkit.util.Vector;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.ai.PipConstrainedDecoder;
import dev.noblecompanion.ai.PipEmotionEngine;
import dev.noblecompanion.ai.PipEmotionTag;
import dev.noblecompanion.ai.PipSpeechInference;
import dev.noblecompanion.api.CompanionAbility;
import dev.noblecompanion.api.CompanionMode;
import dev.noblecompanion.bridge.ProfessionsBridge;
import dev.noblecompanion.bridge.VitalityBridge;
import dev.noblecompanion.config.CompanionSettings;
import dev.noblecompanion.data.CompanionData;
import dev.noblecompanion.data.CompanionStore;
import dev.noblecompanion.dialogue.TsundereDialogueSystem;
import dev.noblecompanion.util.Text;

/** Lifecycle, movement, animation and owner-only presentation for Pip. */
public final class CompanionManager {

    private static final String USE_PERMISSION = "noblecompanion.use";

    private final NobleCompanion plugin;
    private final CompanionSettings settings;
    private final CompanionStore store;
    private final VitalityBridge vitality;
    private final ProfessionsBridge professions;
    private final TsundereDialogueSystem dialogue;
    private final PipEntityController entities;
    private final PipFlightController flight = new PipFlightController();
    private final PipConditionSense conditionSense = new PipConditionSense();
    private final PipAnimation animation = new PipAnimation();
    private final PipRig rig = new PipRig();
    private final PipContact contact;
    private final Map<UUID, PipFlightController.Intent> intents = new ConcurrentHashMap<>();
    private final Map<UUID, Long> intentUntil = new ConcurrentHashMap<>();
    private final Map<String, Long> cooldowns = new ConcurrentHashMap<>();

    private final Set<UUID> frozen = new HashSet<>();
    private final Random random = new Random();
    private BukkitTask task;
    private long ticks;
    private PipBrainScheduler brainRef;
    private PipSpeechInference speech;

    public CompanionManager(NobleCompanion plugin, CompanionSettings settings, CompanionStore store,
                            VitalityBridge vitality, ProfessionsBridge professions,
                            TsundereDialogueSystem dialogue) {
        this.plugin = plugin;
        this.settings = settings;
        this.store = store;
        this.vitality = vitality;
        this.professions = professions;
        this.dialogue = dialogue;
        this.entities = new PipEntityController(plugin);
        this.contact = new PipContact(plugin);
        // Memory survives restarts: who this player is, what they survived, what she has said.
        this.memory = new PipMemory(plugin);
        this.memory.load();
    }

    public void start() {
        stop();
        task = Bukkit.getScheduler().runTaskTimer(plugin, this::tick, 0L, 2L);
    }

    public void stop() {
        // Save before the caches are dropped: the memory map holds the only copy of what these
        // players lived through, and stop() is the last reliable point before shutdown.
        memory.save();
        if (task != null) {
            task.cancel();
            task = null;
        }
        entities.removeAll();
        rig.removeAll();
        flight.clear();
        animation.clear();
        intents.clear();
        intentUntil.clear();
        cooldowns.clear();

        frozen.clear();
    }

    public void restoreOnline() {
        for (Player player : Bukkit.getOnlinePlayers()) {
            CompanionData data = data(player);
            if (data.active() && !data.disabled() && allowed(player)) {
                spawnEntity(player);
            }
        }
    }

    public void onJoin(Player player) {
        if (!settings.enabled() || settings.disabledWorlds().contains(
                player.getWorld().getName().toLowerCase(Locale.ROOT))) {
            return;
        }
        CompanionData data = data(player);
        if (data.disabled()) {
            return;
        }
        if (!data.welcomed()) {
            firstJoin(player);
            return;
        }
        if (!data.active() || !allowed(player)) {
            return;
        }
        Bukkit.getScheduler().runTaskLater(plugin, () -> {
            if (player.isOnline() && data.active() && !data.disabled()) {
                spawnEntity(player);
            }
        }, 20L);
    }

    public void onQuit(Player player) {
        entities.remove(player.getUniqueId());
        frozen.remove(player.getUniqueId());
        if (player.getWalkSpeed() <= 0.001F) {
            player.setWalkSpeed(0.2F);
        }
        store.saveAsync(data(player), player.getUniqueId());
    }

    public void onDeath(Player player) {
        entities.remove(player.getUniqueId());
        restoreWalkSpeed(player);
    }

    public void onRespawn(Player player) {
        CompanionData data = data(player);
        if (data.active() && !data.disabled() && allowed(player)) {
            Bukkit.getScheduler().runTaskLater(plugin, () -> {
                if (player.isOnline() && data.active() && !data.disabled()) {
                    spawnEntity(player);
                }
            }, 10L);
        }
    }

    public void onChangedWorld(Player player) {
        entities.remove(player.getUniqueId());
        CompanionData data = data(player);
        if (data.active() && !data.disabled() && allowed(player)) {
            Bukkit.getScheduler().runTaskLater(plugin, () -> {
                if (player.isOnline() && data.active() && !data.disabled()) {
                    spawnEntity(player);
                }
            }, 5L);
        }
    }

    /** Freeze, spawn a blocking baby Happy Ghast, and run the private tutorial. */
    public void firstJoin(Player player) {
        CompanionData data = data(player);
        data.active(true);
        data.disabled(false);
        player.setWalkSpeed(0.0F);
        frozen.add(player.getUniqueId());
        Vector front = player.getLocation().getDirection().setY(0.0D);
        if (front.lengthSquared() < 0.01D) {
            front = new Vector(0.0D, 0.0D, 1.0D);
        }
        Location location = player.getLocation().clone().add(front.normalize().multiply(2.0D));
        location.setY(player.getLocation().getY() + 0.35D);
        spawnEntity(player, location, true);
        say(player, "first_join_1", PipVoice.TALK);
        Bukkit.getScheduler().runTaskLater(plugin, () -> {
            if (player.isOnline()) {
                say(player, "first_join_2", PipVoice.THINK);
            }
        }, 60L);
        Bukkit.getScheduler().runTaskLater(plugin, () -> {
            if (player.isOnline()) {
                say(player, "first_join_3", PipVoice.ANGRY);
            }
        }, 120L);
        Bukkit.getScheduler().runTaskLater(plugin, () -> {
            if (!player.isOnline()) {
                return;
            }
            say(player, "first_join_4", PipVoice.HAPPY);
            data.welcomed(true);
            store.saveAsync(data, player.getUniqueId());
            restoreWalkSpeed(player);
            entities.setCollidable(player, false);
            if (player.hasPermission("nobleprofessions.jobs")) {
                player.performCommand("jobs");
            }
        }, 180L);
    }

    public boolean summon(Player player) {
        if (!settings.enabled()) {
            Text.send(player, "<red>The companion system is disabled.</red>");
            return false;
        }
        if (!player.hasPermission(USE_PERMISSION)) {
            Text.send(player, "<red>You cannot summon a companion.</red>");
            return false;
        }
        if (settings.disabledWorlds().contains(player.getWorld().getName().toLowerCase(Locale.ROOT))) {
            Text.send(player, "<red>Pip cannot follow you into this world.</red>");
            return false;
        }
        CompanionData data = data(player);
        data.disabled(false);
        data.active(true);
        if (spawnEntity(player)) {
            store.saveAsync(data, player.getUniqueId());
            intents.put(player.getUniqueId(), restingIntent(data.mode()));
            Text.send(player, "<gradient:#9be15d:#00e3ae>" + safeName(data.name())
                    + " flutters to your side.</gradient>");
            return true;
        }
        data.active(false);
        return false;
    }

    public void dismiss(Player player) {
        CompanionData data = data(player);
        data.active(false);
        entities.remove(player.getUniqueId());
        flight.forget(player.getUniqueId());
        animation.forget(player.getUniqueId());
        rig.remove(player.getUniqueId());
        intents.remove(player.getUniqueId());
        store.saveAsync(data, player.getUniqueId());
        player.playSound(player.getLocation(), Sound.ENTITY_HAPPY_GHAST_DEATH, 0.4F, 1.6F);
        Text.send(player, "<gray>" + safeName(data.name()) + " fades away until you call again.</gray>");
    }

    public void dismissSilently(Player player) {
        entities.remove(player.getUniqueId());
    }

    public void disable(Player player) {
        CompanionData data = data(player);
        data.disabled(true);
        data.active(false);
        entities.remove(player.getUniqueId());
        store.saveAsync(data, player.getUniqueId());
        Text.send(player, "<gray>Pip vanishes with a huff. <white>/pip enable</white> calls them back.</gray>");
    }

    public void enable(Player player) {
        CompanionData data = data(player);
        data.disabled(false);
        data.active(true);
        if (spawnEntity(player)) {
            store.saveAsync(data, player.getUniqueId());
            Text.send(player, "<green>Pip returns, pretending they were never gone.</green>");
        } else {
            data.active(false);
            store.saveAsync(data, player.getUniqueId());
            Text.send(player, "<red>Pip could not return here.</red>");
        }
    }

    /** Lets the brain scheduler report its state through the command layer. */
    public void attachBrain(PipBrainScheduler brain) {
        this.brainRef = brain;
    }

    public void attachSpeech(PipSpeechInference speech) {
        this.speech = speech;
    }

    /** Current ten drives, or {@code null} before the scheduler has thought about this player. */
    public double[] driveSnapshot(Player player) {
        return brainRef == null ? null : brainRef.driveSnapshot(player);
    }

    /**
     * One line from the embedded speech policy, or {@code null} when the model is unavailable.
     * Kept separate from {@link #say} so the chat listener and the decision engine share exactly
     * the same fallback behaviour.
     */
    public String modelLine(Player player, String context) {
        if (speech == null || !speech.healthy()) {
            return null;
        }
        double[] snapshot = driveSnapshot(player);
        float[] drives = null;
        if (snapshot != null) {
            drives = new float[10];
            for (int i = 0; i < drives.length && i < snapshot.length; i++) {
                drives[i] = (float) snapshot[i];
            }
        }
        return speech.speak(drives, context);
    }

    /**
     * Sets how Pip should move. The brain calls this after deciding what to do, so motion is
     * the visible half of the decision: a companion that says "you are bleeding" while
     * hovering serenely in place reads as broken.
     */
    public void setIntent(Player player, PipFlightController.Intent intent) {
        setIntent(player, intent, 0L);
    }

    public void setIntent(Player player, PipFlightController.Intent intent, long holdMillis) {
        if (player == null || intent == null) {
            return;
        }
        intents.put(player.getUniqueId(), intent);
        intentUntil.put(player.getUniqueId(),
                holdMillis <= 0L ? 0L : System.currentTimeMillis() + holdMillis);
    }

    public PipFlightController.Intent intent(Player player) {
        return intents.getOrDefault(player.getUniqueId(), PipFlightController.Intent.FOLLOW);
    }

    /** What Pip's body is doing, for {@code /pip why}. */
    public String movementStatus(Player player) {
        return flight.describe(player.getUniqueId());
    }

    /** The clip Pip's body is currently performing, for {@code /pip why}. */
    public String animationStatus(Player player) {
        return animation.describe(player.getUniqueId());
    }

    /** The intent Pip's current stance implies when nothing urgent is happening. */
    public PipFlightController.Intent restingIntentFor(Player player) {
        return restingIntent(data(player).mode());
    }

    /** The intent a stance implies when nothing urgent is happening. */
    private PipFlightController.Intent restingIntent(CompanionMode mode) {
        return switch (mode) {
            case FOLLOW -> PipFlightController.Intent.FOLLOW;
            case STAY -> PipFlightController.Intent.HOLD;
            case WANDER -> PipFlightController.Intent.WANDER;
        };
    }

    private double speedFor(PipFlightController.Intent intent) {
        return switch (intent) {
            case HOLD -> 0.0D;
            case ALERT -> settings.followSpeed() * 2.1D;
            case PROTECT -> settings.followSpeed() * 1.5D;
            case RETREAT -> settings.followSpeed() * 1.8D;
            case PLAY -> settings.followSpeed() * 1.3D;
            case DEJECTED -> settings.followSpeed() * 0.55D;
            case WANDER, ORBIT -> settings.followSpeed() * 0.8D;
            case FOLLOW -> settings.followSpeed();
        };
    }

    public String brainStatus() {
        return brainRef == null ? "not started" : brainRef.brainStatus();
    }

    public String lastDecision(Player player) {
        return brainRef == null ? "not started" : brainRef.lastDecision(player);
    }

    public boolean isActive(Player player) {
        CompanionData data = data(player);
        return data.active() && !data.disabled() && companion(player) != null;
    }

    public CompanionData data(Player player) {
        return store.get(player.getUniqueId());
    }

    public Allay companion(Player player) {
        return entities.companion(player);
    }

    public boolean isTracked(UUID entityId) {
        return entities.isTracked(entityId);
    }

    public boolean isCompanion(Entity entity) {
        return entities.isCompanion(entity);
    }

    public boolean isOwnedBy(Player player, Entity entity) {
        return entities.isOwnedBy(player, entity);
    }

    public void purgeOrphans() {
        entities.purgeOrphans();
    }

    public void purgeLoaded(List<Entity> entities) {
        this.entities.purgeLoaded(entities);
    }

    public boolean setMode(Player player, CompanionMode mode) {
        CompanionData data = data(player);
        data.mode(mode);
        store.saveAsync(data, player.getUniqueId());
        // The owner's stance decides Pip's resting intent; the brain overlays urgency on top.
        intents.put(player.getUniqueId(), switch (mode) {
            case FOLLOW -> PipFlightController.Intent.FOLLOW;
            case STAY -> PipFlightController.Intent.HOLD;
            case WANDER -> PipFlightController.Intent.WANDER;
        });
        Text.send(player, "<gray>" + safeName(data.name()) + " will now <white>"
                + mode.display().toLowerCase(Locale.ROOT) + "</white>.</gray>");
        return true;
    }

    public void rename(Player player, String name) {
        CompanionData data = data(player);
        data.name(safeName(name));
        store.saveAsync(data, player.getUniqueId());
        Allay ghast = companion(player);
        if (ghast != null) {
            ghast.customName(displayName(data.name()));
        }
        Text.send(player, "<gray>Your companion is now called <white>"
                + safeName(data.name()) + "</white>.</gray>");
    }

    public boolean setAbility(Player player, CompanionAbility ability, boolean enabled) {
        CompanionData data = data(player);
        data.ability(ability, enabled);
        store.saveAsync(data, player.getUniqueId());
        Text.send(player, "<gray>" + ability.key() + " <white>"
                + (enabled ? "enabled" : "disabled") + "</white>.</gray>");
        return true;
    }

    public boolean toggleAbility(Player player, CompanionAbility ability) {
        CompanionData data = data(player);
        return setAbility(player, ability, !data.ability(ability));
    }

    public List<String> abilities(Player player) {
        CompanionData data = data(player);
        List<String> values = new ArrayList<>();
        for (CompanionAbility ability : CompanionAbility.values()) {
            values.add(ability.key() + "=" + data.ability(ability));
        }
        return values;
    }

    public void say(Player player, String context, PipVoice voice) {
        playVoice(player, voice);
        String line = modelLine(player, context);
        if (line == null || line.isBlank()) {
            dialogue.send(player, context);
        } else {
            Text.send(player, "<gray><bold>Pip</bold>:</gray> " + line);
        }
        Particle particle = switch (context.toLowerCase(Locale.ROOT)) {
            case "critical_mobs", "critical_players", "plague", "mob_swarm" -> Particle.SMOKE;
            case "first_join_4", "job_level_up" -> Particle.FIREWORK;
            case "idle", "first_join_2" -> Particle.CHERRY_LEAVES;
            default -> Particle.NOTE;
        };
        Allay ghast = companion(player);
        Location at = ghast == null ? player.getLocation().add(0, 1, 0) : ghast.getLocation().add(0, 0.6, 0);
        player.getWorld().spawnParticle(particle, at, 8, 0.35D, 0.35D, 0.35D, 0.01D);
    }

    /**
     * Plays one of Pip's voice cues.
     *
     * <p>Pip's own voice is never altered by status effects. NobleVitality is a plugin about the
     * *player* - her plague stage, her stamina - and Pip is not a player, so nothing about that
     * system can affect Pip's body. An earlier version dropped Pip's pitch when the owner was
     * infected; that was a modelling error, not a feature. The owner's plague is something Pip
     * *notices and worries about* (it raises her vigilance and protectiveness), never something
     * that changes her.
     */
    /**
     * Handles one right-click on Pip.
     *
     * <p>Every click is counted. What she does about it comes from her contact history, her drives
     * and the world, so the same gesture can be welcome, urgent, or the last straw.
     */
    public PipContact.Reaction onTouched(Player player) {
        PipContact.Context context = contact.sense(player);
        double[] drives = brainRef != null ? brainRef.driveSnapshot(player) : null;
        double irritation = drives != null ? drives[3] : 0.10D;
        double attention = drives != null ? drives[4] : 0.35D;
        double attachment = drives != null ? drives[0] : 0.40D;
        double fatigue = drives != null ? drives[7] : 0.15D;
        double patience = drives != null && drives.length > 8 ? drives[8] : 0.60D;

        PipContact.Reaction reaction = contact.choose(player, context, irritation, fatigue,
                patience, attachment, attention);
        PipContact.ReactionSpec spec = contact.spec(reaction);

        PipVoice voice = switch (reaction) {
            case PLEASED, TENDER, GIFT_GLAD, SOULBOND -> PipVoice.HAPPY;
            case PESTERED, HUSH -> PipVoice.ANNOYED;
            case PUSHED -> PipVoice.ANGRY;
            case SNAPPED, RECOIL -> PipVoice.INSULT;
            case EXHAUSTED_FLINCH -> PipVoice.EXHAUSTED;
            case PROUD -> PipVoice.PROUD;
            case AFK_SIGH, ASLEEP_HUSH -> PipVoice.TALK;
            default -> PipVoice.THINK;
        };
        playVoice(player, voice);
        dialogue.send(player, spec.dialogue());

        // Topic comes from the player's real condition, not from the reaction alone: a poke while
        // bleeding is about the bleeding, a poke in the dark is about the dark.
        PipConditionSense.Detected condition = conditionSense.sense(player);
        plugin.getLogger().fine("Pip contact topic: " + condition.conditionKey()
                + " (" + condition.detail() + ")");

        // The body answers too: a snapped Pip recoils, a pleased one spins.
        setIntent(player, switch (reaction) {
            case PUSHED, SNAPPED, RECOIL -> PipFlightController.Intent.RETREAT;
            case PLEASED, TENDER, GIFT_GLAD, SOULBOND -> PipFlightController.Intent.PLAY;
            case PROUD -> PipFlightController.Intent.PLAY;
            case URGENT -> PipFlightController.Intent.ALERT;
            case EXHAUSTED_FLINCH -> PipFlightController.Intent.DEJECTED;
            default -> PipFlightController.Intent.ORBIT;
        }, 2_500L);
        return reaction;
    }

    /** Long-term memory of this owner: situations, lines, mood. Shared by every speech path. */
    private final PipMemory memory;

    public PipMemory memory() {
        return memory;
    }

    /** Contact history, for {@code /pip why}. */
    public String contactStatus(Player player) {
        return contact.describe(player);
    }

    /** How often her own words are being used rather than templates. */
    public String speechStatus() {
        return speechGate == null ? "not started" : speechGate.stats();
    }

    /** Current emotional state. */
    public String emotionStatus(Player player) {
        return emotionsRef == null ? "not started" : emotionsRef.describe(player.getUniqueId());
    }

    private PipConstrainedDecoder speechGate;
    private PipSpeechInference speechModel;
    private dev.noblecompanion.ai.PipBpeSpeech bpeModel;

    /** Installs the BPE model, which takes priority over the frame policy when healthy. */
    public void attachBpeSpeech(dev.noblecompanion.ai.PipBpeSpeech model) {
        this.bpeModel = model;
    }

    /**
     * Says something in her own words, gated for coherence.
     *
     * <p>The BPE model is preferred because it produces whole words from an 8,000-token
     * vocabulary; the frame policy is a fallback. Whichever runs, the output passes through the
     * same gate, and a template is the last resort.
     */
    public String speakGenerated(Player player, String category, String context, String template) {
        if (speechGate == null) {
            return template;
        }
        float[] drives = brainRef != null ? brainRef.driveVector(player) : null;

        if (bpeModel != null && bpeModel.healthy() && drives != null) {
            PipConstrainedDecoder.Line line = speechGate.produce(category, context, () -> {
                String text = bpeModel.speak(drives, 0.75F);
                if (text == null || text.isBlank()) {
                    return null;
                }
                // The BPE model has no calibrated per-line confidence the way the frame policy
                // does, so it is given the floor value and judged purely on coherence. That is
                // the honest arrangement: coherence is what the gate can actually measure here.
                return new PipConstrainedDecoder.Raw(text, 1.0D);
            }, () -> template);
            return line.text();
        }

        if (speechModel != null) {
            return speechGate.speak(category, drives, context, speechModel, () -> template).text();
        }
        return template;
    }
    private PipEmotionEngine emotionsRef;

    /** Installs the speech gate and the model it guards. */
    public void attachSpeechGate(PipConstrainedDecoder gate, PipSpeechInference model) {
        this.speechGate = gate;
        this.speechModel = model;
    }

    /** Installs the emotional engine. */
    public void attachEmotions(PipEmotionEngine emotions) {
        this.emotionsRef = emotions;
    }

    /**
     * Mentions an absent friend.
     *
     * <p>Her own words are attempted first, guarded by the coherence gate; if the model cannot
     * produce something usable she falls back to a line that states the fact plainly. Either way
     * the player learns something true about who Pip remembers.
     */
    public void mentionMissing(FriendTracker.MissingFriend missing) {
        Player owner = missing.owner();
        if (owner == null || !owner.isOnline()) {
            return;
        }
        String template = String.format("Haven't seen %s in %.1f days. Fight or busy. Whatever.",
                missing.friend().name(), missing.days());
        String line = template;
        if (speechGate != null && speechModel != null) {
            float[] drives = brainRef != null ? brainRef.driveVector(owner) : null;
            PipConstrainedDecoder.Line produced = speechGate.speak("missing_friend", drives,
                    "missing_friend", speechModel, () -> template);
            line = produced.text();
        }
        Text.send(owner, "<gradient:#9be15d:#00e3ae>Pip</gradient> <gray>»</gray> <white>"
                + PipEmotionTag.strip(line) + "</white>");
        playEmotionMotion(owner, line);
        playVoice(owner, PipVoice.LONELY);
    }

    /**
     * Performs the body motion that matches the emotion marker on a line.
     *
     * <p>The marker is how her words and her body stay in agreement: the model writes
     * {@code **shy** ...don't look at me}, the text is shown without the marker, and this turns
     * the marker into a real movement - turning away, spinning, sagging. It is never just a
     * particle; the flight controller receives an actual intent and speed.
     */
    public void playEmotionMotion(Player player, String line) {
        PipEmotionTag.Motion motion = PipEmotionTag.actionFor(line);
        if (motion == null || player == null) {
            return;
        }
        PipFlightController.Intent intent = switch (motion.name()) {
            case "dive", "shiver" -> PipFlightController.Intent.ALERT;
            case "sag", "drift_slow", "hover_low" -> PipFlightController.Intent.DEJECTED;
            case "spin", "orbit_slow", "flit" -> PipFlightController.Intent.PLAY;
            case "turn_away" -> PipFlightController.Intent.RETREAT;
            case "hover_close" -> PipFlightController.Intent.PROTECT;
            default -> PipFlightController.Intent.ORBIT;
        };
        setIntent(player, intent, motion.durationTicks() * 50L);

        Allay ghast = companion(player);
        if (ghast != null && !"NONE".equals(motion.particle())) {
            try {
                Particle particle = Particle.valueOf(motion.particle());
                ghast.getWorld().spawnParticle(particle, ghast.getLocation().add(0, 0.6, 0),
                        6, 0.3D, 0.3D, 0.3D, 0.01D);
            } catch (IllegalArgumentException ignored) {
                // A particle name that does not exist on this server version is cosmetic only.
            }
        }
    }

    public void playVoice(Player player, PipVoice voice) {
        player.playSound(player.getLocation(), voice.sound(), voice.volume(), voice.pitch());
    }

    public void playHurt(Player player) {
        Allay ghast = companion(player);
        if (ghast != null) {
            ghast.playHurtAnimation(0.0F);
            ghast.getWorld().spawnParticle(Particle.SMOKE, ghast.getLocation().add(0, 0.5, 0),
                    8, 0.3D, 0.3D, 0.3D, 0.01D);
        }
    }

    private void tick() {
        if (!settings.enabled()) {
            return;
        }
        ticks++;
        for (Player player : Bukkit.getOnlinePlayers()) {
            CompanionData data = data(player);
            if (!data.active() || data.disabled()) {
                if (companion(player) != null) {
                    entities.remove(player.getUniqueId());
                }
                continue;
            }
            if (!allowed(player)) {
                entities.remove(player.getUniqueId());
                continue;
            }
            Allay ghast = companion(player);
            if (ghast == null) {
                if (settings.autoRespawn()) {
                    spawnEntity(player);
                }
                continue;
            }
            if (!ghast.getWorld().equals(player.getWorld())) {
                entities.remove(player.getUniqueId());
                spawnEntity(player);
                continue;
            }
            // An urgent intent holds until its timer expires, then Pip relaxes to its stance.
            // Starting each tick from restingIntent would undo the brain's decision two ticks
            // after it was made.
            PipFlightController.Intent intent = intents.get(player.getUniqueId());
            if (intent == null || System.currentTimeMillis() >= intentUntil.getOrDefault(
                    player.getUniqueId(), 0L)) {
                intent = restingIntent(data.mode());
                intents.put(player.getUniqueId(), intent);
            }
            flight.tick(ghast, player, intent, speedFor(intent), settings.followDistance());
            animate(ghast, player);
            if (ticks % 10L == 0L) {
                ghast.lookAt(player.getEyeLocation(), 25.0F, 25.0F);
            }
            if (ticks % 60L == 0L) {
                ambient(ghast, player);
            }
            abilities(ghast, player, data);
        }
    }

    private boolean spawnEntity(Player player) {
        return spawnEntity(player, safeLocation(player), false);
    }

    /**
     * Drives Pip's body.
     *
     * <p>Every tick the animation layer samples a keyframed pose and the rig applies it to the
     * display parts riding on Pip. The clip is chosen from the drive state, so the body always
     * agrees with the voice: a Pip who is afraid shivers, one who is indignant puffs up, one who
     * is exhausted sags. This is cosmetic only - it never touches gameplay state.
     */
    private void animate(Allay ghast, Player player) {
        PipFlightController.Intent intent = intent(player);
        boolean flinched = intent == PipFlightController.Intent.RETREAT;

        // Defaults describe a neutral, healthy Pip if the drive brain is not wired yet.
        double vigilance = 0.25;
        double fatigue = 0.15;
        double confidence = 0.45;
        double irritation = 0.10;
        double attachment = 0.40;
        double curiosity = 0.55;
        double protectiveness = 0.50;
        if (brainRef != null) {
            double[] d = brainRef.driveSnapshot(player);
            if (d != null && d.length >= 8) {
                attachment = d[0];
                protectiveness = d[1];
                vigilance = d[2];
                irritation = d[3];
                confidence = d[5];
                curiosity = d[6];
                fatigue = d[7];
            }
        }

        PipAnimation.Clip clip = animation.chooseClip(vigilance, fatigue, confidence,
                irritation, attachment, curiosity, protectiveness, flinched);
        // An agitated creature moves faster; an exhausted one slower.
        double speed = 1.0 + (vigilance - 0.25) * 1.2 - fatigue * 0.6;
        double amplitude = 0.6 + vigilance * 0.9;
        animation.play(player.getUniqueId(), clip, speed, amplitude);

        PipAnimation.Pose pose = animation.sample(player.getUniqueId());
        rig.apply(player.getUniqueId(), ghast.getLocation(), pose);
        if (ticks % 4L == 0L) {
            rig.accent(clip, ghast.getLocation().add(0, 0.6, 0));
        }
    }

    private boolean spawnEntity(Player player, Location location, boolean blocking) {
        CompanionData data = data(player);
        Allay ghast = entities.spawn(player, location, safeName(data.name()), blocking);
        if (ghast == null) {
            return false;
        }
        rig.build(player, ghast);
        player.getWorld().spawnParticle(Particle.CHERRY_LEAVES, ghast.getLocation().add(0, 0.8, 0),
                12, 0.4D, 0.4D, 0.4D, 0.02D);
        player.playSound(player.getLocation(), Sound.ENTITY_HAPPY_GHAST_AMBIENT, 0.6F, 1.4F);
        return true;
    }



    private void ambient(Allay ghast, Player player) {
        player.spawnParticle(Particle.CHERRY_LEAVES, ghast.getLocation().add(0, 0.8, 0),
                3, 0.35D, 0.2D, 0.35D, 0.0D);
    }

    private void abilities(Allay ghast, Player player, CompanionData data) {
        if (data.ability(CompanionAbility.FETCH)
                && ready(player, "fetch", settings.pickupInterval() * 50L)) {
            fetch(ghast, player);
        }
        if (data.ability(CompanionAbility.LIGHT)
                && ghast.getLocation().distanceSquared(player.getLocation()) <= 256.0D
                && player.getWorld().getBlockAt(player.getLocation()).getLightLevel()
                < settings.lightThreshold()
                && ready(player, "light", 5_000L)) {
            player.addPotionEffect(new PotionEffect(PotionEffectType.NIGHT_VISION,
                    settings.lightDuration(), 0, true, false, true));
            ghast.getWorld().spawnParticle(Particle.END_ROD, ghast.getLocation().add(0, 0.4, 0),
                    6, 0.3D, 0.3D, 0.3D, 0.01D);
        }
        if (data.ability(CompanionAbility.HEAL)) {
            AttributeInstance maxHealth = player.getAttribute(Attribute.MAX_HEALTH);
            double max = maxHealth == null ? 20.0D : maxHealth.getValue();
            if (max > 0.0D && player.getHealth() / max <= settings.healThreshold()
                    && ready(player, "heal", settings.healCooldown() * 1000L)) {
                player.addPotionEffect(new PotionEffect(PotionEffectType.REGENERATION,
                        settings.healDuration(), settings.healAmplifier(), true, false, true));
                ghast.getWorld().spawnParticle(Particle.HEART, player.getLocation().add(0, 2.0, 0),
                        6, 0.4D, 0.4D, 0.4D, 0.01D);
                playVoice(player, PipVoice.HAPPY);
            }
        }
        if (data.ability(CompanionAbility.ALARM) && ready(player, "alarm", settings.alarmCooldown() * 1000L)) {
            for (Entity entity : player.getNearbyEntities(settings.alarmRadius(),
                    settings.alarmRadius() / 2.0D, settings.alarmRadius())) {
                if (entity instanceof Mob mob && player.equals(mob.getTarget())) {
                    Text.actionBar(player, "<red>A hostile is hunting you.</red>");
                    playVoice(player, PipVoice.ANGRY);
                    break;
                }
            }
        }
        if (data.ability(CompanionAbility.SOOTHE) && vitality.available()
                && ready(player, "soothe", settings.sootheInterval() * 50L)) {
            vitality.restore(player, settings.sootheAmount());
        }
    }

    private void fetch(Allay ghast, Player player) {
        double radius = settings.pickupRadius();
        for (Entity entity : ghast.getWorld().getNearbyEntities(ghast.getLocation(), radius, radius, radius,
                candidate -> candidate instanceof Item item && item.getPickupDelay() <= 0)) {
            Item drop = (Item) entity;
            ItemStack stack = drop.getItemStack();
            if (stack.getType().isAir()) {
                continue;
            }
            Map<Integer, ItemStack> leftover = player.getInventory().addItem(stack.clone());
            if (leftover.isEmpty()) {
                drop.remove();
                ghast.getWorld().spawnParticle(Particle.HAPPY_VILLAGER, ghast.getLocation().add(0, 0.4, 0),
                        4, 0.2D, 0.2D, 0.2D, 0.01D);
                player.playSound(player.getLocation(), Sound.ENTITY_HAPPY_GHAST_AMBIENT, 0.3F, 1.7F);
            } else {
                var iterator = leftover.values().iterator();
                drop.setItemStack(iterator.next());
                while (iterator.hasNext()) {
                    drop.getWorld().dropItemNaturally(drop.getLocation(), iterator.next());
                }
            }
        }
    }

    private boolean ready(Player player, String key, long cooldownMillis) {
        String id = player.getUniqueId() + ":" + key;
        long now = System.currentTimeMillis();
        Long until = cooldowns.get(id);
        if (until != null && now < until) {
            return false;
        }
        cooldowns.put(id, now + cooldownMillis);
        return true;
    }

    private Location safeLocation(Player player) {
        Location base = player.getLocation().clone();
        for (int attempt = 0; attempt < 6; attempt++) {
            double x = base.getX() + 0.9D + random.nextDouble() * 1.2D;
            double z = base.getZ() + 0.9D + random.nextDouble() * 1.2D;
            Location candidate = new Location(player.getWorld(), x, base.getY() + 1.2D, z,
                    player.getLocation().getYaw(), 0.0F);
            if (!candidate.getBlock().isSolid() && !candidate.clone().add(0, 1, 0).getBlock().isSolid()) {
                return candidate;
            }
        }
        return base.add(0.0D, 1.5D, 0.0D);
    }

    private Component displayName(String name) {
        return Text.mm("<gradient:#9be15d:#00e3ae>" + safeName(name) + "</gradient>");
    }

    private String safeName(String name) {
        if (name == null) {
            return "Pip";
        }
        String cleaned = name.replaceAll("[^A-Za-z0-9 _-]", "").trim();
        if (cleaned.isEmpty()) {
            cleaned = "Pip";
        }
        int max = settings.maxNameLength();
        return cleaned.length() > max ? cleaned.substring(0, max) : cleaned;
    }

    private boolean allowed(Player player) {
        CompanionData data = data(player);
        return settings.enabled() && !data.disabled() && player.hasPermission(USE_PERMISSION)
                && !settings.disabledWorlds().contains(player.getWorld().getName().toLowerCase(Locale.ROOT));
    }

    private void restoreWalkSpeed(Player player) {
        if (frozen.remove(player.getUniqueId())) {
            player.setWalkSpeed(0.2F);
        }
    }
}
