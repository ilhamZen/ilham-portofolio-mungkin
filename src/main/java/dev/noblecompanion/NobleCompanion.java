package dev.noblecompanion;

import org.bukkit.command.PluginCommand;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.Listener;
import org.bukkit.event.player.PlayerJoinEvent;
import org.bukkit.event.player.PlayerQuitEvent;
import org.bukkit.event.server.PluginEnableEvent;
import org.bukkit.plugin.ServicePriority;
import org.bukkit.plugin.java.JavaPlugin;

import dev.noblecompanion.ai.ActivePlaytimeTracker;
import dev.noblecompanion.ai.AutonomousActionEngine;
import dev.noblecompanion.ai.BehavioralProfileEngine;
import dev.noblecompanion.ai.HierarchicalDialogueEngine;
import dev.noblecompanion.ai.MilestoneEvolutionEngine;
import dev.noblecompanion.ai.MiningPsychologist;
import dev.noblecompanion.ai.PipBpeSpeech;
import dev.noblecompanion.ai.PipBrainInference;
import dev.noblecompanion.ai.PipBpeSpeech;
import dev.noblecompanion.ai.PipConstrainedDecoder;
import dev.noblecompanion.ai.PipV3Runtime;
import dev.noblecompanion.ai.PipEmotionEngine;
import dev.noblecompanion.ai.PipDecisionEngine;
import dev.noblecompanion.ai.PipFeelingTracker;
import dev.noblecompanion.ai.PipLocalTalker;
import dev.noblecompanion.ai.PipSpeechInference;
import dev.noblecompanion.ai.TransactionAccumulator;
import dev.noblecompanion.api.CompanionAPI;
import dev.noblecompanion.api.CompanionAbility;
import dev.noblecompanion.api.CompanionMode;
import dev.noblecompanion.bridge.ProfessionsBridge;
import dev.noblecompanion.bridge.VitalityBridge;
import dev.noblecompanion.command.PipCommand;
import dev.noblecompanion.companion.CompanionManager;
import dev.noblecompanion.companion.FriendTracker;
import dev.noblecompanion.companion.InteractiveDialogueManager;
import dev.noblecompanion.companion.PipBrainScheduler;
import dev.noblecompanion.companion.PipUnpromptedSpeech;

import dev.noblecompanion.config.CompanionSettings;
import dev.noblecompanion.data.CompanionData;
import dev.noblecompanion.data.CompanionStore;
import dev.noblecompanion.dialogue.TsundereDialogueSystem;
import dev.noblecompanion.listener.CompanionListener;

public final class NobleCompanion extends JavaPlugin implements Listener {

    /**
     * Passphrase for the embedded world model. See {@code ml/encrypt_world_model.py} for what
     * this does and does not protect against: it stops the model being read or swapped out of
     * the jar, not a determined operator of the server the plugin runs on.
     */
    private static final String PIP_BRAIN_PASSPHRASE = "NobleCompanion_Pip_Brain_v1_2026";

    private CompanionSettings settings;
    private CompanionStore store;
    private VitalityBridge vitality;
    private ProfessionsBridge professions;
    private TsundereDialogueSystem dialogue;
    private CompanionManager manager;
    private PipBrainScheduler brain;
    private PipBrainInference brainInference;
    private PipDecisionEngine decisionEngine;
    private PipLocalTalker localTalker;
    private PipSpeechInference speechInference;
    private ActivePlaytimeTracker activePlaytimeTracker;
    private MilestoneEvolutionEngine milestoneEvolutionEngine;
    private PipFeelingTracker feelingTracker;
    private BehavioralProfileEngine behavioralProfileEngine;
    private AutonomousActionEngine autonomousActionEngine;
    private MiningPsychologist miningPsychologist;
    private TransactionAccumulator transactionAccumulator;
    private HierarchicalDialogueEngine hierarchicalDialogueEngine;
    private PipConstrainedDecoder constrainedDecoder;
    private PipBpeSpeech bpeSpeech;
    private PipV3Runtime v3Runtime;
    private PipUnpromptedSpeech unpromptedSpeech;
    private PipEmotionEngine emotions;
    private FriendTracker friends;
    private InteractiveDialogueManager interactive;
    private CompanionAPI api;

    @Override
    public void onEnable() {
        try {
            saveDefaultConfig();
            this.settings = new CompanionSettings(this);
            this.store = new CompanionStore(this);
            this.vitality = new VitalityBridge(this);
            this.professions = new ProfessionsBridge(this);
            this.dialogue = new TsundereDialogueSystem(this);
            this.activePlaytimeTracker = new ActivePlaytimeTracker(this);
            this.milestoneEvolutionEngine = new MilestoneEvolutionEngine();
            this.feelingTracker = new PipFeelingTracker();
            this.behavioralProfileEngine = new BehavioralProfileEngine();
            this.autonomousActionEngine = new AutonomousActionEngine();
            this.miningPsychologist = new MiningPsychologist();
            this.transactionAccumulator = new TransactionAccumulator();
            this.hierarchicalDialogueEngine = new HierarchicalDialogueEngine(this);
            this.manager = new CompanionManager(this, settings, store, vitality, professions, dialogue);
            this.brainInference = new PipBrainInference(this, PIP_BRAIN_PASSPHRASE.toCharArray());
            this.speechInference = new PipSpeechInference(getLogger(), PIP_BRAIN_PASSPHRASE.toCharArray());
            // The legacy BPE engine is no longer constructed. Pip v3 below is the voice; loading a
            // second 8k-token model cost ~2 s of startup and ~300 MB of heap for an engine the
            // scheduler never calls, and its log line ("8000 tokens") was actively misleading
            // about which model was in use. The field stays null and every consumer already treats
            // that as "no legacy model".
            this.bpeSpeech = null;
            this.localTalker = new PipLocalTalker(this, speechInference);
            manager.attachSpeech(speechInference);

            // Pip v3: the fine-tuned 135M SmolLM2 whose LoRA is merged into its weights. This is
            // the voice that matters - it was trained on 57,396 situations drawn from the
            // 592-condition taxonomy plus the lore corpus, so it speaks about what is actually
            // happening and knows the game's mobs, effects and structures.
            this.v3Runtime = new PipV3Runtime();
            getLogger().info("PipV3: " + (v3Runtime.healthy()
                    ? "fine-tuned brain loaded (condition-aware speech, "
                            + v3Runtime.knowledge().size() + " lore facts)."
                    : "brain unavailable: " + v3Runtime.failureReason()));

            // Speech is now gated: the model's own words are used only when they are confident
            // AND coherent, otherwise a curated line is shown. This is what stops gibberish
            // reaching a player even when the model is wrong.
            this.constrainedDecoder = new PipConstrainedDecoder(this, brainInference);
            this.emotions = new PipEmotionEngine();
            this.friends = new FriendTracker(this);
            this.interactive = new InteractiveDialogueManager(this);
            manager.attachSpeechGate(constrainedDecoder, speechInference);
            manager.attachBpeSpeech(bpeSpeech);
            manager.attachEmotions(emotions);
            interactive.registerCommands();
            getServer().getPluginManager().registerEvents(
                    new dev.noblecompanion.listener.ChatChoiceListener(interactive), this);
            bindFriendCommand();
            scheduleFriendScans();
            this.decisionEngine = new PipDecisionEngine(this, manager, vitality, brainInference);
            this.brain = new PipBrainScheduler(this, manager, dialogue,
                    vitality, professions, feelingTracker, activePlaytimeTracker,
                    decisionEngine, brainInference);
            manager.attachBrain(brain);
            // Unprompted lines: she reacts to the world without being poked. Generation runs on
            // a worker thread; delivery is scheduled back onto the main thread.
            this.unpromptedSpeech = new PipUnpromptedSpeech(this, manager, v3Runtime);
            this.unpromptedSpeech.start();
            this.api = new Api();
            CompanionAPI.install(api);
            getServer().getServicesManager().register(CompanionAPI.class, api, this, ServicePriority.Normal);
            getServer().getPluginManager().registerEvents(new CompanionListener(manager), this);
            // No chat listener is registered on purpose: the player never speaks to Pip, and she
            // never intercepts chat. Typing her name is ordinary conversation with other players;
            // cancelling it to answer was both intrusive and the one path that made her a chatbot.
            getServer().getPluginManager().registerEvents(this, this);
            bind("pip");
            manager.purgeOrphans();
            manager.start();
            brain.start();
            manager.restoreOnline();
            getLogger().info("NobleCompanion enabled. Pip is ready; NobleVitality "
                    + (vitality.available() ? "linked" : "absent") + ".");
        } catch (Throwable throwable) {
            getLogger().severe("NobleCompanion could not start: " + throwable);
            throwable.printStackTrace();
            getServer().getPluginManager().disablePlugin(this);
        }
    }

    /** The fine-tuned brain, for commands that read her lore or report her state. */
    public PipV3Runtime v3Runtime() {
        return v3Runtime;
    }

    /**
     * Restores a player's persisted active-playtime total on join.
     *
     * <p>The tracker keeps its totals in memory and only writes them out on logout, so the load
     * has to happen here - the join event is the one place that runs before any system reads the
     * total. Without it a returning player always restarted at zero and the milestone tier never
     * advanced past STRANGER.
     */
    @EventHandler
    public void onPlayerJoin(PlayerJoinEvent event) {
        if (activePlaytimeTracker != null) {
            activePlaytimeTracker.loadPlayer(event.getPlayer());
        }
    }

    /** Writes the session's active time on logout. */
    @EventHandler
    public void onPlayerQuit(PlayerQuitEvent event) {
        if (activePlaytimeTracker != null) {
            activePlaytimeTracker.savePlayer(event.getPlayer());
        }
    }

    /**
     * The mining psychologist.
     *
     * <p>It was constructed and then never called, which is why the Y=19 straight-down line never
     * appeared: the only thing that ever spoke about mining was the model, and the model does not
     * know the rule. Exposed here so the speech scheduler can consult it before generating.
     */
    public MiningPsychologist miningPsychologist() {
        return miningPsychologist;
    }

    @Override
    public void onDisable() {
        // Stop producers before closing the model they generate with, so no worker is mid-pass
        // when the session is destroyed.
        if (unpromptedSpeech != null) {
            unpromptedSpeech.shutdown();
        }
        // Persist what she remembers before anything else goes away.
        if (manager != null) {
            manager.memory().save();
        }
        if (v3Runtime != null) {
            v3Runtime.close();
        }
        if (speechInference != null) {
            speechInference.close();
        }
        if (brainInference != null) {
            brainInference.close();
        }
        if (brain != null) {
            brain.stop();
        }
        if (manager != null) {
            manager.stop();
        }
        if (store != null) {
            store.saveAllNow(store.cachedPlayers());
        }
        if (api != null) {
            getServer().getServicesManager().unregister(api);
            CompanionAPI.uninstall();
            api = null;
        }
        getLogger().info("NobleCompanion disabled.");
    }

    public void reload() {
        settings.reload();
        vitality.refresh();
        professions.refresh();
        dialogue.reload();
        brain.stop();
        manager.stop();
        manager.start();
        brain.start();
        manager.restoreOnline();
        getLogger().info("NobleCompanion configuration reloaded.");
    }

    @EventHandler
    public void onPluginEnable(PluginEnableEvent event) {
        String name = event.getPlugin().getName();
        if (name.equals("NobleVitality")) {
            vitality.refresh();
        } else if (name.equals("NobleProfessions")) {
            professions.refresh();
        }
    }

    private void bind(String name) {
        PluginCommand command = getCommand(name);
        if (command == null) {
            getLogger().warning("Command /" + name + " is missing from plugin.yml.");
            return;
        }
        PipCommand executor = new PipCommand(this, manager, vitality, activePlaytimeTracker,
                milestoneEvolutionEngine);
        command.setExecutor(executor);
        command.setTabCompleter(executor);
    }

    /** Registers {@code /friend}. */
    private void bindFriendCommand() {
        PluginCommand command = getCommand("friend");
        if (command == null) {
            getLogger().warning("Command /friend is missing from plugin.yml.");
            return;
        }
        var executor = new dev.noblecompanion.command.FriendCommand(this, friends);
        command.setExecutor(executor);
        command.setTabCompleter(executor);
    }

    /**
     * Runs the friend scans on a timer.
     *
     * <p>Proximity accrues every 30 seconds; the missing-you check runs every 5 minutes. Both are
     * cheap (one entity query per player) but they are deliberately not per-tick.
     */
    private void scheduleFriendScans() {
        var scheduler = getServer().getScheduler();
        scheduler.runTaskTimer(this, () -> scheduler.runTaskAsynchronously(this, friends::scan),
                100L, FriendTracker.scanIntervalTicks());
        scheduler.runTaskTimer(this, () -> scheduler.runTaskAsynchronously(this,
                () -> friends.missing().forEach(missing ->
                        scheduler.runTask(this, () -> manager.mentionMissing(missing)))),
                200L, FriendTracker.missingIntervalTicks());
    }

    public CompanionSettings settings() {
        return settings;
    }

    public CompanionStore store() {
        return store;
    }

    public CompanionManager manager() {
        return manager;
    }

    private final class Api implements CompanionAPI {

        @Override
        public boolean isActive(Player player) {
            return manager.isActive(player);
        }

        @Override
        public boolean summon(Player player) {
            return manager.summon(player);
        }

        @Override
        public void dismiss(Player player) {
            manager.dismiss(player);
        }

        @Override
        public CompanionMode getMode(Player player) {
            return manager.data(player).mode();
        }

        @Override
        public void setMode(Player player, CompanionMode mode) {
            manager.setMode(player, mode);
        }

        @Override
        public String getName(Player player) {
            return manager.data(player).name();
        }

        @Override
        public void setName(Player player, String name) {
            manager.rename(player, name);
        }

        @Override
        public boolean hasAbility(Player player, CompanionAbility ability) {
            CompanionData data = manager.data(player);
            return data.ability(ability);
        }

        @Override
        public void setAbility(Player player, CompanionAbility ability, boolean enabled) {
            manager.setAbility(player, ability, enabled);
        }
    }
}
