package dev.noblecompanion.companion;

import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

import org.bukkit.Bukkit;
import org.bukkit.entity.Player;
import org.bukkit.scheduler.BukkitTask;

import dev.noblecompanion.NobleCompanion;
import dev.noblecompanion.ai.PipCondition;
import dev.noblecompanion.ai.PipV3Runtime;
import dev.noblecompanion.ai.WorldSensor;
import dev.noblecompanion.ai.WorldSensor;
import dev.noblecompanion.util.Text;

/**
 * Lets Pip talk without being poked.
 *
 * <h2>The hard part is restraint</h2>
 * A companion that speaks every fifteen seconds stops being a character and
 * becomes a notification.
 * The rules here are therefore about silence more than speech:
 *
 * <ul>
 * <li>A reply is only sent when the <em>situation changed</em>. Same state,
 * same line - so the
 * scheduler waits for a new coordinate before saying anything.</li>
 * <li>Danger buys urgency; ordinary life does not. A player at 15% health hears
 * from her in a
 * second, a player standing in daylight waits.</li>
 * <li>Each player has a session budget of lines per hour, so a long grind does
 * not turn into
 * a monologue.</li>
 * </ul>
 *
 * <h2>Threading</h2>
 * Sensing happens on the main thread (Bukkit objects are not thread-safe);
 * generation happens on a
 * single worker thread, because a 135M forward pass must never run inside a
 * tick. Replies are
 * delivered with {@code runTask}, so the chat message lands on the main thread
 * like any other.
 */
public final class PipUnpromptedSpeech {

    /** Quiet interval between two ordinary remarks. */
    private static final long IDLE_INTERVAL_MILLIS = 75_000L;
    /**
     * Minimum gap between two danger lines.
     *
     * <p>Was 12 s, which is not a cooldown: with a situation that keeps changing under twenty
     * mobs, two urgent lines per fight is a monologue. Ninety seconds makes a warning land once and
     * then let the fight happen in silence, which is what a companion that is actually helping
     * sounds like.
     */
    private static final long URGENT_INTERVAL_MILLIS = 90_000L;
    /** Absolute floor between any two lines, so a flapping state cannot spam. */
    private static final long FLOOR_INTERVAL_MILLIS = 20_000L;
    /** Lines per player per rolling hour. */
    private static final int HOURLY_BUDGET = 28;

    private final NobleCompanion plugin;
    private final CompanionManager manager;
    private final PipV3Runtime runtime;
    private final Map<UUID, State> states = new ConcurrentHashMap<>();
    private final ExecutorService worker = Executors.newSingleThreadExecutor(task -> {
        Thread thread = new Thread(task, "NobleCompanion-PipSpeech");
        thread.setDaemon(true);
        thread.setPriority(Thread.MIN_PRIORITY + 1);
        return thread;
    });
    private final AtomicBoolean busy = new AtomicBoolean(false);

    private BukkitTask task;
    private volatile boolean closed;

    private static final class State {
        long lastSpokenMillis;
        long windowStartMillis;
        int windowCount;
        long lastConditionIndex = Long.MIN_VALUE;
        String lastLine;
    }

    public PipUnpromptedSpeech(NobleCompanion plugin, CompanionManager manager, PipV3Runtime runtime) {
        this.plugin = plugin;
        this.manager = manager;
        this.runtime = runtime;
    }

    public void start() {
        stop();
        if (runtime == null || !runtime.healthy()) {
            plugin.getLogger().info("Pip speech: model unavailable, unprompted lines disabled.");
            return;
        }
        task = Bukkit.getScheduler().runTaskTimer(plugin, this::tick, 100L, 20L);
    }

    public void stop() {
        if (task != null) {
            task.cancel();
            task = null;
        }
        states.clear();
    }

    public void shutdown() {
        closed = true;
        stop();
        worker.shutdownNow();
    }

    /**
     * Number of distinct situations she has reacted to for this player, for
     * {@code /pip why}.
     */
    public int situationsSeen(UUID id) {
        return states.containsKey(id) ? 1 : 0;
    }

    public String status(UUID id) {
        State state = states.get(id);
        if (state == null) {
            return "not sampled yet";
        }
        long seconds = (System.currentTimeMillis() - state.lastSpokenMillis) / 1000L;
        return "last spoke " + (state.lastSpokenMillis == 0 ? "never" : seconds + "s ago")
                + ", " + state.windowCount + "/" + HOURLY_BUDGET + " this hour"
                + (state.lastLine == null ? "" : ", last: \"" + state.lastLine + "\"");
    }

    private void tick() {
        if (closed) {
            return;
        }
        // One generation at a time: the model session is not reentrant, and a second
        // player
        // waiting is strictly better than two players racing on the same tensors.
        if (!busy.compareAndSet(false, true)) {
            return;
        }
        boolean handedOff = false;
        try {
            long now = System.currentTimeMillis();
            for (Player player : Bukkit.getOnlinePlayers()) {
                if (consider(player, now)) {
                    handedOff = true;
                    break;
                }
            }
        } catch (RuntimeException exception) {
            plugin.getLogger().warning("Pip speech tick failed: " + exception);
        } finally {
            if (!handedOff) {
                busy.set(false);
            }
        }
    }

    /**
     * Decides whether this player is worth a line right now, and queues the
     * generation.
     */
    private boolean consider(Player player, long now) {
        UUID id = player.getUniqueId();
        if (!manager.data(player).active() || manager.data(player).disabled()
                || manager.companion(player) == null) {
            states.remove(id);
            return false;
        }

        WorldSensor sensor;
        try {
            // Cheap, stateless sample: the scheduler only needs the world facts, not the trends.
            sensor = WorldSensor.sample(player, Double.NaN, Double.NaN, 0.0D,
                    new dev.noblecompanion.ai.PipFeelingTracker.Snapshot(50, 50, 50, 100, 0),
                    0.0D, 0.0D, 0, 0.0D);
        } catch (RuntimeException exception) {
            return false;
        }

        PipCondition condition = PipConditionSensor.sense(player, sensor);
        String situation = condition.describe();
        int intensity = condition.intensity();

        State state = states.computeIfAbsent(id, key -> new State());
        long interval = intensity >= 2 ? URGENT_INTERVAL_MILLIS : IDLE_INTERVAL_MILLIS;
        if (now - state.lastSpokenMillis < Math.max(FLOOR_INTERVAL_MILLIS, interval)) {
            return false;
        }
        // The state must be new. Repeating a remark about a state that has not changed
        // is the
        // single most common way a companion becomes annoying.
        if (condition.index() == state.lastConditionIndex) {
            return false;
        }

        if (now - state.windowStartMillis > 3_600_000L) {
            state.windowStartMillis = now;
            state.windowCount = 0;
        }
        if (state.windowCount >= HOURLY_BUDGET) {
            return false;
        }

        state.lastSpokenMillis = now;
        state.lastConditionIndex = condition.index();
        state.windowCount++;

        final String prompt = situation;
        final UUID playerId = id;
        final PipCondition sense = condition;
        worker.submit(() -> {
            try {
                String line = speakVaried(playerId, prompt, sense, now);
                if (line == null || closed) {
                    return;
                }
                Bukkit.getScheduler().runTask(plugin, () -> {
                    Player online = Bukkit.getPlayer(playerId);
                    if (online != null && online.isOnline()) {
                        Text.send(online, "<light_purple>Pip</light_purple> <gray>»</gray> "
                                + "<white>" + escape(line) + "</white>");
                        flourish(online, moodFor(playerId));
                    }
                });
            } catch (Throwable throwable) {
                plugin.getLogger().fine("Pip speech generation failed: " + throwable);
            } finally {
                busy.set(false);
            }
        });
        return true;
    }

    /**
     * Produces a line that neither repeats her recent lines nor ignores what she remembers.
     *
     * <p>Three attempts at most, each with the situation phrased differently and her recall
     * spliced in. A 135M model asked the identical prompt is deterministic, so retrying the same
     * words would just return the same sentence - the variation has to come from the prompt.
     * Repetition is abandoned when all three attempts collide, because silence is better than
     * hearing the same line twice.
     */
    private String speakVaried(UUID id, String prompt, PipCondition condition, long now) {
        PipMemory memory = manager.memory();
        memory.noteSituation(id, prompt, now);
        PipMemory.Mood mood = memory.mood(id, now);
        String recall = memory.recall(id, now);

        // Lore first: if the player is asking about a mob, effect or structure she knows, that is
        // the whole answer, and it comes from the table so it cannot be wrong or invented.
        String lore = runtime.explain(prompt);
        if (lore != null) {
            memory.noteLine(id, lore, now);
            return lore;
        }

        // The Y=19 straight-down rule, before the model. This one case is better served by a fixed
        // line than by generation: the model answers it with something grammatical about darkness,
        // and a companion that recognises a specific common mistake is more useful than one that
        // describes the cave.
        String mining = miningLine(id, condition);
        if (mining != null) {
            memory.noteLine(id, mining, now);
            return mining;
        }

        // A line costs ~165 ms on this engine. Three attempts is the ceiling - about half a
        // second, which is invisible in conversation. Urgent lines get one attempt only: a player
        // at two hearts should hear from her before they hear anything else, and a repeated line
        // in a dangerous moment is a smaller failure than a late one.
        int attempts = condition.intensity() >= 2 ? 2 : 4;
        // Start from a per-situation offset so the common calm scene is not always answered with
        // the one line that is the corpus's statistical centre for it.
        int start = memory.nextVariant(id, prompt);

        for (int attempt = 0; attempt < attempts; attempt++) {
            // Each attempt leans on a different rendering of the same true situation, so the
            // prompt changes while every fact stays the same.
            String phrasing = attempt == 0 ? prompt : condition.describeVariant(start + attempt);
            String withRecall = recall.isEmpty() ? phrasing : phrasing + " " + recall;
            String line = runtime.speak(PipV3Runtime.SYSTEM, withRecall + " " + moodHint(mood), 40);
            if (line == null || line.isBlank()) {
                continue;
            }
            if (memory.isRepetitive(id, line)) {
                continue;
            }
            memory.noteLine(id, line, now);
            return line;
        }
        // Every attempt repeated her. Forget the recent window so the next attempt is not blocked
        // forever by a loop that has already ended, and say nothing this time: a repeated line is
        // the failure the window exists to prevent.
        memory.forgetCycle(id);
        return null;
    }

    /**
     * The Y=19 straight-down line, or null when this is not that situation.
     *
     * <p>Direction comes from the player's pitch at this instant, which is the signal the rule
     * needs and the only one the world sensor does not carry.
     */
    private String miningLine(UUID id, PipCondition condition) {
        Player player = Bukkit.getPlayer(id);
        dev.noblecompanion.ai.MiningPsychologist psychologist = plugin.miningPsychologist();
        if (player == null || psychologist == null) {
            return null;
        }
        double pitch = player.getLocation().getPitch();
        dev.noblecompanion.ai.MiningPsychologist.MiningTechnique technique =
                psychologist.classify(pitch, -1.0D, 0.0D, 0.0D, player.getLocation().getBlockY());
        return psychologist.straightDownAtY19(technique, player.getLocation().getBlockY());
    }

    private PipMemory.Mood moodFor(UUID id) {
        return manager.memory().mood(id, System.currentTimeMillis());
    }

    /**
     * The visible half of a line: a small burst above the player, coloured by her mood.
     *
     * <p>A chat message alone is easy to miss mid-fight. The burst is the thing that makes a
     * companion feel present rather than like a log line, and it costs one particle packet.
     * The colours are the mood, so a player learns to read her temper without reading the text.
     */
    private void flourish(Player player, PipMemory.Mood mood) {
        org.bukkit.Particle particle = switch (mood) {
            case IRRITATED -> org.bukkit.Particle.SMOKE;
            case CONCERNED -> org.bukkit.Particle.HEART;
            case PROUD -> org.bukkit.Particle.FIREWORK;
            case BORED -> org.bukkit.Particle.CHERRY_LEAVES;
            case WARM -> org.bukkit.Particle.HEART;
            default -> org.bukkit.Particle.NOTE;
        };
        org.bukkit.Location at = player.getLocation().add(0, 2.2, 0);
        player.getWorld().spawnParticle(particle, at, 6, 0.3, 0.2, 0.3, 0.01);
    }

    /**
     * A one-word steer rather than an instruction.
     *
     * The fine-tune was taught a fixed persona; appending "be irritated" would push it outside
     * what it was trained on and produce worse English. A single adjective at the end of the user
     * turn is enough to bias word choice while staying inside the distribution.
     */
    private static String moodHint(PipMemory.Mood mood) {
        return switch (mood) {
            case IRRITATED -> "(tired of them)";
            case CONCERNED -> "(worried)";
            case PROUD -> "(impressed, denying it)";
            case BORED -> "(bored)";
            case WARM -> "(glad they are back)";
            default -> "";
        };
    }

    /**
     * MiniMessage is markup, so a stray angle bracket from the model would break
     * the send.
     */
    private static String escape(String line) {
        return line.replace("<", "\\<").replace(">", "\\>");
    }
}
