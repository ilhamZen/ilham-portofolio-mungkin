package dev.noblecompanion.companion;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import org.bukkit.configuration.file.YamlConfiguration;

import dev.noblecompanion.NobleCompanion;

/**
 * Everything Pip remembers about her owner, and the rules that stop her
 * sounding like a jukebox.
 *
 * <h2>The three problems this solves</h2>
 *
 * <b>1. Same words.</b> A language model asked the same situation twice answers
 * the same way, and
 * a player will be in the same situation hundreds of times. Every line she
 * produces is checked
 * against the last few dozen: if it reuses the same opening pair of words, or
 * is too similar to
 * something recent, it is regenerated with a different situation phrasing.
 * Repetition is a
 * conversational failure, not a memory feature.
 *
 * <b>2. Same reaction.</b> She must not always be prickly, always worried, or
 * always bored. The
 * mood is a position on a slow-moving scale that the recent history moves: a
 * player who keeps
 * poking her gets shorter with them; a player who returns after days gets a
 * warmer first line,
 * immediately denied. The mood picks the *situation wording* and the *tone*,
 * never a canned line.
 *
 * <b>3. No memory.</b> She should know this is the same person who has been
 * mining for two hours,
 * who died yesterday, who found something rare last week. That record is
 * persisted per owner and
 * fed back as a short block of context - brief enough that the model still
 * answers the present,
 * which is the only way memory stays useful at this size.
 *
 * <h2>What it deliberately does not do</h2>
 * It never writes dialogue. Every line still comes from the model; this class
 * only decides what
 * she is reminded of before she speaks and rejects the answers that repeat her.
 */
public final class PipMemory {

    /** How many recent lines are kept for the repetition check. */
    private static final int RECENT_LINES = 40;
    /** Jaccard similarity above which a new line counts as a repeat. */
    private static final double SIMILARITY_LIMIT = 0.65;
    /** How many of her most recent lines are compared for meaning, not just wording. */
    private static final int RECENT_COMPARISONS = 3;

    /** Coarse mood. Only influences phrasing; she never states how she feels. */
    public enum Mood {
        WARM, NEUTRAL, IRRITATED, CONCERNED, BORED, PROUD
    }

    /** What one owner has lived through, from her point of view. */
    public static final class Record {
        final Deque<String> recentLines = new ArrayDeque<>();
        final Map<String, Integer> seenSituations = new HashMap<>();
        final Map<String, Long> firstSeen = new HashMap<>();
        long lastSpokeMillis;
        long firstMetMillis;
        int totalLines;
        int pokesThisSession;
        int deaths;
        int rareFinds;
        int daysPlayed;
        int lastMoodShiftLine;
        Mood mood = Mood.NEUTRAL;
        String lastLine = "";
        String lastSituation = "";
    }

    private final Map<UUID, Record> records = new ConcurrentHashMap<>();
    private final NobleCompanion plugin;

    public PipMemory(NobleCompanion plugin) {
        this.plugin = plugin;
    }

    /**
     * Writes what she remembers to disk.
     *
     * <p>Memory that dies with the server is not memory. Only the durable half is stored - who
     * they are, what they survived, what she has said - because the recent-line window is about
     * the current conversation and would be stale after a restart anyway.
     */
    public void save() {
        if (plugin == null) {
            return;
        }
        YamlConfiguration yaml = new YamlConfiguration();
        for (Map.Entry<UUID, Record> entry : records.entrySet()) {
            String base = "players." + entry.getKey() + ".";
            Record record = entry.getValue();
            yaml.set(base + "first_met", record.firstMetMillis);
            yaml.set(base + "last_spoke", record.lastSpokeMillis);
            yaml.set(base + "total_lines", record.totalLines);
            yaml.set(base + "deaths", record.deaths);
            yaml.set(base + "rare_finds", record.rareFinds);
            yaml.set(base + "situations", new ArrayList<>(record.seenSituations.keySet()));
        }
        try {
            yaml.save(new java.io.File(plugin.getDataFolder(), "pip-memory.yml"));
        } catch (java.io.IOException exception) {
            plugin.getLogger().warning("Could not save Pip's memory: " + exception.getMessage());
        }
    }

    /** Restores the durable half of each record. */
    public void load() {
        if (plugin == null) {
            return;
        }
        java.io.File file = new java.io.File(plugin.getDataFolder(), "pip-memory.yml");
        if (!file.exists()) {
            return;
        }
        YamlConfiguration yaml = YamlConfiguration.loadConfiguration(file);
        if (!yaml.isConfigurationSection("players")) {
            return;
        }
        for (String key : yaml.getConfigurationSection("players").getKeys(false)) {
            try {
                UUID id = UUID.fromString(key);
                String base = "players." + key + ".";
                Record record = record(id);
                record.firstMetMillis = yaml.getLong(base + "first_met", record.firstMetMillis);
                record.lastSpokeMillis = yaml.getLong(base + "last_spoke", 0L);
                record.totalLines = yaml.getInt(base + "total_lines", 0);
                record.deaths = yaml.getInt(base + "deaths", 0);
                record.rareFinds = yaml.getInt(base + "rare_finds", 0);
                for (String situation : yaml.getStringList(base + "situations")) {
                    record.seenSituations.put(situation, 1);
                }
            } catch (IllegalArgumentException ignored) {
                // A hand-edited or half-written key is skipped rather than blocking startup.
            }
        }
    }

    public Record record(UUID id) {
        return records.computeIfAbsent(id, key -> {
            Record record = new Record();
            record.firstMetMillis = System.currentTimeMillis();
            return record;
        });
    }

    // ---- memory
    // --------------------------------------------------------------------------

    /** Notes that she is about to speak about this situation. */
    public void noteSituation(UUID id, String situation, long now) {
        Record record = record(id);
        record.lastSituation = situation;
        record.seenSituations.merge(situation, 1, Integer::sum);
        record.firstSeen.putIfAbsent(situation, now);
    }

    /**
     * A stable variant for this situation, so the same scene is not always answered the same way.
     *
     * <p>The calm scene ("standing still, nothing happening") was the one the model handled worst:
     * it has only a handful of distinct targets, and greedy decoding always picks the most likely,
     * so a player standing around heard the same threat-flavoured line that was the corpus's
     * statistical centre. Asking with a different rendering of the SAME situation picks a
     * different line without changing the facts - and alternating is what keeps her from sounding
     * like a jukebox. The counter lives in memory so the rotation survives a restart.
     */
    public int nextVariant(UUID id, String situation) {
        Record record = record(id);
        int previous = record.seenSituations.getOrDefault(situation, 0);
        // Re-seeded when the block is rebuilt, so the period is not identical for every player.
        return Math.floorMod(record.totalLines + previous + (record.mood.ordinal() * 3), 4);
    }

    /** How many times this exact situation has come up before. */
    public int timesSeen(UUID id, String situation) {
        return record(id).seenSituations.getOrDefault(situation, 0);
    }

    /** Remembers a line she said, and whether it was accepted. */
    public void noteLine(UUID id, String line, long now) {
        Record record = record(id);
        record.lastLine = line;
        record.lastSpokeMillis = now;
        record.totalLines++;
        record.recentLines.addLast(normalise(line));
        while (record.recentLines.size() > RECENT_LINES) {
            record.recentLines.removeFirst();
        }
    }

    public void notePoke(UUID id) {
        record(id).pokesThisSession++;
    }

    public void noteDeath(UUID id) {
        record(id).deaths++;
    }

    public void noteRareFind(UUID id) {
        record(id).rareFinds++;
    }

    // ---- repetition
    // ----------------------------------------------------------------------

    /**
     * True when this line repeats something she said recently.
     *
     * Two tests, because there are two ways a small model repeats itself:
     * <ul>
     * <li>verbatim or near-verbatim ("That is another example." twice), caught by
     * word overlap;</li>
     * <li>a shared opening ("Dark in here..." in every dark situation), caught by
     * comparing the
     * first two words, which is what a player hears repeated even when the rest
     * differs.</li>
     * </ul>
     */
    public boolean isRepetitive(UUID id, String line) {
        Record record = record(id);
        String candidate = normalise(line);
        if (candidate.isEmpty()) {
            return true;
        }
        String opening = opening(candidate);
        // Only the last three lines are compared at full word overlap. A player does not notice
        // that a sentence came back after forty others, but three in a row with the same gist is
        // heard as a loop - which is exactly what twenty mobs produced.
        int checked = 0;
        for (java.util.Iterator<String> it = record.recentLines.descendingIterator();
                it.hasNext();) {
            String previous = it.next();
            if (checked++ >= RECENT_COMPARISONS) {
                break;
            }
            if (previous.equals(candidate)) {
                return true;
            }
            if (!opening.isEmpty() && opening.equals(opening(previous))) {
                return true;
            }
            if (similarity(candidate, previous) >= SIMILARITY_LIMIT) {
                return true;
            }
        }
        return false;
    }

    /** Resets the recent-line window when every retry comes back identical. */
    public void forgetCycle(UUID id) {
        Record record = record(id);
        // Keep only the last three, so a hard loop can break without erasing all memory
        // of her
        // voice - otherwise a bad minute makes her forget how she speaks.
        while (record.recentLines.size() > 3) {
            record.recentLines.removeFirst();
        }
    }

    private static String opening(String line) {
        String[] words = line.split(" ");
        if (words.length < 2) {
            return "";
        }
        return words[0] + " " + words[1];
    }

    private static double similarity(String a, String b) {
        List<String> left = words(a);
        List<String> right = words(b);
        if (left.isEmpty() || right.isEmpty()) {
            return 0.0;
        }
        int shared = 0;
        List<String> remaining = new ArrayList<>(right);
        for (String word : left) {
            if (remaining.remove(word)) {
                shared++;
            }
        }
        int union = left.size() + right.size() - shared;
        return union == 0 ? 0.0 : shared / (double) union;
    }

    private static List<String> words(String text) {
        List<String> out = new ArrayList<>();
        for (String part : text.split("[^a-z']+")) {
            if (!part.isEmpty()) {
                out.add(part);
            }
        }
        return out;
    }

    private static String normalise(String text) {
        return text.toLowerCase(Locale.ROOT).replaceAll("[^a-z' ]+", " ").replaceAll("\\s+", " ").strip();
    }

    // ---- mood
    // ----------------------------------------------------------------------------

    /**
     * Current mood, derived from what has actually happened rather than rolled
     * randomly.
     *
     * A random mood would make her inconsistent - fond one second and cold the next
     * with no cause.
     * Here every shift has a reason the player could name if they thought about it:
     * they poked her
     * nine times, they came back after a week, they nearly died, they found
     * something rare.
     */
    public Mood mood(UUID id, long now) {
        Record record = record(id);
        long quietFor = now - record.lastSpokeMillis;

        if (record.pokesThisSession >= 8) {
            record.mood = Mood.IRRITATED;
        } else if (record.rareFinds > 0 && record.lastMoodShiftLine != record.totalLines) {
            record.mood = Mood.PROUD;
            record.lastMoodShiftLine = record.totalLines;
        } else if (record.deaths > 0 && quietFor < 600_000L) {
            record.mood = Mood.CONCERNED;
        } else if (quietFor > 1_800_000L) {
            record.mood = Mood.BORED;
        } else if (record.totalLines > 0 && now - record.firstMetMillis > 86_400_000L
                && record.pokesThisSession < 3) {
            record.mood = Mood.WARM;
        } else {
            record.mood = Mood.NEUTRAL;
        }
        return record.mood;
    }

    /**
     * Ends a session's poke count when the player leaves; attachment lives earlier.
     */
    public void endSession(UUID id) {
        Record record = records.get(id);
        if (record != null) {
            record.pokesThisSession = 0;
            record.lastSituation = "";
        }
    }

    /**
     * The memory block appended to her prompt before she speaks.
     *
     * Kept to three short facts at most. A longer block makes a 135M model answer
     * the history
     * instead of the moment, and the moment is always what the player is looking
     * at.
     */
    public String recall(UUID id, long now) {
        Record record = record(id);
        StringBuilder out = new StringBuilder();
        int facts = 0;

        double hours = (now - record.firstMetMillis) / 3_600_000.0D;
        if (hours >= 24) {
            out.append("You have known this player for ")
                    .append((int) (hours / 24)).append(" days. ");
            facts++;
        }
        if (record.deaths > 0) {
            out.append("They have died ").append(record.deaths)
                    .append(record.deaths == 1 ? " time" : " times").append(" in front of you. ");
            facts++;
        }
        if (facts < 3 && record.rareFinds > 0) {
            out.append("They recently found something rare. ");
            facts++;
        }
        if (facts < 3 && record.totalLines > 0) {
            out.append("You have spoken to them ").append(record.totalLines).append(" times. ");
            facts++;
        }
        return out.toString().strip();
    }

    /**
     * A stable per-owner seed so her word choice is not identical for every player.
     */
    public int voiceSeed(UUID id) {
        Record record = record(id);
        return id.hashCode() ^ (int) (record.firstMetMillis >> 20);
    }

    /** For {@code /pip why}: what she remembers, in one line. */
    public String describe(UUID id, long now) {
        Record record = record(id);
        return String.format(Locale.ROOT, "mood=%s, lines=%d, situations=%d, pokes=%d, "
                + "deaths=%d, rare=%d, known=%.1fh",
                mood(id, now).name().toLowerCase(Locale.ROOT), record.totalLines,
                record.seenSituations.size(), record.pokesThisSession, record.deaths,
                record.rareFinds, (now - record.firstMetMillis) / 3_600_000.0D);
    }

    public void forget(UUID id) {
        records.remove(id);
    }

    public void clear() {
        records.clear();
    }
}
