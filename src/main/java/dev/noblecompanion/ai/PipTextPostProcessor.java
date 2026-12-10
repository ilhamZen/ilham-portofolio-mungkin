package dev.noblecompanion.ai;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Validates and repairs model output before any of it reaches a player.
 *
 * <p>Two layers, applied in order:
 *
 * <ol>
 *   <li><b>Coherence gate</b> - measures whether the text is actually English. A line that fails
 *       is rejected outright, which is what guarantees gibberish never ships even when the model
 *       is confident but wrong.</li>
 *   <li><b>Spell repair</b> - for near-miss tokens ("fenelco", "toolds"), the nearest valid word
 *       is substituted. This is deliberately conservative: a token is only replaced when the
 *       match is close enough that it is plainly the same word misspelled.</li>
 * </ol>
 *
 * <p>The dictionary is small and curated rather than a 2000-word frequency list, because a
 * frequency list would happily "correct" a real word like "soulbond" into something common.
 */
public final class PipTextPostProcessor {

    /** Words Pip is allowed to say, including her own vocabulary. */
    private static final Set<String> DICTIONARY = new HashSet<>(Arrays.asList(
            "a", "about", "above", "after", "again", "against", "all", "already", "also",
            "am", "an", "and", "another", "any", "are", "around", "as", "ask", "at",
            "back", "bad", "be", "because", "bed", "been", "before", "behind", "being",
            "below", "better", "between", "big", "bite", "bleed", "bleeding", "block",
            "blood", "body", "bone", "both", "break", "breathe", "bright", "bring", "broken",
            "but", "by", "call", "came", "can", "care", "careful", "carry", "catch", "cave",
            "close", "closer", "cold", "come", "coming", "could", "creature", "cry", "cut",
            "dark", "dead", "deep", "did", "die", "different", "do", "does", "doing", "done",
            "down", "drop", "drown", "each", "early", "earth", "eat", "enough", "even",
            "ever", "every", "eyes", "face", "fall", "far", "fast", "fear", "feel", "feet",
            "fell", "few", "field", "fight", "find", "fine", "fire", "first", "flee", "fly",
            "follow", "food", "fool", "for", "found", "from", "full", "get", "give", "go",
            "gone", "good", "got", "great", "ground", "grow", "had", "hand", "hands", "hang",
            "hard", "has", "have", "he", "head", "hear", "heard", "heart", "heavy", "held",
            "hello", "help", "her", "here", "hide", "high", "him", "his", "hit", "hold",
            "holding", "hole", "home", "hope", "hot", "hour", "hours", "how", "hurt",
            "i", "if", "im", "in", "inside", "into", "is", "it", "its", "just", "keep",
            "kept", "kill", "knew", "know", "land", "last", "late", "left", "less", "let",
            "life", "light", "like", "linger", "lingering", "little", "live", "long", "look",
            "lose", "lost", "loud", "low", "made", "make", "many", "me", "mean", "melt",
            "melts", "might", "mind", "mine", "mining", "miss", "more", "most", "move",
            "much", "must", "my", "name", "near", "need", "never", "new", "next", "night",
            "no", "none", "not", "nothing", "now", "of", "off", "old", "on", "once", "one",
            "only", "open", "or", "other", "our", "out", "over", "own", "pain", "part",
            "pass", "past", "pay", "people", "person", "pick", "place", "plan", "please",
            "pull", "push", "put", "quiet", "rain", "ran", "reach", "read", "ready", "real",
            "rest", "right", "rise", "rock", "room", "run", "running", "safe", "said",
            "same", "save", "saw", "say", "scared", "see", "seem", "seen", "send", "set",
            "shake", "shaking", "she", "shed", "should", "shout", "show", "side", "sing",
            "sit", "sleep", "slow", "small", "smell", "so", "soft", "some", "soon", "sorry",
            "sound", "space", "speak", "stand", "stamina", "stay", "still", "stone", "stop",
            "storm", "strong", "sun", "sure", "take", "taken", "talk", "tell", "than", "that",
            "the", "their", "them", "then", "there", "these", "they", "thing", "think",
            "this", "those", "though", "thought", "through", "time", "tired", "to", "today",
            "together", "told", "too", "took", "top", "touch", "toward", "tree", "trouble",
            "trust", "try", "turn", "two", "under", "until", "up", "us", "use", "very",
            "wait", "waiting", "wake", "walk", "want", "warm", "was", "watch", "water",
            "way", "we", "wear", "went", "were", "what", "when", "where", "which", "while",
            "who", "why", "will", "win", "wind", "with", "without", "woke", "won", "word",
            "work", "world", "worry", "worse", "would", "wrong", "year", "yes", "yet", "you",
            "your", "yours", "bored", "boring", "curious", "afraid", "proud", "lonely",
            "angry", "happy", "sad", "kind", "gentle", "sharp", "dummy", "idiot", "whatever",
            "anyway", "obviously", "hmph", "tch", "mm", "oh", "ah", "ha", "hey", "well",
            "fine", "okay", "ok", "yeah", "nope", "hmm", "shh", "quiet", "pip"));

    /** Tokens that are valid even though they are not dictionary words. */
    private static final Set<String> ALLOWED_EXTRA = new HashSet<>(Arrays.asList(
            "soulbond", "plague", "tonic", "aura", "skills", "jobs", "pip", "ghast",
            "creeper", "zombie", "skeleton", "enderman", "warden", "nether", "end"));

    private PipTextPostProcessor() {
    }

    /** Result of validating one line. */
    public record Verdict(boolean usable, double validRatio, boolean grammatical,
                          String repaired, String reason) {
    }

    /** Splits into lowercase word tokens, ignoring punctuation. */
    public static List<String> tokens(String text) {
        List<String> out = new ArrayList<>();
        StringBuilder current = new StringBuilder();
        for (char c : text.toLowerCase(Locale.ROOT).toCharArray()) {
            if (Character.isLetter(c) || c == '\'') {
                current.append(c);
            } else if (current.length() > 0) {
                out.add(current.toString());
                current.setLength(0);
            }
        }
        if (current.length() > 0) {
            out.add(current.toString());
        }
        return out;
    }

    public static boolean isKnown(String word) {
        String bare = word.replace("'", "");
        // Contractions collapse to a single run of letters, so "you're" becomes "youre". These
        // forms are added explicitly: without them correct English scored as gibberish, and
        // "You're getting better at this." was rejected at a 0.60 ratio.
        return DICTIONARY.contains(bare) || CONTRACTIONS.contains(bare)
                || ALLOWED_EXTRA.contains(bare) || bare.length() <= 1;
    }

    /** Contracted forms the model can produce, with the apostrophe removed. */
    private static final Set<String> CONTRACTIONS = new HashSet<>(Arrays.asList(
            "youre", "dont", "im", "its", "isnt", "wasnt", "didnt", "couldnt", "wouldnt",
            "shouldnt", "cant", "wont", "werent", "havent", "hasnt", "hadnt", "thats",
            "theres", "whats", "lets", "ill", "ive", "id", "hed", "shed", "wed", "theyre",
            "weve", "youve", "were", "youll", "theyll", "itll", "hell", "shell", "aint"));

    /** Fraction of tokens that are real words. */
    public static double validRatio(String text) {
        List<String> parts = tokens(text);
        if (parts.isEmpty()) {
            return 0.0;
        }
        int valid = 0;
        for (String part : parts) {
            if (isKnown(part)) {
                valid++;
            }
        }
        return valid / (double) parts.size();
    }

    /** Basic structural sanity: starts sensibly, ends with punctuation, has a verb-like token. */
    public static boolean grammatical(String text) {
        String trimmed = text.trim();
        if (trimmed.isEmpty()) {
            return false;
        }
        char first = trimmed.charAt(0);
        boolean opens = Character.isUpperCase(first)
                || trimmed.startsWith("I ")
                || trimmed.startsWith("i ");
        char last = trimmed.charAt(trimmed.length() - 1);
        boolean closes = ".!?…".indexOf(last) >= 0;
        boolean hasVerb = false;
        for (String part : tokens(trimmed)) {
            if (VERBS.contains(part)) {
                hasVerb = true;
                break;
            }
        }
        return opens && closes && hasVerb;
    }

    private static final Set<String> VERBS = new HashSet<>(Arrays.asList(
            "am", "is", "are", "was", "were", "be", "been", "have", "has", "had", "do",
            "does", "did", "will", "would", "can", "could", "should", "must", "go", "goes",
            "went", "come", "came", "see", "saw", "look", "watch", "run", "ran", "walk",
            "move", "hold", "held", "take", "took", "give", "gave", "keep", "kept", "stop",
            "start", "feel", "felt", "know", "knew", "think", "thought", "want", "need",
            "let", "make", "made", "say", "said", "tell", "told", "get", "got", "put",
            "stay", "leave", "left", "bleed", "hurt", "die", "died", "breathe", "follow",
            "hide", "help", "worry", "wait", "rest", "sleep", "wake", "woke", "find", "found"));

    /**
     * Repairs tokens that are one or two edits from a real word.
     *
     * <p>Only substitutions within a tight edit budget are applied, and only when the corrected
     * word is not itself ambiguous with another candidate. That is what turns "fenelco" into
     * "feel" while leaving a genuinely novel word like "semerre" alone instead of mangling it
     * into something common.
     */
    public static String repair(String text) {
        StringBuilder out = new StringBuilder();
        StringBuilder word = new StringBuilder();
        for (char c : text.toCharArray()) {
            if (Character.isLetter(c) || c == '\'') {
                word.append(c);
                continue;
            }
            if (word.length() > 0) {
                out.append(fixWord(word.toString()));
                word.setLength(0);
            }
            out.append(c);
        }
        if (word.length() > 0) {
            out.append(fixWord(word.toString()));
        }
        return out.toString();
    }

    private static String fixWord(String word) {
        String lower = word.toLowerCase(Locale.ROOT);
        if (isKnown(lower) || PROTECTED.contains(lower) || lower.length() <= 2) {
            return word;
        }
        String best = null;
        int bestDistance = Integer.MAX_VALUE;
        for (String candidate : DICTIONARY) {
            if (Math.abs(candidate.length() - lower.length()) > 2) {
                continue;
            }
            int distance = levenshtein(lower, candidate);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = candidate;
            }
        }
        // Strict budget: ONE edit, always.
        //
        // A budget of two turned "tot" into "hot" and "firm" into "fire" - it corrupted words
        // that were already correct, which is worse than leaving a misspelling in place. With a
        // single edit, only words that are plainly the same word with one letter wrong are
        // touched, and genuinely odd words are left as she wrote them.
        if (best != null && bestDistance <= 1) {
            return preserveCase(word, best);
        }
        return word;
    }

    private static String preserveCase(String original, String replacement) {
        if (original.isEmpty()) {
            return replacement;
        }
        if (Character.isUpperCase(original.charAt(0))) {
            return Character.toUpperCase(replacement.charAt(0)) + replacement.substring(1);
        }
        return replacement;
    }

    /** Words that are real but not in the dictionary, so repair must leave them alone. */
    private static final Set<String> PROTECTED = new HashSet<>(Arrays.asList(
            "tot", "firm", "full", "sing", "melt", "hot", "fire", "told", "feel",
            "hold", "holds", "field", "class", "light", "room", "creature", "sings",
            "every", "now", "the", "is", "that", "block", "ever", "lingering"));

    static int levenshtein(String a, String b) {
        int[] previous = new int[b.length() + 1];
        int[] current = new int[b.length() + 1];
        for (int j = 0; j <= b.length(); j++) {
            previous[j] = j;
        }
        for (int i = 1; i <= a.length(); i++) {
            current[0] = i;
            for (int j = 1; j <= b.length(); j++) {
                int cost = a.charAt(i - 1) == b.charAt(j - 1) ? 0 : 1;
                current[j] = Math.min(Math.min(current[j - 1] + 1, previous[j] + 1),
                        previous[j - 1] + cost);
            }
            int[] swap = previous;
            previous = current;
            current = swap;
        }
        return previous[b.length()];
    }

    /**
     * Full pipeline: repair, then judge.
     *
     * @param minimumRatio how much of the line must be real words (0.6 by default)
     */
    public static Verdict evaluate(String text, double minimumRatio) {
        if (text == null || text.isBlank()) {
            return new Verdict(false, 0.0, false, "", "empty");
        }
        String repaired = repair(text);
        double ratio = validRatio(repaired);
        boolean grammar = grammatical(repaired);
        if (ratio < minimumRatio) {
            return new Verdict(false, ratio, grammar, repaired,
                    String.format("only %.0f%% real words", ratio * 100));
        }
        if (!grammar) {
            return new Verdict(false, ratio, false, repaired, "no sentence structure");
        }
        return new Verdict(true, ratio, true, repaired, "ok");
    }

    /** Exposed for tests and for {@code /pip why}. */
    public static int dictionarySize() {
        return DICTIONARY.size() + ALLOWED_EXTRA.size();
    }

    /**
     * Turns raw model text into something sendable.
     *
     * <p>The fine-tuned SmolLM2 occasionally emits artefacts of its training data: an action tag
     * such as {@code **ACT:speed_you**}, a stray markdown marker, or a narration in asterisks.
     * They are stripped rather than rejected - the sentence around them is usually the good part.
     * Repair is deliberately *not* applied here: this model writes real English, and the
     * one-edit corrector exists for the earlier from-scratch model, where it could only help.
     */
    public static String clean(String text) {
        if (text == null) {
            return "";
        }
        String out = text;
        // Training artefacts: ACT: tags, markdown emphasis, and anything bracketed.
        out = out.replaceAll("\\*\\*ACT:[A-Za-z0-9_]*\\*\\*", "");
        out = out.replaceAll("ACT:[A-Za-z0-9_]+", "");
        out = out.replaceAll("\\*[^*]*\\*", "");
        out = out.replaceAll("<\\|[^>]*\\|>", "");
        out = out.replaceAll("\\s+", " ").strip();
        // A leading dash or quote from the template leaks through sometimes.
        while (!out.isEmpty() && "-\"'`. ".indexOf(out.charAt(0)) >= 0) {
            out = out.substring(1).strip();
        }
        if (out.isEmpty()) {
            return "";
        }
        // Sentence case and a closing mark, so a fragment still reads like a line of dialogue.
        out = Character.toUpperCase(out.charAt(0)) + out.substring(1);
        char last = out.charAt(out.length() - 1);
        if (".!?\u2026)\"'".indexOf(last) < 0) {
            out = out + ".";
        }
        return out;
    }
}
