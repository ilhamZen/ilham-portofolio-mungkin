package dev.noblecompanion.ai;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Byte-pair encoding, implemented to match the `tokenizers` library the model was trained with.
 *
 * <h2>Why this file exists</h2>
 * A character-level fallback was tried first and produced gibberish: the model was trained on BPE
 * subwords and given individual letters, so every prompt looked like a different language to it.
 * A language model is only as good as its tokenizer - feeding it the wrong segmentation silently
 * destroys output while every other component looks healthy.
 *
 * <h2>The algorithm</h2>
 * <ol>
 *   <li>Split text on the ByteLevel regex, so words and whitespace are separated the same way the
 *       reference implementation does.</li>
 *   <li>Map each UTF-8 byte to its printable symbol (space becomes {@code Ġ}).</li>
 *   <li>Repeatedly apply the lowest-ranked adjacent merge until none applies.</li>
 *   <li>Look each final piece up in the vocabulary.</li>
 * </ol>
 *
 * Merge ranks are applied greedily by rank, not left-to-right position - that ordering is what
 * makes the result identical to the training-time tokenizer.
 */
public final class PipBpeTokenizer {

    /** ByteLevel alphabet: byte value -> the printable character it stands for. */
    private static final String[] BYTE_TO_SYMBOL = new String[256];

    static {
        int n = 0;
        for (int b = 33; b <= 126; b++) {
            BYTE_TO_SYMBOL[b] = String.valueOf((char) b);
            n++;
        }
        for (int b = 161; b <= 172; b++) {
            BYTE_TO_SYMBOL[b] = String.valueOf((char) b);
        }
        for (int b = 174; b <= 255; b++) {
            BYTE_TO_SYMBOL[b] = String.valueOf((char) b);
        }
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            if (BYTE_TO_SYMBOL[b] == null) {
                BYTE_TO_SYMBOL[b] = String.valueOf((char) (256 + extra));
                extra++;
            }
        }
    }

    private final Map<String, Integer> vocabulary = new HashMap<>();
    private final List<String> inverse = new ArrayList<>();
    private final Map<String, Integer> mergeRanks = new HashMap<>();
    private final Map<String, Integer> cache = new HashMap<>();

    public PipBpeTokenizer() {
        loadVocabulary();
        loadMerges();
    }

    private void loadVocabulary() {
        try (BufferedReader reader = open("/models/pip_smol_vocab.txt")) {
            String line;
            int id = 0;
            while ((line = reader.readLine()) != null) {
                vocabulary.put(line, id);
                inverse.add(line);
                id++;
            }
        } catch (Exception exception) {
            throw new IllegalStateException("could not load tokenizer vocabulary", exception);
        }
    }

    private void loadMerges() {
        try (BufferedReader reader = open("/models/pip_smol_merges.txt")) {
            String line;
            int rank = 0;
            while ((line = reader.readLine()) != null) {
                if (!line.isEmpty()) {
                    mergeRanks.put(line, rank);
                }
                rank++;
            }
        } catch (Exception exception) {
            throw new IllegalStateException("could not load tokenizer merges", exception);
        }
    }

    private static BufferedReader open(String path) {
        InputStream stream = PipBpeTokenizer.class.getResourceAsStream(path);
        if (stream == null) {
            throw new IllegalStateException("missing resource " + path);
        }
        return new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8));
    }

    public int vocabularySize() {
        return inverse.size();
    }

    public String token(int id) {
        return id >= 0 && id < inverse.size() ? inverse.get(id) : null;
    }

    public int idOf(String token) {
        return vocabulary.getOrDefault(token, -1);
    }

    // ---- encoding ----------------------------------------------------------------------
    /**
     * Control tokens of the ChatML template. They must never be segmented by BPE.
     *
     * <p>HuggingFace's tokenizer treats these as "added tokens": matched literally, mapped to one
     * id, before any byte-pair merging runs. A BPE implementation that only knows the merge table
     * instead splits {@code <|im_start|>} into seven ordinary pieces, so the model receives
     * {@code [44, 108, 306, 79, 3738, 108, 46]} where the trainer fed it {@code [1]}. The prompt
     * then looks like a foreign language: the weights are fine, the input is not, and the output
     * degrades to exactly the nonsense this engine produced.
     */
    private static final String[][] CONTROL_TOKENS = {
            {"<|im_start|>", "im_start"},
            {"<|im_end|>", "im_end"},
            {"<|endoftext|>", "endoftext"},
    };

    /** Encodes text to token ids, honouring the ChatML control tokens literally. */
    public int[] encode(String text) {
        List<Integer> ids = new ArrayList<>();
        int cursor = 0;
        while (cursor < text.length()) {
            int matched = -1;
            int matchedLength = 0;
            for (String[] control : CONTROL_TOKENS) {
                if (text.startsWith(control[0], cursor)) {
                    Integer id = vocabulary.get(control[0]);
                    if (id != null) {
                        matched = id;
                        matchedLength = control[0].length();
                        break;
                    }
                }
            }
            if (matched >= 0) {
                ids.add(matched);
                cursor += matchedLength;
                continue;
            }
            // Take the run of ordinary text up to the next control token and BPE that alone.
            int next = text.length();
            for (String[] control : CONTROL_TOKENS) {
                int at = text.indexOf(control[0], cursor);
                if (at >= 0) {
                    next = Math.min(next, at);
                }
            }
            int[] plain = encodePlain(text.substring(cursor, next));
            for (int id : plain) {
                ids.add(id);
            }
            cursor = next;
        }
        int[] out = new int[ids.size()];
        for (int i = 0; i < ids.size(); i++) {
            out[i] = ids.get(i);
        }
        return out;
    }

    private int[] encodePlain(String text) {
        List<Integer> ids = new ArrayList<>();
        for (String word : splitWords(text)) {
            for (String piece : encodeWord(word)) {
                Integer id = vocabulary.get(piece);
                if (id != null) {
                    ids.add(id);
                    continue;
                }
                // A merged piece missing from the vocabulary falls back to its bytes - never to its
                // characters. Looking up the raw character skipped the ByteLevel mapping, so a
                // newline was searched for as U+000A and matched some unrelated token (216) instead
                // of the byte-level Ċ (198) the model was trained on.
                for (byte b : piece.getBytes(StandardCharsets.UTF_8)) {
                    Integer single = vocabulary.get(BYTE_TO_SYMBOL[b & 0xFF]);
                    if (single != null) {
                        ids.add(single);
                    }
                }
            }
        }
        int[] out = new int[ids.size()];
        for (int i = 0; i < ids.size(); i++) {
            out[i] = ids.get(i);
        }
        return out;
    }

    /**
     * Reproduces the tokenizer's pre-tokenizer chain, in order.
     *
     * <p>The real chain is {@code Sequence(Digits(individual_digits=True), ByteLevel(use_regex=True))}.
     * That means <b>every digit is its own piece before byte-level splitting</b>, and the byte-level
     * regex splits on word boundaries and newlines. A simpler "split on whitespace" produced
     * different pieces for exactly the strings that matter - {@code creeper?} became one piece where
     * the model expects {@code creep}+{@code er}+{@code ?}, and {@code \n} became its own word where
     * the model expects the byte-level newline token.
     *
     * <p>A leading space is attached to the following word (as the regex's {@code \s*\S+} does),
     * because that is what produces the {@code Ġ} forms the vocabulary contains.
     */
    private static List<String> splitWords(String text) {
        List<String> words = new ArrayList<>();
        StringBuilder current = new StringBuilder();
        boolean pendingSpace = false;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            boolean digit = c >= '0' && c <= '9';
            boolean space = Character.isWhitespace(c);
            if (space) {
                // A newline is never part of a word; every other whitespace belongs to the next.
                if (c == '\n' || c == '\r') {
                    flush(words, current);
                    words.add(String.valueOf(c));
                    pendingSpace = false;
                } else {
                    flush(words, current);
                    pendingSpace = true;
                }
                continue;
            }
            if (digit) {
                // Digits(individual_digits=True): each digit is its own piece, whether or not it
                // is adjacent to letters. "item42" is item + 4 + 2.
                //
                // The pending space still belongs to the digit: in "under 16" the tokenizer emits
                // Ġ + "1" + "6", and dropping that space shifted every following token by one
                // position - a 143-vs-144 length difference that looked like a newline bug.
                flush(words, current);
                words.add((pendingSpace ? " " : "") + c);
                pendingSpace = false;
                continue;
            }
            if (pendingSpace) {
                current.append(' ');
                pendingSpace = false;
            }
            current.append(c);
        }
        flush(words, current);
        return words;
    }

    private static void flush(List<String> words, StringBuilder current) {
        if (current.length() > 0) {
            words.add(current.toString());
            current.setLength(0);
        }
    }

    /** Maps a word to ByteLevel symbols, then applies merges by rank. */
    private List<String> encodeWord(String word) {
        List<String> symbols = new ArrayList<>();
        for (byte b : word.getBytes(StandardCharsets.UTF_8)) {
            symbols.add(BYTE_TO_SYMBOL[b & 0xFF]);
        }
        while (symbols.size() > 1) {
            int bestRank = Integer.MAX_VALUE;
            int bestIndex = -1;
            String bestMerge = null;
            for (int i = 0; i < symbols.size() - 1; i++) {
                String pair = symbols.get(i) + " " + symbols.get(i + 1);
                Integer rank = mergeRanks.get(pair);
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestIndex = i;
                    bestMerge = symbols.get(i) + symbols.get(i + 1);
                }
            }
            if (bestIndex < 0) {
                break;
            }
            symbols.set(bestIndex, bestMerge);
            symbols.remove(bestIndex + 1);
        }
        return symbols;
    }

    // ---- decoding ------------------------------------------------------------------------
    /** Turns token ids back into text, restoring spaces from the Ġ marker. */
    public String decode(List<Integer> ids) {
        StringBuilder builder = new StringBuilder();
        for (int id : ids) {
            String token = token(id);
            if (token == null) {
                continue;
            }
            // Three markers appear in this vocabulary and all three must be undone:
            //   Ġ (U+0120) leading space, Ċ (U+010A) newline, č (U+010D) tab.
            // Only Ġ was handled, so a line that began with a newline token reached the player as
            // "ĊYour presence..." - the model was right and the decoder was wrong.
            String text = token.replace('\u0120', ' ').replace('\u010A', '\n')
                    .replace('\u010D', '\t');
            builder.append(text);
        }
        return builder.toString().replaceAll("\\s+", " ").strip();
    }

    public int endOfTurnId() {
        return idOf("<|im_end|>");
    }
}
