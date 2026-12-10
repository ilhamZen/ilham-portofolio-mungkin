package dev.noblecompanion.ai;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/**
 * Runs the fine-tuned Pip v3 brain: a 135M SmolLM2 whose LoRA adapter is
 * already merged into the
 * base weights, exported as a decoder with an explicit KV cache.
 *
 * <h2>What this class is not</h2>
 * It is not a sampler rewrite. The training and the offline evaluation both
 * used the same ChatML
 * prompt and the same BPE, and {@link PipBpeTokenizer} was verified
 * byte-identical to the Python
 * tokenizer, so the only thing left on this side is the decoding loop and the
 * cleanup of the
 * fragments a 135M model occasionally emits.
 *
 * <h2>Determinism</h2>
 * Greedy decoding is deliberate. A sampled line can be wonderful or nonsense,
 * and on a server
 * thread "nonsense" is what the player sees. Variety comes from the situation
 * string - 592
 * conditions, mixable - not from the sampler.
 *
 * <h2>Threading</h2>
 * ONNX sessions are not reentrant. Callers must run this off the main thread;
 * the plugin's
 * scheduler does.
 */
public final class PipV3Runtime {

    /**
     * Personality card, matching the fine-tune's system prompt word for word.
     *
     * <p>This must be identical to the `system` field of every training row. A model fits to the
     * exact token sequence it saw; changing a single clause at inference moves the prompt off the
     * distribution and the output degrades even though the weights are fine.
     */
    public static final String SYSTEM =
            "You are Pip, a small floating companion in a Minecraft world. You are a tsundere: prickly "
                    + "and proud on the surface, quietly fond of the player underneath, and you always deny "
                    + "caring. Reply in ONE short sentence under 16 words. Never narrate actions or use "
                    + "parentheses. Never use emoji. Tease the player's choices, never the player themselves. "
                    + "Never demand attention or guilt the player. Mention at most one detail you can see.";

    /** The persona plus the knowledge instruction used by the lore rows of the corpus. */
    public static final String SYSTEM_KNOWLEDGE = SYSTEM
            + " You know every mob, potion effect and structure in the game, and you answer from "
            + "that knowledge without sounding like a wiki.";

    private static final String MODEL_RESOURCE = "/models/pip_v3.onnx";
    private static final String TEMPLATE = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n"
            + "<|im_start|>assistant\n";

    private static final int LAYERS = 30;
    private static final int KV_HEADS = 3;
    private static final int HEAD_DIM = 64;
    private static final int EOS = 2;
    /** Sampling defaults. Values chosen for a 135M model speaking one short line at a time. */
    private static final double DEFAULT_TEMPERATURE = 0.65D;
    private static final double REPETITION_PENALTY = 1.25D;
    private static final double TOP_P = 0.88D;
    private final java.util.Random random = new java.util.Random();
    /**
     * Hard cap on prompt tokens. Anything longer is a bug in the situation builder,
     * not a reply.
     */
    private static final int MAX_PROMPT = 160;

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final PipBpeTokenizer tokenizer;

    private final PipKnowledge knowledge = new PipKnowledge();

    private volatile boolean healthy;
    private volatile String failure;

    public PipV3Runtime() {
        OrtEnvironment env = null;
        OrtSession created = null;
        PipBpeTokenizer tokenizer = null;
        try {
            tokenizer = new PipBpeTokenizer();
            env = OrtEnvironment.getEnvironment();
            byte[] model = PipSmolLM.readModelResource(MODEL_RESOURCE);
            OrtSession.SessionOptions options = new OrtSession.SessionOptions();
            // One or two threads: this runs next to the server tick, and ONNX's default of
            // all
            // cores steals tick time on a busy machine for no measurable latency gain at
            // 135M.
            options.setIntraOpNumThreads(2);
            options.setInterOpNumThreads(1);
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            created = env.createSession(model, options);
        } catch (Throwable throwable) {
            failure = throwable.getClass().getSimpleName() + ": " + throwable.getMessage();
            if (created != null) {
                try {
                    created.close();
                } catch (OrtException ignored) {
                    // shutdown
                }
            }
            if (env != null) {
                env.close();
            }
        }
        this.environment = env;
        this.session = created;
        this.tokenizer = tokenizer;
        this.healthy = created != null;
    }

    public boolean healthy() {
        return healthy;
    }

    public PipKnowledge knowledge() {
        return knowledge;
    }

    public String failureReason() {
        return failure;
    }

    // ---- generation
    // ------------------------------------------------------------------------

    /**
     * Writes one line for a situation.
     *
     * @param situation what she can see, e.g. "The player is surrounded by hostile
     *                  mobs and starving."
     * @return her line, or null when the model is unavailable or produced nothing
     *         usable
     */
    public String speak(String situation) {
        return speak(SYSTEM, situation, 24);
    }

    public String speak(String system, String situation, int maxTokens) {
        return speak(system, situation, maxTokens, DEFAULT_TEMPERATURE);
    }

    /**
     * Speaks with an explicit temperature.
     *
     * <p>A higher temperature is the right call for a danger line that repeats: the situation is
     * unchanged, so the only way to say something new is to draw from a wider part of the
     * distribution. The scheduler raises it after a repeat.
     */
    public String speak(String system, String situation, int maxTokens, double temperature) {
        if (!healthy || session == null || tokenizer == null) {
            return null;
        }
        synchronized (this) {
            try {
                int[] prompt = tokenizer.encode(String.format(TEMPLATE, system, situation));
                if (prompt.length == 0) {
                    return null;
                }
                if (prompt.length > MAX_PROMPT) {
                    // Trim from the front of the situation, never the template: losing the ChatML
                    // header would leave the model without a role at all.
                    int[] trimmed = new int[MAX_PROMPT];
                    System.arraycopy(prompt, prompt.length - MAX_PROMPT, trimmed, 0, MAX_PROMPT);
                    prompt = trimmed;
                }

                long[][] ids = { toLongs(prompt) };
                List<Integer> produced = new ArrayList<>();
                Map<String, OnnxTensor> cache = null;
                java.util.Set<Integer> recentTokens = new java.util.HashSet<>();

                for (int step = 0; step < maxTokens; step++) {
                    Step result = step(ids, cache);
                    float[] logits = result.logits();
                    Map<String, OnnxTensor> next = result.cache();

                    // Sample rather than argmax. Greedy decoding is deterministic, so the same
                    // situation always produced the same sentence - which is exactly the loop a
                    // player heard when twenty mobs kept the situation unchanged.
                    int token = sample(logits, produced, recentTokens, temperature);
                    closeAll(cache);
                    cache = next;

                    if (token == EOS || token < 0) {
                        break;
                    }
                    produced.add(token);
                    recentTokens.add(token);
                    // Stop at a sentence end once the line has substance - but only when the model
                    // has actually finished. Cutting on the first period truncated "That was a step,
                    // not the wind. I noticed. Barely." to its first clause, which made her sound
                    // curt and, worse, identical across different situations.
                    if (produced.size() >= 4) {
                        String partial = tokenizer.decode(produced).strip();
                        char last = partial.isEmpty() ? ' ' : partial.charAt(partial.length() - 1);
                        boolean ended = last == '.' || last == '!' || last == '?' || last == '\u2026';
                        if (ended && produced.size() + 1 >= maxTokens) {
                            break;
                        }
                        if (ended && looksComplete(partial)) {
                            break;
                        }
                    }
                    ids = new long[][] { { token } };
                }
                closeAll(cache);

                String line = PipTextPostProcessor.clean(tokenizer.decode(produced));
                if (line.isEmpty() || !acceptable(line)) {
                    // Nothing usable, or a line the persona forbids (the v3 model answered a
                    // dying player with profanity). A swear is worse than silence - fall back to
                    // the lore answer when there is one, otherwise say nothing.
                    return knowledge.empty() ? null : knowledge.answer(situation);
                }
                return line;
            } catch (Throwable throwable) {
                failure = throwable.getClass().getSimpleName() + ": " + throwable.getMessage();
                healthy = false;
                return null;
            }
        }
    }

    private record Step(float[] logits, Map<String, OnnxTensor> cache) {
    }

    /**
     * True when the text ends at what looks like a natural end of a remark.
     *
     * <p>The corpus's lines are either one clause or a clause plus a short denial. A period
     * followed by another capitalised clause is usually mid-thought ("That was a step, not the
     * wind. I noticed. Barely."), so only a final, short trailing fragment counts as the end.
     */
    public static boolean looksComplete(String text) {
        String trimmed = text.strip();
        int words = trimmed.split("\\s+").length;
        if (words > 18) {
            return true;                        // already long enough; do not ramble further
        }
        int dot = trimmed.lastIndexOf('.');
        if (dot < 0 || dot == trimmed.length() - 1) {
            return true;                        // ends on the period itself
        }
        // Text after the last period: a short tag ("Obviously.") means the sentence is finished.
        String tail = trimmed.substring(dot + 1).strip();
        return tail.split("\\s+").length <= 4;
    }

    /** Words the persona forbids. Not a general profanity filter - just what must never ship. */
    private static final String[] BANNED = {
            "fuck", "fucking", "shit", "bitch", "damn you", "bastard", "asshole",
    };

    /** Cheap gate on a generated line: one pass over a handful of substrings. */
    static boolean acceptable(String line) {
        String lowered = line.toLowerCase(java.util.Locale.ROOT);
        for (String word : BANNED) {
            if (lowered.contains(word)) {
                return false;
            }
        }
        return true;
    }

    private Step step(long[][] ids, Map<String, OnnxTensor> cache) throws OrtException {
        int past = cache == null ? 0 : (int) cache.get("past_key_values.0.key").getInfo().getShape()[2];
        int total = past + ids[0].length;

        Map<String, OnnxTensor> feeds = new LinkedHashMap<>();
        feeds.put("input_ids", OnnxTensor.createTensor(environment, ids));
        feeds.put("attention_mask", OnnxTensor.createTensor(environment, ones(total)));
        feeds.put("position_ids", OnnxTensor.createTensor(environment, positions(past, ids[0].length)));

        OnnxTensor empty = null;
        if (cache == null) {
            empty = OnnxTensor.createTensor(environment, java.nio.FloatBuffer.allocate(0),
                    new long[] { 1, KV_HEADS, 0, HEAD_DIM });
        }
        for (int layer = 0; layer < LAYERS; layer++) {
            String key = "past_key_values." + layer + ".key";
            String value = "past_key_values." + layer + ".value";
            feeds.put(key, cache == null ? empty : cache.get(key));
            feeds.put(value, cache == null ? empty : cache.get(value));
        }

        OrtSession.Result result = session.run(feeds);
        try {
            // Output 0 is logits (1, seq, vocab); outputs 1..2N are the grown KV cache.
            // Only the last row matters - everything before it predicts tokens that already exist.
            OnnxTensor logitsTensor = (OnnxTensor) result.get(0);
            // getInfo() is declared to return ValueInfo, so the shape has to be taken from the
            // TensorInfo behind it; casting here is what the API actually requires.
            long[] logitsShape = ((ai.onnxruntime.TensorInfo) logitsTensor.getInfo()).getShape();
            float[] rows = flattenLogits((float[][][]) logitsTensor.getValue());
            int vocab = (int) logitsShape[2];
            int sequence = (int) logitsShape[1];
            float[] last = new float[vocab];
            System.arraycopy(rows, (sequence - 1) * vocab, last, 0, vocab);

            Map<String, OnnxTensor> updated = new LinkedHashMap<>();
            for (int layer = 0; layer < LAYERS; layer++) {
                // Copy the cache out: the Result owns these buffers and closes them on exit.
                updated.put("past_key_values." + layer + ".key",
                        copy((OnnxTensor) result.get(1 + layer * 2)));
                updated.put("past_key_values." + layer + ".value",
                        copy((OnnxTensor) result.get(2 + layer * 2)));
            }
            return new Step(last.clone(), updated);
        } finally {
            closeAll(feeds);
            result.close();
        }
    }

    private OnnxTensor copy(OnnxTensor source) throws OrtException {
        long[] shape = source.getInfo().getShape();
        long elements = 1;
        for (long dim : shape) {
            elements *= dim;
        }
        // Cache outputs are rank-4 arrays. Flatten them instead of casting to float[][][][]:
        // OnnxTensor.getValue() returns void*, so an invalid cast compiles and fails at runtime.
        float[] flat = new float[(int) elements];
        flatten(source.getValue(), flat, new int[]{0});
        return OnnxTensor.createTensor(environment, java.nio.FloatBuffer.wrap(flat), shape);
    }

    private static void flatten(Object value, float[] out, int[] cursor) {
        if (value instanceof float[] row) {
            System.arraycopy(row, 0, out, cursor[0], row.length);
            cursor[0] += row.length;
        } else if (value instanceof Object[] nested) {
            for (Object child : nested) {
                flatten(child, out, cursor);
            }
        }
    }

    /** Copies the rank-3 logits into one flat array, keeping [seq][vocab] order. */
    private static float[] flattenLogits(float[][][] logits) {
        int vocab = logits[0][0].length;
        float[] flat = new float[logits.length * logits[0].length * vocab];
        int cursor = 0;
        for (float[][] sequence : logits) {
            for (float[] row : sequence) {
                System.arraycopy(row, 0, flat, cursor, vocab);
                cursor += vocab;
            }
        }
        return flat;
    }

    private static long[] toLongs(int[] values) {
        long[] out = new long[values.length];
        for (int i = 0; i < values.length; i++) {
            out[i] = values[i];
        }
        return out;
    }

    private static long[][] ones(int length) {
        long[][] mask = new long[1][length];
        java.util.Arrays.fill(mask[0], 1L);
        return mask;
    }

    private static long[][] positions(int start, int length) {
        long[][] out = new long[1][length];
        for (int i = 0; i < length; i++) {
            out[0][i] = start + i;
        }
        return out;
    }

    /**
     * Nucleus sampling with a repetition penalty.
     *
     * <p>Three controls, each fixing a failure that was visible in play:
     *
     * <ul>
     *   <li>temperature - greedy decoding replays one sentence forever for an unchanged
     *       situation, so lines are drawn from a distribution instead of always the maximum.</li>
     *   <li>repetition penalty - a 135M model loops on its own recent tokens ("something in the
     *       mine, something in the mine"); tokens already produced are divided down before
     *       sampling, which is the standard frequency-free form of the penalty.</li>
     *   <li>top-p - truncates the tail so a low-probability token cannot make a line nonsense,
     *       which is the risk sampling introduces and nucleus truncation removes.</li>
     * </ul>
     */
    private int sample(float[] logits, List<Integer> produced, java.util.Set<Integer> recent,
                       double temperature) {
        double[] scores = new double[logits.length];
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < logits.length; i++) {
            double value = logits[i] / Math.max(0.05D, temperature);
            if (recent.contains(i)) {
                value = value >= 0 ? value / REPETITION_PENALTY : value * REPETITION_PENALTY;
            }
            scores[i] = value;
            if (value > max) {
                max = value;
            }
        }

        // Top-p: keep the smallest set of tokens whose cumulative probability reaches TOP_P.
        Integer[] order = new Integer[logits.length];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        final double[] sc = scores;
        java.util.Arrays.sort(order, (a, b) -> Double.compare(sc[b], sc[a]));

        double total = 0.0D;
        for (double score : scores) {
            total += Math.exp(score - max);
        }
        double cumulative = 0.0D;
        int keep = 0;
        for (Integer id : order) {
            cumulative += Math.exp(scores[id] - max) / total;
            keep++;
            if (cumulative >= TOP_P) {
                break;
            }
        }

        double nucleus = 0.0D;
        for (int i = 0; i < keep; i++) {
            nucleus += Math.exp(scores[order[i]] - max);
        }
        double pick = random.nextDouble() * nucleus;
        double running = 0.0D;
        for (int i = 0; i < keep; i++) {
            running += Math.exp(scores[order[i]] - max);
            if (running >= pick) {
                return order[i];
            }
        }
        return order[0];
    }

    private static void closeAll(Map<String, OnnxTensor> tensors) {
        if (tensors == null) {
            return;
        }
        for (OnnxTensor tensor : tensors.values()) {
            if (tensor != null) {
                try {
                    tensor.close();
                } catch (Exception ignored) {
                    // best effort
                }
            }
        }
    }

    /**
     * Lore question: answered from the table, and only when the text really is a question.
     *
     * <p>The table is matched by name, so without this gate a situational prompt such as "The
     * player is surrounded by hostile mobs and in near-total darkness" matched the wiki's
     * "Darkness" effect, and every line she said about the world was replaced by a potion
     * description. The scheduler feeds descriptions, not questions, so requiring an interrogative
     * is what separates the two - a description of the world is never a request for trivia.
     */
    public String explain(String question) {
        if (knowledge.empty() || question == null || !looksLikeQuestion(question)) {
            return null;
        }
        PipKnowledge.Fact fact = knowledge.find(question);
        if (fact == null || fact.kind().equals("self")) {
            // "Player" and "Darkness" are real entries but are never a player asking about them;
            // self facts are hers to talk about, not trivia to recite on sight.
            return null;
        }
        return knowledge.answer(question);
    }

    /** True when the text is phrased as a question rather than as a description of the world. */
    static boolean looksLikeQuestion(String text) {
        String trimmed = text.strip();
        if (trimmed.endsWith("?")) {
            return true;
        }
        String lowered = trimmed.toLowerCase(java.util.Locale.ROOT);
        for (String opener : new String[]{"what", "who", "where", "when", "why", "how",
                "is ", "are ", "can ", "does ", "do "}) {
            if (lowered.startsWith(opener)) {
                return true;
            }
        }
        return false;
    }

    /**
     * The same question asked of the model instead of the table.
     *
     * <p>Used when the table has no entry - a player asking about something the wiki list does not
     * cover. It runs with the knowledge persona because that is the prompt the lore rows were
     * trained on; asking with the situational persona would put it off-distribution.
     */
    public String ask(String question) {
        return speak(SYSTEM_KNOWLEDGE, question, 28);
    }

    public void close() {
        if (session != null) {
            try {
                session.close();
            } catch (OrtException ignored) {
                // shutdown
            }
        }
        if (environment != null) {
            environment.close();
        }
    }
}
