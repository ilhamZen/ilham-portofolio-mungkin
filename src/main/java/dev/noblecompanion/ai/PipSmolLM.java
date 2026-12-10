package dev.noblecompanion.ai;

import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.locks.ReentrantLock;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/**
 * Pip's voice: a 135M fine-tuned SmolLM2 running fully offline inside the plugin.
 *
 * <h2>Why a real language model</h2>
 * Earlier attempts trained a small model from scratch and produced fragments like "fenelco" for
 * "feel". A pretrained instruct model already knows English; the fine-tune only teaches it *who it
 * is*, which needs a fraction of the data and produces fluent sentences immediately.
 *
 * <h2>Speed</h2>
 * Generation keeps the KV cache between steps, so each new token costs one forward pass over a
 * single position rather than re-reading the whole prompt. Without the cache, a 40-token reply is
 * quadratic in prompt length and hopeless on a server thread.
 *
 * <h2>Threading</h2>
 * ONNX sessions are not reentrant, so a lock serialises generation. Callers must run this off the
 * server thread; {@link PipConstrainedDecoder} enforces that and a hard timeout.
 */
public final class PipSmolLM {

    private static final String MODEL_RESOURCE = "/models/pip_smollm.onnx";
    private static final String VOCAB_RESOURCE = "/models/pip_smol_vocab.txt";
    private static final String META_RESOURCE = "/models/pip_smol_meta.txt";

    /** Prompt template, matching the fine-tune exactly. */
    private static final String TEMPLATE =
            "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n"
                    + "<|im_start|>assistant\n";

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final PipBpeTokenizer tokenizer;
    private final ReentrantLock lock = new ReentrantLock();
    private final Random random = new Random();

    private final int layers;
    private final int kvHeads;
    private final int headDim;
    private final int seqLen;
    private final int imEnd;

    private volatile boolean healthy;
    private volatile String failure;
    private PipBpeTokenizer vocab;

    public PipSmolLM() {
        OrtEnvironment env = null;
        OrtSession created = null;
        int layerCount = 0;
        int heads = 0;
        int dim = 0;
        int sequence = 0;
        int endId = 2;
        PipBpeTokenizer loaded = null;
        try {
            for (String line : readLines(META_RESOURCE)) {
                String[] parts = line.split("=");
                if (parts.length != 2) {
                    continue;
                }
                switch (parts[0].trim()) {
                    case "layers" -> layerCount = Integer.parseInt(parts[1].trim());
                    case "kv_heads" -> heads = Integer.parseInt(parts[1].trim());
                    case "head_dim" -> dim = Integer.parseInt(parts[1].trim());
                    case "seq" -> sequence = Integer.parseInt(parts[1].trim());
                    default -> {
                    }
                }
            }
            vocab = new PipBpeTokenizer();
            endId = vocab.endOfTurnId() > 0 ? vocab.endOfTurnId() : 2;
            loaded = vocab;

            env = OrtEnvironment.getEnvironment();
            byte[] model = readResource(MODEL_RESOURCE);
            OrtSession.SessionOptions options = new OrtSession.SessionOptions();
            options.setIntraOpNumThreads(2);
            options.setInterOpNumThreads(1);
            created = env.createSession(model, options);
        } catch (Throwable throwable) {
            failure = throwable.getMessage();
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
        this.layers = layerCount;
        this.kvHeads = heads;
        this.headDim = dim;
        this.seqLen = sequence;
        this.imEnd = endId;
        this.tokenizer = loaded;
        this.healthy = created != null;
    }

    public boolean healthy() {
        return healthy;
    }

    public String failureReason() {
        return failure;
    }

    public int vocabularySize() {
        return tokenizer == null ? 0 : tokenizer.vocabularySize();
    }

    // ---- generation -------------------------------------------------------------------
    /**
     * Writes one line for a described situation.
     *
     * @param situation what she can currently see, e.g. "The player is underground and hungry."
     * @return her reply, or null if the model is unavailable
     */
    public String speak(String system, String situation, float temperature, int maxTokens) {
        if (!healthy || session == null) {
            return null;
        }
        lock.lock();
        try {
            int[] prompt = encode(String.format(TEMPLATE, system, situation));
            if (prompt.length == 0 || prompt.length >= seqLen) {
                return null;
            }

            // Fixed-size prompt buffers: the exported graph has a static sequence length.
            long[][] ids = new long[1][seqLen];
            long[][] mask = new long[1][seqLen];
            long[][] position = new long[1][seqLen];
            for (int i = 0; i < prompt.length; i++) {
                ids[0][i] = prompt[i];
                mask[0][i] = 1;
                position[0][i] = i;
            }
            int tip = prompt.length - 1;

            Map<String, OnnxTensor> cache = new LinkedHashMap<>();
            List<Integer> produced = new ArrayList<>();

            for (int step = 0; step < maxTokens; step++) {
                OnnxTensor out = run(ids, mask, position, cache);
                if (out == null) {
                    return null;
                }
                float[][] logits = (float[][]) out.getValue();
                int next = sample(logits[0], temperature);
                out.close();

                if (next == imEnd || next < 0) {
                    break;
                }
                produced.add(next);
                String text = decode(produced);
                if (text.endsWith(".") || text.endsWith("!") || text.endsWith("?")
                        || text.endsWith("…")) {
                    if (text.length() > 12) {
                        break;
                    }
                }

                // Slide the single-token window forward and extend the mouth.
                ids[0][0] = next;
                mask[0][0] = 1;
                position[0][0] = ++tip;
                for (int i = 1; i < seqLen; i++) {
                    mask[0][i] = 1;
                }
            }
            String text = decode(produced).trim();
            return text.isEmpty() ? null : text;
        } catch (Throwable throwable) {
            failure = throwable.getMessage();
            return null;
        } finally {
            lock.unlock();
        }
    }

    private OnnxTensor run(long[][] ids, long[][] mask, long[][] position,
                           Map<String, OnnxTensor> cache) throws OrtException {
        Map<String, OnnxTensor> feeds = new LinkedHashMap<>();
        feeds.put("input_ids", OnnxTensor.createTensor(environment, ids));
        feeds.put("attention_mask", OnnxTensor.createTensor(environment, mask));
        feeds.put("position_ids", OnnxTensor.createTensor(environment, position));
        // Create the empty cache tensor once, outside a lambda: OrtException is checked, so it
        // cannot be thrown from inside computeIfAbsent.
        OnnxTensor empty = emptyTensor(environment, kvHeads, headDim);
        for (int layer = 0; layer < layers; layer++) {
            String key = "past_key_values." + layer + ".key";
            String value = "past_key_values." + layer + ".value";
            feeds.put(key, cache.containsKey(key) ? cache.get(key) : empty);
            feeds.put(value, cache.containsKey(value) ? cache.get(value) : empty);
        }

        OrtSession.Result result = session.run(feeds);
        try {
            // Logits are output 0; outputs 1..2N are the updated KV cache in layer order.
            OnnxTensor logits = (OnnxTensor) result.get(0);
            float[][] values = (float[][]) logits.getValue();
            OnnxTensor answer = OnnxTensor.createTensor(environment, values);

            // Replace the cache with this step's outputs so the next token attends to everything
            // generated so far. Keeping the old tensors would make her answer as if she had
            // forgotten the prompt - the failure mode that makes output look random.
            Map<String, OnnxTensor> updated = new LinkedHashMap<>();
            for (int layer = 0; layer < layers; layer++) {
                updated.put("past_key_values." + layer + ".key",
                        (OnnxTensor) result.get(1 + layer * 2));
                updated.put("past_key_values." + layer + ".value",
                        (OnnxTensor) result.get(2 + layer * 2));
            }
            cache.clear();
            cache.putAll(updated);
            return answer;
        } finally {
            for (OnnxTensor tensor : feeds.values()) {
                tensor.close();
            }
            // The cache tensors referenced by `cache` now belong to the caller; the Result is
            // released here, so they are copied out above before it closes.
            result.close();
        }
    }

    private static OnnxTensor emptyTensor(OrtEnvironment environment, int heads, int dim)
            throws OrtException {
        return OnnxTensor.createTensor(environment,
                java.nio.FloatBuffer.allocate(0), new long[]{1, heads, 0, dim});
    }

    // ---- text ------------------------------------------------------------------------
    private int[] encode(String text) {
        // Real BPE, not a character fallback. The model was trained on subword tokens; feeding it
        // individual characters makes every prompt look like a foreign language and silently
        // destroys output while everything else appears healthy.
        return tokenizer.encode(text);
    }

    private String decode(List<Integer> ids) {
        return tokenizer.decode(ids);
    }

    private int sample(float[] logits, float temperature) {
        double max = Double.NEGATIVE_INFINITY;
        for (float value : logits) {
            max = Math.max(max, value / temperature);
        }
        double[] probs = new double[logits.length];
        double total = 0.0;
        for (int i = 0; i < logits.length; i++) {
            probs[i] = Math.exp(logits[i] / temperature - max);
            total += probs[i];
        }
        double pick = random.nextDouble() * total;
        double running = 0.0;
        for (int i = 0; i < probs.length; i++) {
            running += probs[i];
            if (running >= pick) {
                return i;
            }
        }
        return probs.length - 1;
    }

    // ---- resources ---------------------------------------------------------------------
    private static byte[] readResource(String path) {
        try (InputStream stream = PipSmolLM.class.getResourceAsStream(path)) {
            if (stream == null) {
                throw new IllegalStateException("missing resource " + path);
            }
            return stream.readAllBytes();
        } catch (Exception exception) {
            throw new IllegalStateException("could not read " + path, exception);
        }
    }

    private static List<String> readLines(String path) {
        return new String(readResource(path), StandardCharsets.UTF_8).lines().toList();
    }

    /** Exposed so the loader can read ~95 MB of weights without copying them twice. */
    public static byte[] readModelResource(String path) {
        return PipSmolLM.readResource(path);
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
