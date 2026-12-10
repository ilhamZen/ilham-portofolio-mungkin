package dev.noblecompanion.ai;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.locks.ReentrantLock;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/**
 * Pip's BPE speech model.
 *
 * <h2>Why this exists</h2>
 * The previous model predicted single characters, so it could only ever approximate words
 * phonetically - which is exactly how "feel" became "fenelco". This model predicts whole tokens
 * from an 8,000-entry vocabulary in which common words are atomic. A word can no longer be
 * fragmented mid-syllable, because it is a single token.
 *
 * <h2>Bundle format</h2>
 * {@code models/pip_speech.bin} is an int8 ONNX graph, zlib-compressed, then AES-256-GCM
 * encrypted with the same scheme as the drive model. {@code models/tokenizer.json} supplies the
 * vocabulary.
 *
 * <h2>Threading</h2>
 * ONNX sessions are not reentrant, so generation is serialised behind a lock. Callers must run
 * {@link #speak} off the server thread; {@code PipConstrainedDecoder} does exactly that and
 * enforces a 50 ms budget.
 */
public final class PipBpeSpeech {

    private static final String MODEL_RESOURCE = "/models/pip_speech.bin";
    private static final String TOKENIZER_RESOURCE = "/models/tokenizer_vocab.txt";

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final Map<String, Integer> vocabulary = new HashMap<>();
    private final List<String> inverse = new ArrayList<>();
    private final ReentrantLock lock = new ReentrantLock();
    private final Random random = new Random();

    private final int sequence;
    private final int drives;
    private final int eosId;
    private final int padId;

    private volatile boolean healthy;
    private volatile String failure;

    public PipBpeSpeech(char[] passphrase) {
        OrtEnvironment env = null;
        OrtSession created = null;
        int seq = 0;
        int driveCount = 0;
        int eos = 0;
        int pad = 0;
        try {
            loadVocabulary();
            byte[] plaintext = Pitch.decrypt(readResource(MODEL_RESOURCE), passphrase);
            byte[] onnx = Pitch.inflate(plaintext);

            env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions options = new OrtSession.SessionOptions();
            options.setIntraOpNumThreads(1);
            options.setInterOpNumThreads(1);
            created = env.createSession(onnx, options);

            // Sequence length is fixed at training time (SEQ=40). Reading it from the session
            // rather than hard-coding means a future retrain at a different length cannot
            // silently produce an input-shape mismatch at runtime.
            long[] tokenShape = ((ai.onnxruntime.TensorInfo)
                    created.getInputInfo().get("tokens").getInfo()).getShape();
            seq = (int) tokenShape[1];
            long[] driveShape = ((ai.onnxruntime.TensorInfo)
                    created.getInputInfo().get("drives").getInfo()).getShape();
            driveCount = (int) driveShape[1];
            eos = vocabulary.getOrDefault("<eos>", 0);
            pad = vocabulary.getOrDefault("<pad>", 0);
        } catch (Throwable throwable) {
            this.failure = throwable.getMessage();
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
        } finally {
            if (passphrase != null) {
                java.util.Arrays.fill(passphrase, '\0');
            }
        }
        this.environment = env;
        this.session = created;
        this.sequence = seq;
        this.drives = driveCount;
        this.eosId = eos;
        this.padId = pad;
        this.healthy = created != null;
    }

    /** Small helpers shared with the drive model's bundle format. */
    private static final class Pitch {
        private static byte[] decrypt(byte[] blob, char[] passphrase) throws Exception {
            return PipBrainInference.decrypt(blob, passphrase);
        }

        private static byte[] inflate(byte[] data) throws Exception {
            try (java.util.zip.InflaterInputStream stream =
                         new java.util.zip.InflaterInputStream(new java.io.ByteArrayInputStream(data))) {
                return stream.readAllBytes();
            }
        }
    }

    private static byte[] readResource(String path) {
        try (InputStream stream = PipBpeSpeech.class.getResourceAsStream(path)) {
            if (stream == null) {
                throw new IllegalStateException("missing resource " + path);
            }
            return stream.readAllBytes();
        } catch (Exception exception) {
            throw new IllegalStateException("could not read " + path, exception);
        }
    }

    /** Loads the vocabulary in id order; line number is the token id. */
    private void loadVocabulary() throws Exception {
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                PipBpeSpeech.class.getResourceAsStream(TOKENIZER_RESOURCE), StandardCharsets.UTF_8))) {
            String line;
            int id = 0;
            while ((line = reader.readLine()) != null) {
                String token = line.replace("\\n", "\n").replace("\\t", "\t");
                vocabulary.put(token, id);
                inverse.add(token);
                id++;
            }
        }
    }

    public boolean healthy() {
        return healthy;
    }

    public String failureReason() {
        return failure;
    }

    public int vocabularySize() {
        return inverse.size();
    }

    /**
     * Generates one line from the drive vector.
     *
     * <p>A generation that stops almost immediately is not a failure - the model is legitimately
     * unsure. It is retried a few times before giving up, because an empty reply would otherwise
     * be handed to the gate and turn into a template even though the model can do better.
     *
     * @return the raw sentence, or null when the model cannot produce anything usable
     */
    public String speak(float[] driveValues, float temperature) {
        for (int attempt = 0; attempt < 3; attempt++) {
            String line = generateOnce(driveValues, temperature, attempt);
            if (line != null && line.length() >= 6) {
                return line;
            }
        }
        return null;
    }

    private String generateOnce(float[] driveValues, float temperature, int attempt) {
        if (!healthy || driveValues == null || driveValues.length != drives) {
            return null;
        }
        lock.lock();
        try {
            float[][] driveTensor = new float[1][drives];
            System.arraycopy(driveValues, 0, driveTensor[0], 0, drives);

            List<Integer> generated = new ArrayList<>();
            generated.add(eosId);

            try (OnnxTensor driveInput = OnnxTensor.createTensor(environment,
                    java.nio.FloatBuffer.wrap(driveTensor[0]), new long[]{1, drives})) {
                for (int step = 0; step < sequence - 1; step++) {
                    // Stop early once a sentence is complete, but only after enough tokens that
                    // the sentence is worth reading. Stopping at the first period produced
                    // fragments like "I'm not in." and "Just move of thement." - the model
                    // often emits a period mid-thought and then continues.
                    //
                    // NOTE: this inspects the RAW token stream, not decode(). Calling the full
                    // decoder here applied the mojibake repair and punctuation fixes to a partial
                    // sentence, corrupting it ("IâĢĻm", "..Don't").
                    if (step > 12 && generated.size() > 1) {
                        String tail = rawText(generated.subList(1, generated.size())).trim();
                        if (tail.length() >= 18
                                && (tail.endsWith(".") || tail.endsWith("!") || tail.endsWith("?"))) {
                            break;
                        }
                    }
                    long[][] tokenData = new long[1][sequence];
                    int start = Math.max(0, generated.size() - sequence + 1);
                    int position = 0;
                    for (int i = start; i < generated.size(); i++) {
                        tokenData[0][position++] = generated.get(i);
                    }
                    try (OnnxTensor tokenInput = OnnxTensor.createTensor(environment,
                            java.nio.LongBuffer.wrap(tokenData[0]), new long[]{1, sequence});
                         OrtSession.Result result = session.run(
                                 Map.of("tokens", tokenInput, "drives", driveInput))) {
                        float[][][] logits = (float[][][]) result.get(0).getValue();
                        // `position` is how many real tokens are in the window; the prediction for
                        // the next token comes from the last *filled* slot, which is position - 1.
                        float[] last = logits[0][Math.min(sequence - 1, Math.max(0, position - 1))];
                        // A little extra heat on later attempts helps the model escape a state
                        // where it wants to stop immediately.
                        int next = sample(last, temperature + attempt * 0.1F);
                        if (next == eosId || next == padId || next < 0) {
                            break;
                        }
                        // Hard guard against a stuck token. The model occasionally emits the same
                        // token over and over ("Visit.eeeeee the day"), which passes the word-count
                        // gate because the repetition is inside one token run. Three repeats in a
                        // row means the sample is degenerate, so the attempt is abandoned.
                        int run = 1;
                        for (int back = generated.size() - 1;
                             back >= 1 && generated.get(back) == next; back--) {
                            run++;
                        }
                        if (run >= 3) {
                            return null;
                        }
                        generated.add(next);
                    }
                }
            }
            if (generated.size() <= 1) {
                return null;
            }
            return decode(generated.subList(1, generated.size()));
        } catch (OrtException | RuntimeException exception) {
            // Log loudly: swallowing this is what made "speak returns null" invisible for
            // several debugging rounds. The failure message is the only clue available.
            failure = exception.getMessage();
            exception.printStackTrace();
            return null;
        } finally {
            lock.unlock();
        }
    }

    private int sample(float[] logits, float temperature) {
        double max = Double.NEGATIVE_INFINITY;
        for (float value : logits) {
            max = Math.max(max, value / temperature);
        }
        double total = 0.0;
        double[] probabilities = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            probabilities[i] = Math.exp(logits[i] / temperature - max);
            total += probabilities[i];
        }
        double pick = random.nextDouble() * total;
        double running = 0.0;
        for (int i = 0; i < probabilities.length; i++) {
            running += probabilities[i];
            if (running >= pick) {
                return i;
            }
        }
        return probabilities.length - 1;
    }

    /** Concatenates tokens without any repair; used for partial-sequence inspection. */
    private String rawText(List<Integer> ids) {
        StringBuilder out = new StringBuilder();
        for (int id : ids) {
            if (id >= 0 && id < inverse.size()) {
                String token = inverse.get(id);
                if (token != null) {
                    out.append(token.replace('\u0120', ' '));
                }
            }
        }
        return out.toString();
    }

    private String decode(List<Integer> ids) {
        StringBuilder out = new StringBuilder();
        for (int id : ids) {
            if (id >= 0 && id < inverse.size()) {
                String token = inverse.get(id);
                if (token != null) {
                    // ByteLevel BPE marks a leading space with U+0120 (the 'Ġ' glyph). Without this
                    // substitution every word runs together, which is exactly the bug that made
                    // the training-time sampler produce "Iamnotinthemood" while the words
                    // themselves were correct.
                    out.append(token.replace('\u0120', ' '));
                }
            }
        }
        String text = out.toString().replaceAll("\\s+", " ").trim();

        // Mojibake repair: byte-level tokens were written to the vocab file as UTF-8 and read
        // back as ISO-8859-1, so "I'm" arrives as "IâĢĻm". Re-decoding the bytes restores it.
        if (text.indexOf('\u00e2') >= 0 || text.indexOf('\u0120') >= 0) {
            byte[] raw = text.getBytes(StandardCharsets.ISO_8859_1);
            String repaired = new String(raw, StandardCharsets.UTF_8);
            if (repaired.indexOf('\uFFFD') < 0) {
                text = repaired;
            }
        }

        // Collapse accidental word doubling, which the model produces when its most likely
        // continuation is the word it just emitted.
        text = text.replaceAll("\\b([A-Za-z']+)(\\s+\\1\\b)+", "$1");

        // The byte-level vocabulary stores a comma where a space belonged, because the corpus used
        // "word, word" frequently and BPE merged the pair. A comma with no digit beside it, mid
        // sentence, is a space: "Good, I hope" reads as "Good. I hope".
        text = text.replaceAll("(?<![0-9]),(?![0-9])", ".");
        text = text.replaceAll("\\.\\s*\\.", ".");

        // Byte-level tokens include their own punctuation, and the model sometimes opens with a
        // bare "." or "..." because it learned that sentences end that way.
        text = text.replaceAll("^[.,;:!?\\s]+", "");
        if (text.isEmpty()) {
            return "";
        }
        text = Character.toUpperCase(text.charAt(0)) + text.substring(1);
        if (!text.matches(".*[.!?]$")) {
            text += ".";
        }
        return text;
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
