package dev.noblecompanion.ai;

import java.io.InputStream;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.locks.ReentrantLock;
import java.util.logging.Logger;

import javax.crypto.Cipher;
import javax.crypto.SecretKeyFactory;
import javax.crypto.spec.GCMParameterSpec;
import javax.crypto.spec.PBEKeySpec;
import javax.crypto.spec.SecretKeySpec;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;


/**
 * Pip's voice, entirely offline.
 *
 * <p>The network does not emit characters. It is a policy: given ten drives it chooses an
 * emotional register, a grammatical frame, the words in that frame's slots, and whether to add
 * an opener or a tail. The frame schema (encrypted beside the weights) turns that choice into a
 * sentence, so the output is always well-formed even in drive states the corpus never saw.
 *
 * <p>Everything - weights and grammar - is decrypted from {@code /models/pip_speech.enc} into
 * memory. Nothing is written to disk. See {@code ml/encrypt_speech_model.py} for the security
 * boundary: AES-GCM stops extraction and swap attacks, not the operator of the host.
 */
public final class PipSpeechInference {

    private static final String MODEL_RESOURCE = "/models/pip_speech.enc";
    private static final byte[] MAGIC = {'N', 'C', 'S', 'P'};
    private static final int SALT_LEN = 16;
    private static final int IV_LEN = 12;
    private static final int TAG_BITS = 128;
    private static final int PBKDF2_ITERATIONS = 200_000;
    private static final int CURRENT_VERSION = 1;
    private static final int DRIVES = 10;

    private static final float FRAME_TEMPERATURE = 0.90F;
    private static final int FRAME_TOP_K = 48;
    private static final float OPENER_CHANCE = 0.45F;
    private static final float TAIL_CHANCE = 0.30F;

    private static final float[] NEUTRAL = {
            0.40F, 0.50F, 0.25F, 0.10F, 0.35F, 0.45F, 0.55F, 0.15F, 0.60F, 0.80F
    };

    private final Logger logger;
    private final OrtEnvironment environment;
    private final OrtSession session;
    private final ReentrantLock lock = new ReentrantLock();
    private final Random random = new Random();

    private final List<String> registers = new ArrayList<>();
    private final List<Frame> frames = new ArrayList<>();
    private final Map<String, String[]> slots = new LinkedHashMap<>();
    private final Map<String, String[]> openers = new LinkedHashMap<>();
    private final Map<String, String[]> tails = new LinkedHashMap<>();
    private final Map<String, Head> heads = new LinkedHashMap<>();
    private int totalLogits;

    private volatile boolean healthy;
    private volatile String failure;

    public PipSpeechInference(Logger logger, char[] passphrase) {
        this.logger = logger;
        OrtEnvironment env = null;
        OrtSession created = null;
        try {
            byte[] plaintext = decrypt(readResource(MODEL_RESOURCE), passphrase);
            byte[][] parts = unpack(plaintext);
            parseSchema(new String(parts[1], StandardCharsets.UTF_8));
            env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions options = new OrtSession.SessionOptions();
            options.setIntraOpNumThreads(1);
            options.setInterOpNumThreads(1);
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            created = env.createSession(parts[0], options);
            logger.info("PipVoice: speech policy loaded (" + (parts[0].length / 1024)
                    + " KB), " + frames.size() + " frames, " + slots.size() + " slot banks, "
                    + totalLogits + " logits, sha256=" + shortHash(parts[0]));
        } catch (Throwable throwable) {
            this.failure = throwable.getMessage();
            logger.severe("PipVoice: speech policy unavailable (" + throwable.getMessage()
                    + "). Pip will fall back to the dialogue file.");
            closeQuietly(created);
            if (env != null) {
                env.close();
            }
        } finally {
            if (passphrase != null) {
                Arrays.fill(passphrase, '\0');
            }
        }
        this.environment = env;
        this.session = created;
        this.healthy = created != null;
    }

    public boolean healthy() {
        return healthy;
    }

    public String failureReason() {
        return failure;
    }

    public int frameCount() {
        return frames.size();
    }

    /** Generates one line for the given drives and an optional situational context. */
    public String speak(float[] drives, String context) {
        if (!healthy || session == null) {
            return null;
        }
        float[] input = (drives == null || drives.length != DRIVES)
                ? NEUTRAL.clone() : drives.clone();
        for (int i = 0; i < input.length; i++) {
            input[i] = clamp01(input[i]);
        }
        biasForContext(input, context);

        float[] flat = run(input);
        if (flat == null) {
            return null;
        }

        int frameId = sample(slice(flat, "frame"), FRAME_TEMPERATURE, FRAME_TOP_K);
        if (frameId < 0 || frameId >= frames.size()) {
            return null;
        }
        Frame frame = frames.get(frameId);

        Map<String, String> values = new LinkedHashMap<>();
        for (String name : slotsUsed(frame.template())) {
            String[] bank = slots.get(name);
            if (bank == null || bank.length == 0) {
                continue;
            }
            int index = sample(slice(flat, "slot:" + name), 1.0F, 0);
            values.put(name, bank[Math.max(0, Math.min(index, bank.length - 1))]);
        }

        int opener = 0;
        if (random.nextFloat() < OPENER_CHANCE) {
            String[] bank = openers.get(frame.register());
            if (bank != null && bank.length > 0) {
                int index = sample(slice(flat, "opener:" + frame.register()), 1.0F, 0);
                if (index > 0 && index <= bank.length) {
                    opener = index;
                }
            }
        }
        int tail = 0;
        if (random.nextFloat() < TAIL_CHANCE) {
            String[] bank = tails.get(frame.register());
            if (bank != null && bank.length > 0) {
                int index = sample(slice(flat, "tail:" + frame.register()), 1.0F, 0);
                if (index > 0 && index <= bank.length) {
                    tail = index;
                }
            }
        }
        return realize(frame, values, opener, tail);
    }

    public String speak(float[] drives) {
        return speak(drives, null);
    }

    /**
     * Generates a line together with the model's own confidence in the chosen frame.
     *
     * <p>The confidence is the softmax probability of the frame that was picked: how strongly the
     * model preferred this template over every other. A low value means the pick was close to
     * arbitrary, which is precisely when {@link PipConstrainedDecoder} should fall back to a
     * curated line instead of showing something the model barely chose.
     */
    public Result speakWithConfidence(float[] drives, String context) {
        if (!healthy || session == null) {
            return null;
        }
        float[] input = (drives == null || drives.length != DRIVES)
                ? NEUTRAL.clone() : drives.clone();
        for (int i = 0; i < input.length; i++) {
            input[i] = clamp01(input[i]);
        }
        biasForContext(input, context);

        float[] flat = run(input);
        if (flat == null) {
            return null;
        }

        float[] frameLogits = slice(flat, "frame");
        int frameId = sample(frameLogits, FRAME_TEMPERATURE, FRAME_TOP_K);
        if (frameId < 0 || frameId >= frames.size()) {
            return null;
        }
        double confidence = softmaxProbability(frameLogits, frameId, FRAME_TEMPERATURE);

        Frame frame = frames.get(frameId);
        Map<String, String> values = new LinkedHashMap<>();
        for (String name : slotsUsed(frame.template())) {
            String[] bank = slots.get(name);
            if (bank == null || bank.length == 0) {
                continue;
            }
            int index = sample(slice(flat, "slot:" + name), 1.0F, 0);
            values.put(name, bank[Math.max(0, Math.min(index, bank.length - 1))]);
        }
        return new Result(realize(frame, values, 0, 0), confidence);
    }

    /** A generated line and how sure the model was about it. */
    public record Result(String text, double confidence) {
    }

    /** Softmax probability of one index within a logit vector. */
    private static double softmaxProbability(float[] logits, int index, float temperature) {
        if (logits == null || logits.length == 0 || index < 0 || index >= logits.length) {
            return 0.0D;
        }
        double max = Double.NEGATIVE_INFINITY;
        for (float value : logits) {
            max = Math.max(max, value / temperature);
        }
        double total = 0.0D;
        double chosen = 0.0D;
        for (int i = 0; i < logits.length; i++) {
            double exp = Math.exp(logits[i] / temperature - max);
            total += exp;
            if (i == index) {
                chosen = exp;
            }
        }
        return total <= 0 ? 0.0D : chosen / total;
    }

    // ---- inference ---------------------------------------------------------------------

    private float[] run(float[] input) {
        lock.lock();
        try (OnnxTensor tensor = OnnxTensor.createTensor(environment,
                FloatBuffer.wrap(input), new long[]{1L, DRIVES});
             OrtSession.Result result = session.run(Map.of("drives", tensor))) {
            Object raw = result.get(0).getValue();
            float[] flat;
            if (raw instanceof float[][] nested) {
                flat = nested[0];
            } else if (raw instanceof float[] direct) {
                flat = direct;
            } else {
                throw new IllegalStateException("unexpected output "
                        + (raw == null ? "null" : raw.getClass()));
            }
            return flat.clone();
        } catch (OrtException | RuntimeException exception) {
            logger.warning("PipVoice: inference failed: " + exception.getMessage());
            return null;
        } finally {
            lock.unlock();
        }
    }

    private float[] slice(float[] flat, String headName) {
        Head head = heads.get(headName);
        if (head == null) {
            return new float[0];
        }
        int from = Math.min(head.offset(), flat.length);
        int to = Math.min(head.offset() + head.size(), flat.length);
        return Arrays.copyOfRange(flat, from, to);
    }

    private int sample(float[] logits, float temperature, int topK) {
        if (logits.length == 0) {
            return -1;
        }
        float[] z = new float[logits.length];
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < logits.length; i++) {
            z[i] = logits[i] / Math.max(0.01F, temperature);
            max = Math.max(max, z[i]);
        }
        if (topK > 0 && topK < z.length) {
            float[] sorted = z.clone();
            Arrays.sort(sorted);
            float cut = sorted[sorted.length - topK];
            for (int i = 0; i < z.length; i++) {
                if (z[i] < cut) {
                    z[i] = Float.NEGATIVE_INFINITY;
                }
            }
        }
        double sum = 0.0D;
        for (int i = 0; i < z.length; i++) {
            z[i] = (float) Math.exp(z[i] - max);
            sum += z[i];
        }
        double target = random.nextDouble() * sum;
        double running = 0.0D;
        for (int i = 0; i < z.length; i++) {
            running += z[i];
            if (running >= target) {
                return i;
            }
        }
        return z.length - 1;
    }

    // ---- realisation -------------------------------------------------------------------

    private String realize(Frame frame, Map<String, String> values, int opener, int tail) {
        List<String> parts = new ArrayList<>(3);
        if (opener > 0) {
            String[] bank = openers.get(frame.register());
            if (bank != null && opener <= bank.length) {
                parts.add(sentence(bank[opener - 1]));
            }
        }
        String text = frame.template();
        for (Map.Entry<String, String> entry : values.entrySet()) {
            text = text.replace("{" + entry.getKey() + "}", entry.getValue());
        }
        parts.add(sentence(text));
        if (tail > 0) {
            String[] bank = tails.get(frame.register());
            if (bank != null && tail <= bank.length) {
                parts.add(sentence(bank[tail - 1]));
            }
        }
        return String.join(" ", parts);
    }

    private static List<String> slotsUsed(String template) {
        List<String> used = new ArrayList<>();
        int index = 0;
        while ((index = template.indexOf('{', index)) >= 0) {
            int end = template.indexOf('}', index + 1);
            if (end < 0) {
                break;
            }
            used.add(template.substring(index + 1, end));
            index = end + 1;
        }
        return used;
    }

    /** Mirrors {@code pip_corpus._sentence}: capitalise sentences, guarantee punctuation. */
    static String sentence(String raw) {
        String text = raw == null ? "" : raw.trim().replaceAll("\\s+", " ");
        text = text.replaceAll("[-\\u2013\\u2014\\s]+$", "");
        if (text.isEmpty()) {
            return text;
        }
        if (!(text.endsWith(".") || text.endsWith("!") || text.endsWith("?")
                || text.endsWith("\u2026"))) {
            text += ".";
        }
        StringBuilder out = new StringBuilder(text.length());
        boolean capital = true;
        for (int i = 0; i < text.length(); i++) {
            char ch = text.charAt(i);
            if (capital && Character.isLetter(ch)) {
                out.append(Character.toUpperCase(ch));
                capital = false;
                continue;
            }
            out.append(ch);
            if (ch == '.' || ch == '!' || ch == '?' || ch == '\u2026') {
                capital = true;
            }
        }
        return out.toString();
    }

    /**
     * Nudges the drives with the situation. The model was trained on drives alone; this keeps
     * an urgent action from being voiced in an idle register when the scheduler has not had
     * time to move the drives yet. It never overrides the drives, only leans on them.
     */
    private static void biasForContext(float[] drives, String context) {
        if (context == null) {
            return;
        }
        switch (context.toLowerCase(Locale.ROOT)) {
            case "critical_mobs", "critical_players", "mob_swarm", "plague", "critical_alone" -> {
                drives[2] = clamp01(drives[2] + 0.30F);
                drives[1] = clamp01(drives[1] + 0.30F);
                drives[7] = clamp01(drives[7] + 0.10F);
            }
            case "inventory_full", "no_job" -> drives[3] = clamp01(drives[3] + 0.22F);
            case "first_join_1", "first_join_2", "first_join_3", "first_join_4" -> {
                drives[0] = clamp01(drives[0] + 0.20F);
                drives[5] = clamp01(drives[5] + 0.10F);
            }
            case "idle" -> drives[6] = clamp01(drives[6] + 0.22F);
            case "right_click" -> drives[0] = clamp01(drives[0] + 0.25F);
            case "job_level_up", "milestone" -> drives[5] = clamp01(drives[5] + 0.25F);
            default -> {
            }
        }
    }

    private static float clamp01(float value) {
        return Math.max(0.0F, Math.min(1.0F, value));
    }

    // ---- loading -----------------------------------------------------------------------

    private void parseSchema(String text) {
        for (String line : text.split("\n")) {
            if (line.isEmpty()) {
                continue;
            }
            String[] parts = line.split("\\|", 4);
            switch (parts[0]) {
                case "REG" -> registers.add(parts[1]);
                case "FRAME" -> frames.add(new Frame(parts[1], parts.length > 2 ? parts[2] : ""));
                case "SLOT" -> slots.put(parts[1], splitTab(parts.length > 2 ? parts[2] : ""));
                case "OPEN" -> openers.put(parts[1], splitTab(parts.length > 2 ? parts[2] : ""));
                case "TAIL" -> tails.put(parts[1], splitTab(parts.length > 2 ? parts[2] : ""));
                case "HEAD" -> {
                    Head head = new Head(Integer.parseInt(parts[2]), Integer.parseInt(parts[3]));
                    heads.put(parts[1], head);
                    totalLogits = Math.max(totalLogits, head.offset() + head.size());
                }
                default -> {
                }
            }
        }
        if (!heads.containsKey("frame")) {
            throw new IllegalStateException("speech schema has no frame head");
        }
        if (heads.get("frame").size() != frames.size()) {
            throw new IllegalStateException("frame head has " + heads.get("frame").size()
                    + " logits but schema has " + frames.size() + " frames");
        }
    }

    private static String[] splitTab(String value) {
        return value.isEmpty() ? new String[0] : value.split("\t", -1);
    }

    private byte[] readResource(String path) {
        try (InputStream stream = PipSpeechInference.class.getResourceAsStream(path)) {
            if (stream == null) {
                throw new IllegalStateException("missing resource " + path
                        + " (run ml/encrypt_speech_model.py)");
            }
            return stream.readAllBytes();
        } catch (Exception exception) {
            throw new IllegalStateException("could not read " + path + ": " + exception.getMessage(),
                    exception);
        }
    }

    /** Same envelope as the world model, with a speech-specific magic. */
    static byte[] decrypt(byte[] blob, char[] passphrase) throws Exception {
        if (blob == null || blob.length < MAGIC.length + 2 + SALT_LEN + IV_LEN + 16) {
            throw new IllegalArgumentException("speech bundle is truncated");
        }
        for (int i = 0; i < MAGIC.length; i++) {
            if (blob[i] != MAGIC[i]) {
                throw new IllegalArgumentException("speech bundle has the wrong magic bytes");
            }
        }
        int version = blob[4] & 0xFF;
        if (version != CURRENT_VERSION) {
            throw new IllegalArgumentException("unsupported speech model version " + version);
        }
        int offset = MAGIC.length + 2;
        byte[] salt = Arrays.copyOfRange(blob, offset, offset + SALT_LEN);
        offset += SALT_LEN;
        byte[] iv = Arrays.copyOfRange(blob, offset, offset + IV_LEN);
        offset += IV_LEN;
        byte[] body = Arrays.copyOfRange(blob, offset, blob.length);

        byte[] key = deriveKey(passphrase, salt);
        try {
            Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(Cipher.DECRYPT_MODE, new SecretKeySpec(key, "AES"),
                    new GCMParameterSpec(TAG_BITS, iv));
            cipher.updateAAD(MAGIC);
            return cipher.doFinal(body);
        } finally {
            Arrays.fill(key, (byte) 0);
        }
    }

    private static byte[] deriveKey(char[] passphrase, byte[] salt) throws Exception {
        SecretKeyFactory factory = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256");
        PBEKeySpec spec = new PBEKeySpec(passphrase, salt, PBKDF2_ITERATIONS, 256);
        try {
            return factory.generateSecret(spec).getEncoded();
        } finally {
            spec.clearPassword();
        }
    }

    static byte[][] unpack(byte[] plaintext) {
        int onnxLength = readInt(plaintext, 0);
        int schemaAt = 4 + onnxLength;
        int schemaLength = readInt(plaintext, schemaAt);
        byte[] onnx = Arrays.copyOfRange(plaintext, 4, 4 + onnxLength);
        byte[] schema = Arrays.copyOfRange(plaintext, schemaAt + 4, schemaAt + 4 + schemaLength);
        if (onnx.length != onnxLength || schema.length != schemaLength) {
            throw new IllegalArgumentException("speech bundle is truncated");
        }
        return new byte[][]{onnx, schema};
    }

    private static int readInt(byte[] data, int offset) {
        return ((data[offset] & 0xFF) << 24)
                | ((data[offset + 1] & 0xFF) << 16)
                | ((data[offset + 2] & 0xFF) << 8)
                | (data[offset + 3] & 0xFF);
    }

    private static String shortHash(byte[] data) throws Exception {
        byte[] digest = MessageDigest.getInstance("SHA-256").digest(data);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 6; i++) {
            sb.append(String.format("%02x", digest[i]));
        }
        return sb.toString();
    }

    private void closeQuietly(OrtSession created) {
        if (created != null) {
            try {
                created.close();
            } catch (OrtException ignored) {
                // shutdown path
            }
        }
    }

    public void close() {
        if (session != null) {
            try {
                session.close();
            } catch (OrtException exception) {
                logger.warning("PipVoice: error closing session: "
                        + exception.getMessage());
            }
        }
        if (environment != null) {
            environment.close();
        }
    }

    private record Frame(String register, String template) {
    }

    private record Head(int offset, int size) {
    }
}
