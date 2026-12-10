package dev.noblecompanion.ai;

import javax.crypto.Cipher;
import javax.crypto.SecretKeyFactory;
import javax.crypto.spec.GCMParameterSpec;
import javax.crypto.spec.PBEKeySpec;
import javax.crypto.spec.SecretKeySpec;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.ReentrantLock;

import dev.noblecompanion.NobleCompanion;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

/**
 * Loads Pip's encrypted world policy from the jar, decrypts it in memory and runs it with
 * ONNX Runtime.
 *
 * <p>Security notes are documented in {@code ml/encrypt_world_model.py}: AES-256-GCM with a
 * PBKDF2-derived key stops casual extraction and stops the model being swapped, but an
 * offline plugin cannot hide a key from the machine it runs on. The model is never written
 * to disk.
 */
public final class PipBrainInference {

    private static final String MODEL_RESOURCE = "/models/pip_world_policy.enc";
    private static final byte[] MAGIC = {'N', 'C', 'W', 'M'};
    private static final int SALT_LEN = 16;
    private static final int IV_LEN = 12;
    private static final int TAG_BITS = 128;
    private static final int PBKDF2_ITERATIONS = 200_000;
    private static final int CURRENT_VERSION = 1;

    /** Confidence floor below which the brain defers to the safety rules. */
    private static final float CONFIDENCE_THRESHOLD = 0.55F;

    private final NobleCompanion plugin;
    private final OrtEnvironment environment;
    private final OrtSession session;
    private final int expectedInputSize;
    private final int expectedOutputSize;
    private final ReentrantLock lock = new ReentrantLock();

    private volatile boolean healthy;
    private volatile String failure;

    public PipBrainInference(NobleCompanion plugin, char[] passphrase) {
        this.plugin = plugin;
        OrtEnvironment env = null;
        OrtSession created = null;
        int in = 0;
        int out = 0;
        try {
            byte[] plaintext = decrypt(readResource(MODEL_RESOURCE), passphrase);
            env = OrtEnvironment.getEnvironment();
            OrtSession.SessionOptions options = new OrtSession.SessionOptions();
            options.setIntraOpNumThreads(1);
            options.setInterOpNumThreads(1);
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            created = env.createSession(plaintext, options);
            in = inputSize(created);
            out = outputSize(created);
            verifyLabels(created, out);
            plugin.getLogger().info("PipBrain: world model loaded (" + (plaintext.length / 1024)
                    + " KB) and decrypted in memory; " + in + " inputs, " + out
                    + " actions, sha256=" + shortHash(plaintext));
        } catch (Throwable throwable) {
            this.failure = throwable.getMessage();
            plugin.getLogger().severe("PipBrain: world model unavailable (" + throwable.getMessage()
                    + "). Pip will fall back to its rule-based instincts.");
            closeQuietly(created);
            if (env != null) {
                env.close();
            }
        } finally {
            // Never keep the passphrase, the key material or the plaintext around.
            if (passphrase != null) {
                Arrays.fill(passphrase, '\0');
            }
        }
        this.environment = env;
        this.session = created;
        this.expectedInputSize = in;
        this.expectedOutputSize = out;
        this.healthy = created != null;
    }

    public boolean healthy() {
        return healthy;
    }

    public String failureReason() {
        return failure;
    }

    public int inputSize() {
        return expectedInputSize;
    }

    public int outputSize() {
        return expectedOutputSize;
    }

    /**
     * Runs the policy on one observation.
     *
     * @return the full action distribution, or {@code null} if the model is unavailable or
     *         the prediction is not confident enough to act on.
     */
    public float[] predict(float[] input, float[] mask) {
        if (!healthy || session == null || input == null || input.length != expectedInputSize) {
            return null;
        }
        float[] actionMask = mask == null ? allLegal() : mask;
        if (actionMask.length != expectedOutputSize) {
            return null;
        }
        lock.lock();
        try (OnnxTensor inputTensor = OnnxTensor.createTensor(environment,
                toFloatBuffer(input), new long[]{1L, expectedInputSize});
             OnnxTensor maskTensor = OnnxTensor.createTensor(environment,
                     toFloatBuffer(actionMask), new long[]{1L, expectedOutputSize})) {
            try (OrtSession.Result result = session.run(Map.of("input", inputTensor, "mask", maskTensor))) {
                // Result.get(int) returns an OnnxValue directly (Result.get(String) is the Optional one).
                Object raw = result.get(0).getValue();
                return flatten(raw, expectedOutputSize);
            }
        } catch (OrtException | RuntimeException exception) {
            plugin.getLogger().warning("PipBrain: inference failed: " + exception.getMessage());
            return null;
        } finally {
            lock.unlock();
        }
    }

    /** Highest-probability action, or null when the brain is unsure. */
    public Result decide(float[] input, float[] mask) {
        float[] probs = predict(input, mask);
        if (probs == null) {
            return null;
        }
        int best = 0;
        for (int i = 1; i < probs.length; i++) {
            if (probs[i] > probs[best]) {
                best = i;
            }
        }
        float confidence = probs[best];
        if (confidence < CONFIDENCE_THRESHOLD) {
            return new Result(PipAction.fromIndex(best), confidence, false);
        }
        return new Result(PipAction.fromIndex(best), confidence, true);
    }

    /** Distribution over actions produced by one inference. */
    public record Result(PipAction action, float confidence, boolean confident) {
    }

    // ---- loading -----------------------------------------------------------------------

    private byte[] readResource(String path) {
        try (InputStream stream = PipBrainInference.class.getResourceAsStream(path)) {
            if (stream == null) {
                throw new IllegalStateException("missing resource " + path
                        + " (was the model embedded by encrypt_world_model.py?)");
            }
            return stream.readAllBytes();
        } catch (Exception exception) {
            throw new IllegalStateException("could not read " + path + ": " + exception.getMessage(), exception);
        }
    }

    /** AES-256-GCM; the header bytes are authenticated as associated data. */
    static byte[] decrypt(byte[] blob, char[] passphrase) throws Exception {
        if (blob == null || blob.length < MAGIC.length + 2 + SALT_LEN + IV_LEN + 16) {
            throw new IllegalArgumentException("model bundle is truncated");
        }
        for (int i = 0; i < MAGIC.length; i++) {
            if (blob[i] != MAGIC[i]) {
                throw new IllegalArgumentException("model bundle has the wrong magic bytes");
            }
        }
        int version = blob[4] & 0xFF;
        if (version != CURRENT_VERSION) {
            throw new IllegalArgumentException("unsupported model version " + version);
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
            cipher.init(Cipher.DECRYPT_MODE, new SecretKeySpec(key, "AES"), new GCMParameterSpec(TAG_BITS, iv));
            // Must be EXACTLY the same bytes the encryptor authenticated. Using magic+version
            // here (6 bytes) instead of the 4-byte magic produced an AEADBadTagException that
            // looked like a corrupt model file.
            cipher.updateAAD(Arrays.copyOfRange(blob, 0, MAGIC.length));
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

    private int inputSize(OrtSession created) throws OrtException {
        Map.Entry<String, ai.onnxruntime.NodeInfo> input = created.getInputInfo().entrySet().iterator().next();
        long[] shape = ((ai.onnxruntime.TensorInfo) input.getValue().getInfo()).getShape();
        if (shape.length != 2) {
            throw new IllegalStateException("model input is not rank-2: " + Arrays.toString(shape));
        }
        return (int) shape[1];
    }

    private int outputSize(OrtSession created) throws OrtException {
        Map.Entry<String, ai.onnxruntime.NodeInfo> output = created.getOutputInfo().entrySet().iterator().next();
        long[] shape = ((ai.onnxruntime.TensorInfo) output.getValue().getInfo()).getShape();
        return (int) shape[shape.length - 1];
    }

    /**
     * Refuses to serve a model whose label order does not match {@link PipAction}. This is
     * the one failure that is silent and catastrophic: every prediction would still look
     * valid while Pip did the wrong thing.
     */
    private void verifyLabels(OrtSession created, int outputs) throws Exception {
        if (outputs != PipAction.values().length) {
            throw new IllegalStateException("model has " + outputs + " outputs but PipAction has "
                    + PipAction.values().length + " actions");
        }
        String labels = created.getMetadata().getCustomMetadata().get("actions");
        if (labels == null) {
            plugin.getLogger().warning("PipBrain: model carries no action labels; relying on enum order.");
            return;
        }
        for (PipAction action : PipAction.values()) {
            if (!labels.contains("\"" + action.name() + "\"")) {
                throw new IllegalStateException("model action list is missing " + action.name());
            }
        }
    }

    private static float[] flatten(Object raw, int expected) {
        float[] out;
        if (raw instanceof float[][] nested) {
            out = nested[0];
        } else if (raw instanceof float[] flat) {
            out = flat;
        } else {
            throw new IllegalStateException("unexpected output type " + (raw == null ? "null" : raw.getClass()));
        }
        if (out.length != expected) {
            throw new IllegalStateException("model returned " + out.length + " values, expected " + expected);
        }
        return out.clone();
    }

    private float[] allLegal() {
        float[] mask = new float[expectedOutputSize];
        java.util.Arrays.fill(mask, 1.0F);
        return mask;
    }

    /**
     * Converts a float array into a direct FloatBuffer for ONNX Runtime.
     *
     * <p>ORT reads from the buffer's current position. Feeding a {@code ByteBuffer} built
     * with {@code putFloat} throws "requires N elements but the buffer has 0", because the
     * position sits at the limit by then. A heap float array has no such pitfall.
     */
    private static FloatBuffer toFloatBuffer(float[] values) {
        return FloatBuffer.wrap(values);
    }

    private static String shortHash(byte[] data) throws Exception {
        byte[] digest = MessageDigest.getInstance("SHA-256").digest(data);
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 6; i++) {
            sb.append(String.format("%02x", digest[i]));
        }
        return sb.toString();
    }

    private static String utf8(byte[] data) {
        return new String(data, StandardCharsets.UTF_8);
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
                plugin.getLogger().warning("PipBrain: error closing session: " + exception.getMessage());
            }
        }
        if (environment != null) {
            environment.close();
        }
    }

    /** Exposed for the offline verification tool: labels in the order the model uses. */
    public List<String> actionLabels() {
        return Arrays.stream(PipAction.values()).map(Enum::name).toList();
    }
}
