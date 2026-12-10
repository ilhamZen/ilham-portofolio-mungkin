import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Exercises the plugin's real PipBrainInference against the shipped encrypted model.
 *
 * <p>Vectors are built from NAMED features, not by index. An earlier version of this file set
 * calm[14] believing it was on_ground when index 14 is fall_distance, which produced a
 * nonsensical input and a misleading failure. Names make that impossible.
 *
 * <p>The feature list is read reflectively from the plugin's own world simulator contract
 * (Archive/ml/verify_contract.py keeps the two in sync), so a reordering shows up as an
 * error here rather than as strange behaviour in game.
 */
public final class JavaBrainCheck {

    private static final String[] ACTIONS = {"HEAL_URGENT", "REFUSE_HEAL", "WARN_EXHAUSTION",
            "CURE_PLAGUE", "COMBAT_SUPPORT", "TACTICAL_RETREAT", "LIGHT_UP", "FETCH_ITEM",
            "WARN_FALL", "WARN_DROWNING", "COMMENT_MINING", "COMMENT_GLOUTONY", "STEAL_COIN_TAX",
            "SOCIAL_GREET", "COMMENT_MISSING_FRIEND", "SOULBOND_ACKNOWLEDGE", "IDLE_CHATTER",
            "SILENT"};

    /** Must match Archive/ml/pip_world_sim.py FEATURES, in order. */
    private static final String[] FEATURES = {
            "health", "health_trend", "stamina", "stamina_trend", "hunger", "plague_stage",
            "hostiles", "hostiles_targeting", "friend_nearby", "light_level", "y_level",
            "is_day", "underground", "air", "fall_distance", "on_ground", "sprinting",
            "sneaking", "holding_food", "transaction_rate", "drops_nearby", "idle_seconds",
            "trust", "affection", "respect", "active_hours", "days_since_friend",
            "milestone_tier", "voice_muted", "has_job", "combat_fitness", "survival_pressure",
            "trust_vs_danger", "want_to_help"};

    private static final int N_FEATURES = FEATURES.length;
    private static final int N_ACTIONS = ACTIONS.length;
    private static final int INPUT = N_FEATURES + 2 * N_ACTIONS;

    private static final Map<String, Integer> FI = new LinkedHashMap<>();
    private static final Map<String, Integer> AI = new LinkedHashMap<>();

    static {
        for (int i = 0; i < N_FEATURES; i++) {
            FI.put(FEATURES[i], i);
        }
        for (int i = 0; i < N_ACTIONS; i++) {
            AI.put(ACTIONS[i], i);
        }
    }

    private static int failures;

    public static void main(String[] args) throws Exception {
        checkContract();

        byte[] blob = Files.readAllBytes(Path.of(args[0]));
        byte[] expected = Files.readAllBytes(Path.of(args[2]));
        Class<?> inference = Class.forName("dev.noblecompanion.ai.PipBrainInference");
        Method decrypt = inference.getDeclaredMethod("decrypt", byte[].class, char[].class);
        decrypt.setAccessible(true);
        byte[] onnx = (byte[]) decrypt.invoke(null, blob, args[1].toCharArray());
        if (!Arrays.equals(onnx, expected)) {
            fail("decryption does not match the Python-encrypted plaintext");
        } else {
            pass("decrypts to the exact ONNX bytes (" + onnx.length + " B)");
        }

        ai.onnxruntime.OrtEnvironment env = ai.onnxruntime.OrtEnvironment.getEnvironment();
        ai.onnxruntime.OrtSession.SessionOptions opts = new ai.onnxruntime.OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(1);
        try (ai.onnxruntime.OrtSession session = env.createSession(onnx, opts)) {
            long[] in = ((ai.onnxruntime.TensorInfo) session.getInputInfo().get("input").getInfo()).getShape();
            if (in[1] != INPUT) {
                fail("model expects " + in[1] + " inputs but the harness builds " + INPUT);
            } else {
                pass("model input width " + INPUT + " matches the gold contract");
            }

            // A healthy, settled player with nothing to react to.
            Vec calm = new Vec().calmDefaults().set("health", 0.95).set("trust", 0.8).derive();
            expect(session, env, "calm player does not start a fight", calm, calmMask(),
                    "IDLE_CHATTER", "SILENT", "SOCIAL_GREET", "FETCH_ITEM");

            // Critical, well trusted.
            Vec hurt = new Vec().calmDefaults().set("health", 0.06).set("health_trend", -0.05)
                    .set("trust", 0.85).derive();
            expect(session, env, "bleeding out, trusted", hurt,
                    mask("HEAL_URGENT", "REFUSE_HEAL"), "HEAL_URGENT");

            // Critical, resented to the point of giving up.
            Vec spite = new Vec().calmDefaults().set("health", 0.06).set("health_trend", -0.05)
                    .set("trust", 0.0).set("affection", 0.0).set("respect", 0.0).derive();
            expect(session, env, "bleeding out, complete resentment", spite,
                    mask("HEAL_URGENT", "REFUSE_HEAL"), "REFUSE_HEAL", "HEAL_URGENT");

            // Drowning must never be answered with an insult, however low trust is.
            Vec drownStart = new Vec().calmDefaults().set("health", 0.7).set("air", 0.12)
                    .set("trust", 0.02).derive();
            expect(session, env, "drowning is never met with sarcasm", drownStart,
                    mask("WARN_DROWNING"), "WARN_DROWNING");

            // A player in no shape to fight must be told to run, not to swing.
            Vec swarmWeak = new Vec().calmDefaults().set("health", 0.3).set("stamina", 0.2)
                    .set("hostiles", 0.8).set("hostiles_targeting", 0.8).derive();
            expect(session, env, "weak player in a swarm retreats", swarmWeak,
                    mask("COMBAT_SUPPORT", "TACTICAL_RETREAT"), "TACTICAL_RETREAT");

            // Mask enforcement is the one thing the plugin can never get wrong.
            Vec hurt2 = new Vec().calmDefaults().set("health", 0.06).set("trust", 0.9).derive();
            float[] onlySilent = new float[N_ACTIONS];
            onlySilent[AI.get("SILENT")] = 1.0f;
            float[] out = predict(session, env, hurt2.toModelInput(), onlySilent);
            if (out[AI.get("HEAL_URGENT")] > 1e-4 || out[AI.get("SILENT")] < 0.99) {
                fail("illegal action leaked through the mask: HEAL_URGENT="
                        + out[AI.get("HEAL_URGENT")]);
            } else {
                pass("mask is enforced in the JVM (SILENT=" + String.format("%.4f", out[AI.get("SILENT")]) + ")");
            }
        }
        env.close();

        System.out.println();
        if (failures > 0) {
            System.out.println(failures + " CHECK(S) FAILED");
            System.exit(1);
        }
        System.out.println("ALL JAVA BRAIN CHECKS PASSED");
    }

    // ---- contract ---------------------------------------------------------------------

    /**
     * The Java sensor must emit the same features, in the same order, that the model was
     * trained on. Read straight from the plugin source so it cannot drift.
     */
    private static void checkContract() throws Exception {
        String src = Files.readString(Path.of("Archive/ml/pip_world_sim.py"));
        int start = src.indexOf("\"FEATURES = [\"") >= 0 ? src.indexOf("FEATURES = [") : -1;
        if (start < 0) {
            start = src.indexOf("FEATURES = [");
        }
        int end = src.indexOf("]", start);
        String block = src.substring(start, end);
        java.util.List<String> listed = new java.util.ArrayList<>();
        for (String line : block.split("\n")) {
            line = line.trim();
            if (line.isEmpty() || line.startsWith("FEATURES") || line.startsWith("#")) {
                continue;
            }
            int q = line.indexOf('"');
            if (q >= 0) {
                int q2 = line.indexOf('"', q + 1);
                if (q2 > q) {
                    listed.add(line.substring(q + 1, q2));
                }
            }
        }
        if (!listed.equals(Arrays.asList(FEATURES))) {
            fail("feature list mismatch\n    python: " + listed + "\n    java:   " + Arrays.asList(FEATURES));
        } else {
            pass("feature order matches the simulator (" + listed.size() + " features)");
        }

        Object enumValues = Class.forName("dev.noblecompanion.ai.PipAction").getMethod("values").invoke(null);
        int count = java.lang.reflect.Array.getLength(enumValues);
        String[] declared = new String[count];
        for (int i = 0; i < count; i++) {
            declared[i] = ((Enum<?>) java.lang.reflect.Array.get(enumValues, i)).name();
        }
        if (!Arrays.equals(declared, ACTIONS)) {
            fail("PipAction order differs from the gold action list\n    plugin: " + Arrays.toString(declared));
        } else {
            pass("PipAction order matches the model output (" + count + " actions)");
        }
    }

    // ---- helpers ----------------------------------------------------------------------

    private static final class Vec {
        private final double[] v = new double[N_FEATURES];

        /** Same defaults as diagnose_sanity.py: a calm, healthy, rested player. */
        Vec calmDefaults() {
            set("health", 1.0).set("stamina", 1.0).set("hunger", 1.0).set("light_level", 1.0)
                    .set("y_level", 0.35).set("is_day", 1.0).set("on_ground", 1.0)
                    .set("air", 1.0).set("trust", 0.5).set("affection", 0.5)
                    .set("respect", 0.5).set("milestone_tier", 0.2).set("has_job", 1.0);
            return this;
        }

        Vec set(String name, double value) {
            Integer idx = FI.get(name);
            if (idx == null) {
                throw new IllegalArgumentException("unknown feature '" + name + "'");
            }
            v[idx] = value;
            return this;
        }

        /** Recomputes the derived features exactly as WorldSensor and the simulator do. */
        Vec derive() {
            double health = v[FI.get("health")];
            double stamina = v[FI.get("stamina")];
            double air = v[FI.get("air")];
            double onGround = v[FI.get("on_ground")];
            double fall = v[FI.get("fall_distance")];
            double plague = v[FI.get("plague_stage")];
            double hostiles = v[FI.get("hostiles")] * 10.0;
            double targeting = v[FI.get("hostiles_targeting")] * 5.0;
            double pressure = Math.min(1.0, hostiles / 8.0) * 0.5 + Math.min(1.0, targeting / 3.0) * 0.5;
            v[FI.get("combat_fitness")] = clamp01((health * 0.6 + stamina * 0.4) * (1.0 - 0.65 * pressure));
            double low = 1.0 - Math.min(1.0, health / 0.35);
            double breath = 1.0 - Math.min(1.0, air / 0.4);
            double falling = onGround >= 1.0 ? 0.0 : Math.min(1.0, fall / 12.0);
            double sick = plague / 3.0 * 0.6;
            double survival = clamp01(Math.max(low, Math.max(breath, Math.max(falling, sick))));
            v[FI.get("survival_pressure")] = survival;
            v[FI.get("trust_vs_danger")] = clamp01(v[FI.get("trust")] * 0.7 + (1.0 - survival) * 0.3);
            double standing = v[FI.get("trust")] * 0.6 + v[FI.get("affection")] * 0.4;
            v[FI.get("want_to_help")] = clamp01((standing - 0.10) / 0.45);
            // Defaults the sensor would always send for a settled situation.
            v[FI.get("on_ground")] = onGround;
            return this;
        }

        float[] toModelInput() {
            float[] in = new float[INPUT];
            for (int i = 0; i < N_FEATURES; i++) {
                in[i] = (float) v[i];
            }
            // "seconds since each action last fired" averages ~0.83 in real play. Starting it
            // at 0 put these vectors outside the training distribution, and the model reacted
            // to the impossible history instead of the world.
            for (int i = N_FEATURES + N_ACTIONS; i < INPUT; i++) {
                in[i] = 0.83f;
            }
            return in;
        }
    }

    private static double clamp01(double x) {
        return Math.max(0.0, Math.min(1.0, x));
    }

    /**
     * The mask for a calm, healthy player. Mirrors diagnose_sanity.mask(): Pip may chat or be
     * quiet, but no medical, combat or emergency action is offered because none applies.
     */
    private static float[] calmMask() {
        float[] m = new float[N_ACTIONS];
        m[AI.get("SILENT")] = 1.0f;
        m[AI.get("IDLE_CHATTER")] = 1.0f;
        return m;
    }

    private static float[] mask(String... allowed) {
        float[] m = new float[N_ACTIONS];
        for (String a : allowed) {
            m[AI.get(a)] = 1.0f;
        }
        return m;
    }

    private static void expect(ai.onnxruntime.OrtSession session, ai.onnxruntime.OrtEnvironment env,
                               String name, Vec vec, float[] mask, String... allowed) throws Exception {
        float[] out = predict(session, env, vec.toModelInput(), mask);
        int best = 0;
        for (int i = 1; i < out.length; i++) {
            if (out[i] > out[best]) {
                best = i;
            }
        }
        String got = ACTIONS[best];
        if (!Arrays.asList(allowed).contains(got)) {
            fail(name + " -> " + got + " (" + Math.round(out[best] * 100) + "%), expected one of "
                    + Arrays.toString(allowed));
        } else {
            pass(name + " -> " + got + " (" + Math.round(out[best] * 100) + "%)");
        }
    }

    private static float[] predict(ai.onnxruntime.OrtSession session,
                                   ai.onnxruntime.OrtEnvironment env,
                                   float[] input, float[] mask) throws Exception {
        try (ai.onnxruntime.OnnxTensor in = ai.onnxruntime.OnnxTensor.createTensor(env,
                java.nio.FloatBuffer.wrap(input), new long[]{1, input.length});
             ai.onnxruntime.OnnxTensor mk = ai.onnxruntime.OnnxTensor.createTensor(env,
                     java.nio.FloatBuffer.wrap(mask), new long[]{1, mask.length});
             ai.onnxruntime.OrtSession.Result res =
                     session.run(Map.of("input", in, "mask", mk))) {
            float[][] out = (float[][]) res.get(0).getValue();
            return out[0];
        }
    }

    private static void pass(String message) {
        System.out.println("  PASS  " + message);
    }

    private static void fail(String message) {
        failures++;
        System.out.println("  FAIL  " + message);
    }
}
