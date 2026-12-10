package dev.noblecompanion.ai;

import java.util.Arrays;

/**
 * Builds the tensor that goes into the policy network.
 *
 * <p>Layout, matching {@code build_input()} in {@code ml/train_world_policy.py}:
 * <pre>
 *   [0 .. 29]   30 world features            (WorldSensor)
 *   [30 .. 47]  recency of each of 18 actions, 0..1  (decays; bumped to 1 when used)
 *   [48 .. 65]  seconds since each action last fired, 0..1
 * </pre>
 * The network is stateless - the memory of what Pip already did lives here, in the plugin,
 * so a restart can never desynchronise the model from a hidden recurrent state.
 */
public final class PipWorldFeatures {

    public static final int FEATURES = WorldSensor.FEATURE_COUNT;
    public static final int ACTIONS = PipAction.values().length;
    public static final int INPUT_SIZE = FEATURES + ACTIONS + ACTIONS;

    /** Roughly one brain tick; recency halves every ~4 seconds. */
    private static final double RECENCY_DECAY = 0.83D;

    private final double[] recency = new double[ACTIONS];
    private final double[] since = new double[ACTIONS];

    public PipWorldFeatures() {
        Arrays.fill(recency, 0.0D);
        Arrays.fill(since, 1.0D);
    }

    /** Builds the input vector for one decision. */
    public float[] build(WorldSensor sensor, boolean hasJob, double[] out) {
        float[] vector = out != null && out.length == INPUT_SIZE ? cast(out) : new float[INPUT_SIZE];
        double[] world = sensor.features();
        for (int i = 0; i < FEATURES; i++) {
            vector[i] = (float) world[i];
        }
        vector[FEATURES - 1] = hasJob ? 1.0F : 0.0F;
        for (int i = 0; i < ACTIONS; i++) {
            vector[FEATURES + i] = (float) recency[i];
            vector[FEATURES + ACTIONS + i] = (float) since[i];
        }
        return vector;
    }

    public float[] build(WorldSensor sensor, boolean hasJob) {
        return build(sensor, hasJob, null);
    }

    /** Records what Pip actually did, so the next decision has temporal context. */
    public void record(PipAction action) {
        if (action == null) {
            return;
        }
        int index = action.ordinal();
        recency[index] = 1.0D;
        since[index] = 0.0D;
    }

    /** Advances time. Called once per brain tick, before sampling. */
    public void tick() {
        for (int i = 0; i < ACTIONS; i++) {
            recency[i] *= RECENCY_DECAY;
            since[i] = Math.min(1.0D, since[i] + 1.0D / 60.0D);
        }
    }

    /** Shape of the action mask, used to explain decisions in debug logs. */
    public double[] recency() {
        return recency.clone();
    }

    private static float[] cast(double[] values) {
        float[] out = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            out[i] = (float) values[i];
        }
        return out;
    }
}
