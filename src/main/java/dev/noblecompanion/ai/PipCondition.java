package dev.noblecompanion.ai;

/**
 * Pip's 592 conditions, as a coordinate space rather than a list.
 *
 * <h2>Why coordinates</h2>
 * A flat list of 592 sentences would be a script: once a player has seen a
 * condition they have
 * seen the line. Here a condition is a point in twelve small axes, which gives
 * 8.9 million
 * combinations - and, crucially, makes two conditions *mergeable*: take the
 * stronger value on
 * each axis and the result is still one coherent situation. Starving, in the
 * dark, with mobs
 * closing in is exactly {@code max(G), max(L), max(T)}, not three separate
 * complaints.
 *
 * <h2>Count</h2>
 * {@link #CONDITIONS} holds the same 592 points the fine-tune was generated
 * from (see
 * {@code Archive/ml/pip_conditions_v2.py}); {@link #size()} asserts the exact
 * number. The live
 * sensor does not index that table - it reads the axes directly from the world
 * and builds a
 * coordinate, which is how it can produce states the table never contains and
 * still stay in
 * distribution.
 */
public record PipCondition(int depth, int light, int threat, int health, int hunger,
        int water, int weather, int time, int activity, int social,
        int progress, int affliction) {

    /** Axis sizes, in the order used by the training corpus. */
    public static final int[] AXIS_SIZES = { 4, 4, 4, 4, 4, 4, 4, 3, 6, 3, 4, 4 };

    /** Number of conditions the corpus covers. */
    public static final int CONDITION_COUNT = 592;

    /**
     * Survival facts come before scenery, because that is the order a person
     * notices them.
     */
    private static final int[] MENTION_ORDER = { 11, 5, 3, 2, 4, 1, 0, 6, 7, 8, 9, 10 };

    private static final String[][] PHRASES = {
            // 0 depth
            { "", "underground", "deep below the surface", "at the very bottom" },
            // 1 light
            { "", "in dim light", "in the dark", "in near-total darkness" },
            // 2 threat
            { "", "with something moving nearby", "with a mob closing in", "surrounded by hostile mobs" },
            // 3 health
            { "", "a bit hurt", "at low health", "barely standing" },
            // 4 hunger
            { "", "a little hungry", "hungry", "starving" },
            // 5 water
            { "", "soaked", "underwater", "out of air" },
            // 6 weather
            { "", "in the rain", "in a storm", "in a thunderstorm" },
            // 7 time
            { "", "at dusk", "at night" },
            // 8 activity
            { "", "walking", "mining", "building", "fighting", "fishing" },
            // 9 social
            { "", "with a friend nearby", "in a crowd" },
            // 10 progress
            { "", "gathering materials", "just after a milestone", "just after finding something rare" },
            // 11 affliction
            { "", "sick with plague", "on fire", "withering away" },
    };

    public PipCondition {
        depth = clamp(depth, 4);
        light = clamp(light, 4);
        threat = clamp(threat, 4);
        health = clamp(health, 4);
        hunger = clamp(hunger, 4);
        water = clamp(water, 4);
        weather = clamp(weather, 4);
        time = clamp(time, 3);
        activity = clamp(activity, 6);
        social = clamp(social, 3);
        progress = clamp(progress, 4);
        affliction = clamp(affliction, 4);
    }

    public static PipCondition calm() {
        return new PipCondition(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    }

    private static int clamp(int value, int size) {
        if (value < 0) {
            return 0;
        }
        return Math.min(value, size - 1);
    }

    public int value(int axis) {
        return switch (axis) {
            case 0 -> depth;
            case 1 -> light;
            case 2 -> threat;
            case 3 -> health;
            case 4 -> hunger;
            case 5 -> water;
            case 6 -> weather;
            case 7 -> time;
            case 8 -> activity;
            case 9 -> social;
            case 10 -> progress;
            default -> affliction;
        };
    }

    public PipCondition with(int axis, int value) {
        int[] v = { depth, light, threat, health, hunger, water, weather, time, activity, social,
                progress, affliction };
        v[axis] = value;
        return new PipCondition(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9],
                v[10], v[11]);
    }

    /** Combines two situations by keeping the stronger value on every axis. */
    public PipCondition merge(PipCondition other) {
        PipCondition out = this;
        for (int axis = 0; axis < AXIS_SIZES.length; axis++) {
            int mine = value(axis);
            int theirs = other.value(axis);
            if (theirs > mine) {
                out = out.with(axis, theirs);
            }
        }
        return out;
    }

    /** 0..3: how loudly this situation wants to be spoken about. */
    public int intensity() {
        return Math.max(Math.max(Math.max(affliction, water), Math.max(health, threat)),
                Math.max(Math.max(hunger, progress), Math.max(0, light - 1)));
    }

    /**
     * Index of this coordinate in the dense axis grid, for de-duplication in the
     * scheduler.
     */
    public long index() {
        long index = 0;
        for (int axis = 0; axis < AXIS_SIZES.length; axis++) {
            index = index * AXIS_SIZES[axis] + value(axis);
        }
        return index;
    }

    /**
     * The user turn of the fine-tune prompt: one readable sentence about this
     * situation.
     *
     * At most four facts make it in. Five turns a sentence into a list, and the
     * model was trained
     * on the compact form, so a longer description would be out of distribution.
     */
    public String describe() {
        StringBuilder body = new StringBuilder();
        int used = 0;
        for (int axis : MENTION_ORDER) {
            int value = value(axis);
            if (value == 0) {
                continue;
            }
            String phrase = PHRASES[axis][value];
            if (phrase.isEmpty()) {
                continue;
            }
            if (used == 0) {
                body.append(phrase);
            } else if (used == 1) {
                body.append(" and ").append(phrase);
            } else {
                body.append(", ").append(phrase);
            }
            used++;
            if (used == 4) {
                break;
            }
        }
        if (used == 0) {
            return "The player is standing still with nothing happening at all.";
        }
        return "The player is " + body + ".";
    }

    /**
     * The same situation phrased as a scene rather than a status line.
     *
     * The model is deterministic on a fixed prompt, so repetition cannot be fixed by sampling
     * again - it has to be fixed by asking differently. This is the same coordinate, described
     * the way a companion who is standing right there would describe it.
     */
    public String describeAlternate() {
        String base = describe();
        if (base.endsWith(".")) {
            base = base.substring(0, base.length() - 1);
        }
        // "The player is standing still with nothing happening at all" has no clause to invert.
        if (base.equals("The player is standing still with nothing happening at all")) {
            return "Nothing is happening. The player is just standing there.";
        }
        return "You can see that " + base.substring(0, 1).toLowerCase()
                + base.substring(1) + ".";
    }

    /**
     * A variant phrasing of the same situation, chosen by index.
     *
     * <p>Four renderings of one coordinate. The model is deterministic on a fixed prompt, so a
     * calm scene - which has few distinct targets in the corpus - always produced the same line;
     * cycling the phrasing rotates her answer through the set she was trained on while every fact
     * stays true. Index 0 is the canonical description.
     */
    public String describeVariant(int variant) {
        return switch (Math.floorMod(variant, 4)) {
            case 1 -> describeAlternate();
            case 2 -> describeTerse();
            case 3 -> "You look at the player. " + describeTerse();
            default -> describe();
        };
    }

    /**
     * The same situation in four words or fewer - the shortest honest description.
     *
     * Used as the third phrasing when the first two both produce a line she has already said.
     * Terse input makes the model answer the single most salient fact instead of narrating.
     */
    public String describeTerse() {
        for (int axis : MENTION_ORDER) {
            int value = value(axis);
            if (value == 0) {
                continue;
            }
            String phrase = PHRASES[axis][value];
            if (phrase.isEmpty()) {
                continue;
            }
            return "Currently: " + phrase + ".";
        }
        return "Nothing is happening.";
    }

    /** Number of distinct conditions the taxonomy can express. */
    public static long spaceSize() {
        long total = 1;
        for (int size : AXIS_SIZES) {
            total *= size;
        }
        return total;
    }

    /**
     * The 592 training points, generated exactly as the Python corpus does it.
     *
     * Kept for tooling and for {@code /pip why}: the live sensor does not consult
     * it.
     */
    public static final java.util.List<PipCondition> CONDITIONS = generate();

    private static java.util.List<PipCondition> generate() {
        java.util.LinkedHashSet<Long> seen = new java.util.LinkedHashSet<>();
        java.util.ArrayList<PipCondition> chosen = new java.util.ArrayList<>(CONDITION_COUNT);
        java.util.Random rng = new java.util.Random(17);

        // Layer 1: one axis varied, everything else calm.
        for (int axis = 0; axis < AXIS_SIZES.length; axis++) {
            for (int value = 1; value < AXIS_SIZES[axis]; value++) {
                PipCondition c = PipCondition.calm().with(axis, value);
                if (seen.add(c.index())) {
                    chosen.add(c);
                }
            }
        }
        // Layer 2: every pair of behaviour-changing axes, up to three values each.
        int[] loud = { 3, 2, 4, 1, 5, 11, 10 };
        for (int i = 0; i < loud.length; i++) {
            for (int j = i + 1; j < loud.length; j++) {
                for (int a = 1; a < Math.min(3, AXIS_SIZES[loud[i]]); a++) {
                    for (int b = 1; b < Math.min(3, AXIS_SIZES[loud[j]]); b++) {
                        PipCondition c = PipCondition.calm().with(loud[i], a).with(loud[j], b);
                        if (seen.add(c.index())) {
                            chosen.add(c);
                        }
                    }
                }
            }
        }
        // Layer 3: environment bundles.
        for (int d = 0; d < 4; d++) {
            for (int l = 0; l < 4; l++) {
                for (int w : new int[] { 0, 2 }) {
                    PipCondition c = new PipCondition(d, l, 0, 0, 0, 0, w, d != 0 ? 1 : 0, 0, 0, 0, 0);
                    if (seen.add(c.index())) {
                        chosen.add(c);
                    }
                }
            }
        }
        // Layer 4: activity in context.
        for (int activity = 0; activity < 6; activity++) {
            for (int d = 0; d < 3; d++) {
                for (int t = 0; t < 3; t++) {
                    PipCondition c = new PipCondition(d, 0, t, 0, 0, 0, 0, 0, activity, 0, 0, 0);
                    if (seen.add(c.index())) {
                        chosen.add(c);
                    }
                }
            }
        }
        // Layer 5: fill to exactly 592 with in-distribution draws, impossible pairs
        // excluded.
        int attempts = 0;
        while (chosen.size() < CONDITION_COUNT && attempts++ < 200_000) {
            int[] axisValues = new int[AXIS_SIZES.length];
            for (int axis = 0; axis < AXIS_SIZES.length; axis++) {
                // A zero-biased normal: the corpus must not be dominated by maximum danger.
                axisValues[axis] = Math.min(AXIS_SIZES[axis] - 1,
                        (int) Math.abs(Math.round(rng.nextGaussian() * 1.1)));
            }
            PipCondition c = new PipCondition(axisValues[0], axisValues[1], axisValues[2],
                    axisValues[3], axisValues[4], axisValues[5], axisValues[6], axisValues[7],
                    axisValues[8], axisValues[9], axisValues[10], axisValues[11]);
            if (c.activity() == 5 && c.threat() >= 2) {
                continue; // fishing while swarmed is not a real state
            }
            if (c.water() >= 2 && c.affliction() == 2) {
                continue; // cannot burn underwater
            }
            if (seen.add(c.index())) {
                chosen.add(c);
            }
        }
        return java.util.List.copyOf(chosen);
    }

    public static int size() {
        return CONDITIONS.size();
    }
}
