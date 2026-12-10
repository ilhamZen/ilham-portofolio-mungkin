package dev.noblecompanion.ai;

import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

import dev.noblecompanion.NobleCompanion;

/**
 * Decides whether Pip's own words are usable, and falls back when they are not.
 *
 * <h2>Why a gate rather than trust</h2>
 * A generative model at any size produces a bad line sometimes. Shipping it anyway is what made
 * the previous build emit "Ma. i fenelco it tot is a firm block that toolds" to players. The gate
 * runs after inference and before the player sees anything:
 *
 * <ol>
 *   <li>Run the model to get text and a confidence score.</li>
 *   <li>If confidence &ge; 0.7 <b>and</b> the coherence check passes, use her words.</li>
 *   <li>Otherwise use the template pool, chosen from her current emotion and context.</li>
 *   <li>Both outcomes are logged, so the fallback rate is visible rather than mysterious.</li>
 * </ol>
 *
 * <h2>Threading</h2>
 * Inference runs on a virtual thread with a hard timeout. A model forward pass that blocks the
 * server thread would be worse than a bad line, so a timed-out generation is treated exactly
 * like a low-confidence one.
 */
public final class PipConstrainedDecoder {

    private static final double CONFIDENCE_FLOOR = 0.70D;
    private static final double COHERENCE_FLOOR = 0.60D;
    private static final long TIMEOUT_MILLIS = 50L;

    private final NobleCompanion plugin;
    private final PipBrainInference brain;
    private final ExecutorService executor = Executors.newVirtualThreadPerTaskExecutor();

    private final AtomicLong aiAccepted = new AtomicLong();
    private final AtomicLong aiRejected = new AtomicLong();
    private final AtomicLong timedOut = new AtomicLong();
    private final Map<String, Long> recentByCategory = new ConcurrentHashMap<>();

    public PipConstrainedDecoder(NobleCompanion plugin, PipBrainInference brain) {
        this.plugin = plugin;
        this.brain = brain;
    }

    /** Where a line came from. */
    public enum Source { MODEL, TEMPLATE, POST_PROCESSED }

    /** A line ready to show, with provenance for logging and debugging. */
    public record Line(String text, Source source, double confidence, double coherence,
                       String reason) {
    }

    /**
     * Produces a line for a context, using the model when it is trustworthy.
     *
     * @param generate  model generation, run off-thread
     * @param fallback  template text to use when the model is not usable
     */
    public Line produce(String category, String context, ModelCall generate, FallbackCall fallback) {
        Line line = attemptModel(category, context, generate);
        if (line != null) {
            aiAccepted.incrementAndGet();
            plugin.getLogger().fine("[Pip speech] MODEL " + line.source()
                    + " conf=" + String.format("%.2f", line.confidence())
                    + " coh=" + String.format("%.2f", line.coherence())
                    + " :: " + line.text());
            return line;
        }
        String text = fallback == null ? "" : fallback.get();
        if (text == null || text.isBlank()) {
            text = "Hmph.";
        }
        plugin.getLogger().fine("[Pip speech] TEMPLATE for " + category + " :: " + text);
        return new Line(text, Source.TEMPLATE, 0.0D, 0.0D, "model rejected");
    }

    /**
     * Speaks through the BPE transformer, which is the primary voice.
     *
     * <p>Its output is passed through the same coherence gate as every other source, so a bad
     * sample still falls back to a template rather than reaching a player.
     */
    public Line speakBpe(String category, float[] drives, PipBpeSpeech speech, float temperature,
                         FallbackCall fallback) {
        if (speech == null || !speech.healthy()) {
            String text = fallback == null ? "Hmph." : fallback.get();
            return new Line(text == null || text.isBlank() ? "Hmph." : text,
                    Source.TEMPLATE, 0.0D, 0.0D, "no bpe model");
        }
        return produce(category, category, () -> {
            String raw = speech.speak(drives, temperature);
            return raw == null ? null : new Raw(raw, 0.90D);
        }, fallback);
    }

    /**
     * Convenience wrapper that drives a {@link PipSpeechInference} directly.
     *
     * <p>Inference happens on a virtual thread; the confidence comes back from the model itself
     * rather than being guessed, so a template the model barely chose is rejected even though its
     * text might look perfectly fine.
     */
    public Line speak(String category, float[] drives, String context,
                      PipSpeechInference speech, FallbackCall fallback) {
        if (speech == null) {
            String text = fallback == null ? "Hmph." : fallback.get();
            return new Line(text == null || text.isBlank() ? "Hmph." : text,
                    Source.TEMPLATE, 0.0D, 0.0D, "no speech model");
        }
        return produce(category, context,
                () -> {
                    PipSpeechInference.Result result = speech.speakWithConfidence(drives, context);
                    if (result == null || result.text() == null) {
                        return null;
                    }
                    return new Raw(result.text(), result.confidence());
                },
                fallback);
    }

    private Line attemptModel(String category, String context, ModelCall generate) {
        if (brain == null || !brain.healthy()) {
            return null;
        }
        try {
            CompletableFuture<Raw> future = CompletableFuture.supplyAsync(() -> {
                Raw raw = generate.call();
                return raw;
            }, executor);

            Raw raw = future.get(TIMEOUT_MILLIS, TimeUnit.MILLISECONDS);
            if (raw == null || raw.text == null || raw.text.isBlank()) {
                aiRejected.incrementAndGet();
                return null;
            }

            // Repair first, then judge: a line with one misspelling can be salvaged, and the
            // repaired text is what gets shown if it passes.
            PipTextPostProcessor.Verdict verdict =
                    PipTextPostProcessor.evaluate(raw.text, COHERENCE_FLOOR);

            if (raw.confidence < CONFIDENCE_FLOOR) {
                aiRejected.incrementAndGet();
                plugin.getLogger().fine("[Pip speech] reject low confidence "
                        + String.format("%.2f", raw.confidence) + " :: " + raw.text);
                return null;
            }
            if (!verdict.usable()) {
                aiRejected.incrementAndGet();
                plugin.getLogger().fine("[Pip speech] reject incoherent ("
                        + verdict.reason() + ") :: " + verdict.repaired());
                return null;
            }
            if (isRepeated(category, verdict.repaired())) {
                aiRejected.incrementAndGet();
                return null;
            }
            Source source = verdict.repaired().equals(raw.text) ? Source.MODEL : Source.POST_PROCESSED;
            return new Line(verdict.repaired(), source, raw.confidence,
                    verdict.validRatio(), "ok");
        } catch (java.util.concurrent.TimeoutException timeout) {
            timedOut.incrementAndGet();
            plugin.getLogger().fine("[Pip speech] inference timed out after "
                    + TIMEOUT_MILLIS + "ms");
            return null;
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            return null;
        } catch (Throwable throwable) {
            aiRejected.incrementAndGet();
            plugin.getLogger().warning("[Pip speech] generation failed: " + throwable);
            return null;
        }
    }

    /**
     * Anti-repetition: the same line cannot be said twice in fifteen minutes.
     *
     * <p>Without this a model with a strong learned habit repeats one phrase forever, which reads
     * as more broken than gibberish because it looks intentional.
     */
    private boolean isRepeated(String category, String text) {
        String key = category + "|" + text;
        long now = System.currentTimeMillis();
        Long previous = recentByCategory.get(key);
        if (previous != null && now - previous < 15 * 60_000L) {
            return true;
        }
        recentByCategory.put(key, now);
        if (recentByCategory.size() > 4000) {
            recentByCategory.entrySet().removeIf(entry -> now - entry.getValue() > 15 * 60_000L);
        }
        return false;
    }

    /** Raw model output before any checking. */
    public record Raw(String text, double confidence) {
    }

    /** Model generation, invoked off the server thread. */
    @FunctionalInterface
    public interface ModelCall {
        Raw call();
    }

    /** Template selection, invoked on the server thread when needed. */
    @FunctionalInterface
    public interface FallbackCall {
        String get();
    }

    /** Statistics for {@code /pip why}. */
    public String stats() {
        long accepted = aiAccepted.get();
        long rejected = aiRejected.get();
        long total = accepted + rejected;
        double rate = total == 0 ? 0.0D : accepted / (double) total;
        return String.format("model accepted %.0f%% (%d/%d, %d timeouts)",
                rate * 100, accepted, total, timedOut.get());
    }

    public void close() {
        executor.shutdownNow();
    }
}
