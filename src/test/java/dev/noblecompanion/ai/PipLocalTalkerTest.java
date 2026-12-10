package dev.noblecompanion.ai;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class PipLocalTalkerTest {

    @Test
    void sanitizeReplyRemovesUnsafeNoise() {
        String raw = "\nSure! I can help!\n\nI am not a robot and I know everything about mining.\n";
        String clean = PipLocalTalker.sanitizeReply(raw);

        assertFalse(clean.isBlank());
        assertTrue(clean.length() <= 220);
        assertFalse(clean.toLowerCase().contains("as an ai"));
        assertFalse(clean.toLowerCase().contains("i can help"));
    }

    @Test
    void fallbackReplyStaysShortAndOnBrand() {
        String reply = PipLocalTalker.fallbackReply("warning");

        assertFalse(reply.isBlank());
        assertTrue(reply.length() <= 180);
        assertTrue(reply.toLowerCase().contains("pip") || reply.toLowerCase().contains("you") || reply.toLowerCase().contains("stop"));
    }
}
