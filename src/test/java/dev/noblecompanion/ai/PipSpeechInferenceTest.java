package dev.noblecompanion.ai;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;
import java.util.logging.Logger;

import org.junit.jupiter.api.Test;

class PipSpeechInferenceTest {

    private static final String PASSPHRASE = "NobleCompanion_Pip_Brain_v1_2026";

    @Test
    void decryptsAndSpeaksFromTheJarResource() {
        PipSpeechInference speech = new PipSpeechInference(
                Logger.getLogger("PipSpeechInferenceTest"), PASSPHRASE.toCharArray());
        try {
            assertTrue(speech.healthy(), () -> "speech model failed: " + speech.failureReason());
            assertTrue(speech.frameCount() >= 100, "expected the full frame bank");

            float[] neutral = {0.40F, 0.50F, 0.25F, 0.10F, 0.35F,
                    0.45F, 0.55F, 0.15F, 0.60F, 0.80F};
            Set<String> distinct = new HashSet<>();
            for (int i = 0; i < 60; i++) {
                String line = speech.speak(neutral, "idle");
                assertNotNull(line);
                assertFalse(line.isBlank());
                assertTrue(line.length() <= 240, line);
                int firstLetter = 0;
                while (firstLetter < line.length() && !Character.isLetter(line.charAt(firstLetter))) {
                    firstLetter++;
                }
                assertTrue(firstLetter < line.length()
                        && Character.isUpperCase(line.charAt(firstLetter)), line);
                char end = line.charAt(line.length() - 1);
                assertTrue(end == '.' || end == '!' || end == '?' || end == '\u2026', line);
                distinct.add(line);
            }
            assertTrue(distinct.size() >= 3, "expected variety, got " + distinct.size());
        } finally {
            speech.close();
        }
    }

    @Test
    void sentenceMatchesThePythonRealiser() {
        assertEquals("You're back.", PipSpeechInference.sentence("you're back"));
        assertEquals("I waited. Then i stopped.", PipSpeechInference.sentence("i waited. then i stopped"));
        assertEquals("Stop.", PipSpeechInference.sentence("Stop-"));
        assertEquals("...Right.", PipSpeechInference.sentence("...right"));
    }

    @Test
    void tamperedBundleIsRejected() throws Exception {
        byte[] bundle = PipSpeechInference.class.getResourceAsStream("/models/pip_speech.enc").readAllBytes();
        byte[] tampered = bundle.clone();
        tampered[tampered.length - 1] ^= 0x01;
        boolean rejected = false;
        try {
            PipSpeechInference.decrypt(tampered, PASSPHRASE.toCharArray());
        } catch (Exception expected) {
            rejected = true;
        }
        assertTrue(rejected, "a modified speech bundle must fail authentication");
        Arrays.fill(tampered, (byte) 0);
    }
}
