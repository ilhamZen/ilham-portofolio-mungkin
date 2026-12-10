# What testing caught (and what it cost to find)

Every one of these bugs produced a model that scored respectably and behaved wrongly. None
of them would have been visible from an accuracy number alone. They are recorded here because
the same classes of mistake are easy to reintroduce.

## Data and simulation

**1. Clamping observations to [-1, 1] made health negative.**
`observe()` clamped every noisy feature to `[-1, 1]`. Health 0.02 minus 0.09 of sensor fog is
-0.07, so the dataset contained players at -0.11 health. The heal/refuse boundary had no
consistent meaning, which is why a "bleeding, distrusted" player was advised to heal. Fixed by
clamping each feature to its real domain and keeping only the two trend features signed.

**2. The teacher was too vague to imitate.**
Weights that differed by a factor of two produced 0.754 nats of entropy; only 24% of samples
had a decisive label. Accuracy plateaued at 64% and no amount of training helped, because the
task itself was ill-posed. Scaling the logits (`SHARPNESS = 2.5`) and suppressing non-leading
concerns cut entropy to 0.147 nats with 75% decisive labels, and accuracy jumped to ~89%.

**3. Two actions were unreachable.**
`CURE_PLAGUE` needs plague stage >= 2, but no scenario ever created that state (19k examples
in 7.5M). `COMMENT_MISSING_FRIEND` needs `days_since_friend > 1.5`, but the friend flag flipped
every ~100 ticks so the counter never got there (0 examples). Both got dedicated scenarios.

**4. Falling was erased before it was seen.**
`step()` re-rolled ground contact and reset `fall_distance` before the teacher read the state,
so `WARN_FALL` almost never fired. Fixed by keeping the player airborne through the scenario
window.

**5. A hidden 0.5 threshold told rested players to flee.**
Combat used `1 - health`, so a 90%-health player scored 0.1 and was advised to retreat from a
swarm. Added `combat_fitness` (health, stamina and mob pressure combined) and set the
crossover at the value a real healthy player produces (0.22), not 0.5.

**6. Two actions fought over the same decision.**
`STEAL_COIN_TAX` and `COMMENT_GLOUTONY` fired together on low trust and the comment always
won, so the theft behaviour was untrainable. Scoring theft above the comment fixed it.

**7. Trust had no causal effect on healing.**
The refuse branch was scored against a generic danger term, so a 5%-health player generated
enough "danger" to swamp trust. The model learned the correlation it could see ("low trust ->
refuse") and applied it even to a drowning player. Fixed by making the heal/refuse choice
pure trust, and exposing `trust_vs_danger` and `want_to_help` as features.

## Export and serving

**8. The action mask was applied to the wrong axis.**
`(18,1) - (batch,18)` gave an `(18,18)` penalty matrix; ONNX accepted it and masked the wrong
thing. Worse, scaling the penalty by a scalar *before* expanding produced `(batch,batch,18)`.
Fixed by expanding to the logits' exact shape first, then scaling.

**9. The penalty had the wrong sign.**
`Sub(maskoff, mask)` gave masked actions `+1e9` instead of `-1e9`, so the model actively
preferred illegal actions. `Sub(mask, maskoff)` is correct.

**10. `ByteBuffer.wrap` broke every inference.**
`ByteBuffer.wrap(array)` returns a buffer positioned at the end, so ONNX Runtime read zero
elements and threw. `FloatBuffer.wrap(float[])` has no such trap.

**11. The GCM associated data did not match.**
The encryptor authenticated the 4-byte magic; the decryptor authenticated magic + version (6
bytes). The result was an `AEADBadTagException` that looked exactly like a corrupt model file.

## Verification that made these visible

- `diagnose_sanity.py` - hand-written situations that a 89% model can still get wrong
- `verify_contract.py` - action order, feature order and normalisation across Python and Java
- `.tools/JavaBrainCheck.java` - the plugin's real decryptor and inference against the shipped
  bundle, in a JVM with no server
- `verify_onnx()` - asserts that no illegal action survives the mask in the exported graph

## Test harness bugs (equally dangerous)

A wrong *test* is worse than no test: it hides real failures and invents imaginary ones. Three
of the failures in this project were in the harness, not the model.

**12. Hand-written action masks offered impossible choices.**
A test offered `COMMENT_GLOUTONY` to a plague patient who had made zero transactions. The model
picked it (it was the only conversational option) and the test blamed the model. Masks are now
derived from the world state using the plugin's own rules (`diagnose_sanity.mask`).

**13. Vectors were outside the training distribution.**
The "seconds since each action last fired" block averages ~0.83 in real play. The harness left it
at 0, so a full-health player was read as "no action has ever been taken" and the model predicted
`HEAL_URGENT` at 73%. Every test vector now seeds the history blocks at their resting value.

**14. Vector indices were magic numbers.**
`calm[14] = 1.0` was meant to set `on_ground`; index 14 is `fall_distance`. Both harnesses now
build vectors from named features and derive the computed ones identically.

**15. Python and Java disagreed, and both looked plausible.**
The only way this surfaced was running the *same* cases through the real plugin classes in a JVM
(`JavaBrainCheck`). It now also reads the feature list out of `pip_world_sim.py` and the enum order
out of `PipAction`, so a reordering fails loudly instead of producing subtly wrong behaviour.

## Movement

**16. A cruising speed is not a maximum.**
`PipFlightController` at the configured 0.45 blocks/tick could not keep up with a sprinting
owner (~0.25 blocks/tick sustained, plus vertical correction), so the manager's 20-block
`teleportDistance` fired every few seconds. The "smooth dynamic flight" would never have been
observed in game. Added a catch-up term (up to 2.4x when far behind) with a matching velocity
ceiling, and `FlightSim` asserts it.

**17. Urgent body language must expire.**
An intent set by the brain with no hold window meant one bleed at hour two left Pip permanently
hovering in an alert pose, because the scheduler only re-sets intent when a new decision is made.

## Voice

**18. A char model can fit the corpus and still write noise.**
The first voice was character-level. It learned the alphabet and the punctuation rhythm, and
produced strings that scored well on next-character loss while being unreadable. Character
accuracy is not sentence quality; there is no point in the loss curve where the output becomes
language.

**19. A word model memorised whole lines and produced salad elsewhere.**
The next attempt predicted words and reached 72% top-1. On training-adjacent prompts it
reproduced lines verbatim; on anything else it glued high-probability words together
("you'd... you'd..."). Best-of-N made it worse: the sampler converged on the most generic
sentences in the corpus. A small model with a flat vocabulary has no syntax to fall back on.

**20. The corpus was the real bug.**
The original composer lowercased everything and concatenated fragments chosen independently,
so it could emit "Oh! the door is breathing." and duplicate clauses. The model was faithfully
learning broken grammar. Rewriting the corpus as **typed frames plus slot banks**, with
`_sentence()` applied to every line, fixed the data before touching the architecture.

**21. One label per line capped entropy, then one frame per line capped variety.**
Concatenating opener + frame + tail into a single label made the classification target
enormous; accuracy stalled around 78%. Collapsing each line to a single frame removed the
problem but left only 144 possible sentences. The shipped design keeps one head per decision
(frame, each slot bank, opener, tail) and records all of them as metadata, so the model learns
each choice separately and the schema recombines them.

**22. The ONNX GELU was the exact-erf form, not the tanh approximation.**
NumPy trained with `0.5*x*(1+tanh(...))`; the exporter emitted `erf(x)`. Both are "GELU", both
run, and the exported model agreed with the trainer on only ~92% of head argmaxes. The fix is
to export the same approximation the trainer uses, then assert agreement on real vectors.
fp32 now agrees 100%; int8 agrees 98.49%, which is why int8 is not shipped.

**23. The schema parser split `HEAD|name|offset|size` into three fields.**
`split("\\|", 3)` left `offset|size` as one token, so the model failed to load and the plugin
silently fell back to the dialogue file. The unit test caught it only after it was pointed at
the real encrypted bundle. The parser now uses four fields, and `PipSpeechInferenceTest`
decrypts the shipped resource, speaks 60 lines, checks realisation, and rejects a tampered
bundle.

**24. Two test expectations were wrong, not the model.**
The sentence realiser capitalises the first letter of each clause, so `"i waited. then i
stopped"` becomes `"I waited. Then i stopped."` (the pronoun inside the second clause is not
special-cased). The test expected `"Then I..."`. Another assertion stripped the trailing
hyphen and then expected the hyphen back. Fixing the test, not the implementation, was correct;
the Python and Java realisers agree.

## Verification

```
javac ... @sources.txt                                   # compiles against real Paper API
python verify_contract.py --model pip_world_policy_int8.onnx
python diagnose_sanity.py pip_world_policy_int8.onnx      # 15 hand-written situations
java JavaBrainCheck <enc> <pass> <onnx>                   # real decryptor + ONNX in a JVM
java FlightSim                                            # movement: jitter, escape, catch-up
gradle test                                               # includes PipSpeechInferenceTest
python pip_speech_model.py --data corpus_big.jsonl --eval-only
```
