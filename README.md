# Pip's World Model

Pip's brain is a small neural network trained on a simulated Minecraft server, encrypted
inside the plugin jar, and executed offline by ONNX Runtime. Her voice is a second,
separate network in the same jar. No network access, no API keys, no external service.

## What it is (and is not)

- **It is** a behavioural _policy_: 30 live world features in, 18 actions out, trained by
  imitation on a tick-level server simulation.
- **It is not** a free-form language model, and it is not a cloud LLM. A small
  network cannot write arbitrary prose, and a real LLM cannot run inside a game tick. Her
  voice is therefore a **structured speech policy**: ten drives in, a learned choice of mood,
  sentence frame and slot words out. The frame schema turns that choice into a grammatical
  sentence. It is generative (unseen drive states produce new combinations), but bounded
  enough to stay in character and to run in under a millisecond.

### Why not a pretrained Hugging Face model

Every pretrained option is the wrong shape or size for this job:

| Candidate                                | Problem                                                                                                                                                                                      |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sentence-transformers/all-MiniLM-L6-v2` | 90.9 MB of weights; ONNX bundles ship at ~113 MB; by the time it reaches the game tick it has told you that "the player has 3 hearts" resembles "the player has 3 hearts"                    |
| `roneneldan/TinyStories-1M`              | A 1M-parameter story generator. It has never seen an HP bar, a plague stage or a mob spawn. Fine-tuning it on a few thousand lines of server log would still teach it nothing about _acting_ |
| Any Llama/Qwen-class model               | Hundreds of MB to multiple GB. Cannot be bundled in a plugin jar and cannot run inside 50 ms/tick                                                                                            |

A pretrained conversational model would make Pip _talk_ better. It would not make Pip
_understand the world_ better. "Feeling the world" is a control problem: it needs input
features sampled at tick rate, not vocabulary. So the knowledge comes from the simulation.

## Pipeline

```
ml/pip_world_sim.py         the simulated server and the teacher policy
ml/pip_dataset.py           rollouts -> pip_dataset.npz (bounded memory)
ml/train_world_policy.py    trains, evaluates, exports INT8 ONNX
ml/encrypt_world_model.py   AES-256-GCM -> src/main/resources/models/pip_world_policy.enc

ml/pip_corpus.py            grammar-safe frames, slot banks, openers/tails, schema
ml/pip_speech_model.py      trains the speech heads, exports fp32 ONNX
ml/encrypt_speech_model.py  bundles ONNX + schema -> models/pip_speech.enc
```

### 1. The simulated server (`pip_world_sim.py`)

One tick per second, per player, for thousands of episodes. Modelled:

- health, damage from mobs and falls, drowning air, hunger, regeneration
- stamina drain from sprinting, stamina recharge while resting
- plague: spreads, scales per stage, drains health, mutes Pip's voice (stage ≥ 2)
- hostile spawns by night / underground / profession, aggro on the owner
- day/night, sky and block light, Y-level, cave detection
- professions, transaction bursts, purses
- friends logging in and out, AFK drift, playtime milestones
- **relationship drift**: trust falls when the player ignores warnings, rises when they
  survive a crisis; affection follows company; respect follows skill

Every episode emits a state plus the teacher's action distribution. Forced _scenarios_
(critical, swarm, cave, mining_y11, drowning, falling, social, bonded_social, …) guarantee
that rare states are represented instead of being a rounding error.

The teacher is the dry-run version of the design: "if the owner is dying, heal; if trust is
gone, refuse; if the swarm is survivable, support; if it is not, retreat." It produces
labels only — it is never shipped.

### 2. The dataset (`pip_dataset.py`)

Episodes are simulated and written to `.npz` in chunks, so memory stays flat. A naive
in-memory version of this pipeline peaked over 26 GB and was killed by the OOM killer.

### 3. The network (`train_world_policy.py`)

```
input(70) = 34 world features + 18 action-recency + 18 seconds-since-action
  -> Dense(96) -> GELU -> Dense(48) -> GELU -> Dense(18) -> masked softmax
```

Features 31-34 are **derived** (`combat_fitness`, `survival_pressure`,
`trust_vs_danger`, `want_to_help`). They exist because the raw list made the network infer them
from scratch, and it got them wrong: a 22%-health player was told to brawl an eight-mob swarm,
and a drowning player was offered sarcasm.

- ~12,200 parameters (the whole model is ~50 KB before quantisation)
- trained with AdamW, label smoothing into the teacher's full distribution (distillation)
- action-history dropout, so it cannot rely on owning perfect memory
- after SGD, the output layer is refit in closed form against the teacher distribution
  (`oracle_weights`), then kept **only if it improves** accuracy
- evaluated on **held-out worlds**: unseen seeds, unseen player personalities, 1.6x and
  2.4x the training sensor noise, plus a behavioural check on a fresh world

The legality mask is part of the exported graph: illegal actions are pushed to −1e9 before
the softmax, so the model can never emit an impossible action.

### 4. Encryption (`encrypt_world_model.py`)

`AES-256-GCM`, key derived with PBKDF2-HMAC-SHA256 (200k iterations) from a passphrase plus
a random per-build salt. The 4-byte magic header and version are authenticated as additional
data. Decryption happens in memory; the plaintext is never written to disk.

**What this protects against, honestly:** casual extraction from the jar, and anyone trying
to swap the model for another without the passphrase. It does **not** stop a determined
operator: a server can derive a 256-bit key from any passphrase in roughly two minutes, so
a key shipped inside the artefact is obfuscation, not secrecy. Making the model unreadable
to the machine it runs on requires remote attestation, which an offline plugin cannot have.

## Voice

The world model decides what Pip _does_. The speech policy decides what she _says_. It is
deliberately not a free-form generator: an earlier character-level and then word-level model
could learn the corpus statistics and still produce word salad, because a small network cannot
learn syntax from a few thousand lines. The fix was to make the grammar a constraint instead
of something to be learned.

### Corpus (`pip_corpus.py`)

Every training line is assembled from a **grammar-safe frame** plus typed slots:

```
"{subject} is {state}."          subject: my glow / the room / your sword / the water
"{verb_phrase}, {tail}."         verb_phrase: a complete clause, not a fragment
```

There are 144 frames, 17 slot banks and 8 registers (`warm`, `cold`, `afraid`, `tired`,
`bright`, `hollow`, `sad`, `proud`). Optional openers ("Listen.", "Tch.", "Hm?") and tails
("That's all.", "Obviously.", "...") are drawn from per-register banks. The composer records
`frame`, `slots`, `opener`, `tail` and `register` for every line, so the trainer learns a
classification problem instead of a sequence. The corpus is 15,685 unique lines; every line
passes through the same `_sentence()` capitalisation/punctuation pass used by the Java
realiser.

### Heads (`pip_speech_model.py`)

```
drives(10) -> shared trunk -> 32 independent heads
  1 x frame (144)
 17 x slot  (one head per bank)
  8 x opener + 8 x tail (one pair per register, class 0 = none)
```

59,011 parameters, ~261 KB as fp32 ONNX. Each head is trained independently with Adam and a
little label smoothing; the head logits are exported with the schema as ONNX metadata. At
runtime the drive vector is computed from the live companion state (attachment, protectiveness,
vigilance, irritation, attention hunger, confidence, curiosity, fatigue, patience, sanity),
the frame and slots are sampled with temperature, and the schema assembles the sentence.

This is not a lookup table: the trainer never sees most drive combinations, and evaluation on
400 unseen drive states produced 373 distinct lines, 17.8% of which were not in the corpus,
with zero identical lines across six tested moods.

### Fidelity

The fp32 graph is what ships, because it reproduces the NumPy trainer exactly (100% head
agreement). The int8 copy is smaller but agrees only 98.49%, which is enough to change a
sentence; it is kept for size comparison, not for runtime. Export uses the **tanh GELU
approximation**; an earlier export accidentally used the exact-erf form, which silently
dropped agreement to ~92% and was only caught by comparing head argmaxes.

### Encryption and bundle (`encrypt_speech_model.py`)

The speech bundle uses the same `AES-256-GCM` / PBKDF2 scheme as the world model, with a
line-oriented schema (no JSON parser in the plugin). Header:

```
"NCSP" | version | salt(16) | iv(12) | ciphertext | tag(16)
plaintext = onnx_len(u32) | onnx | schema_len(u32) | schema_utf8
```

The runtime class is `ai/PipSpeechInference`; it decrypts in memory, parses the schema, runs
the heads, samples and realises the sentence. It is attached to
`companion/CompanionManager`, which asks it first in `say()` and falls back to the curated
dialogue file if the bundle is missing or unhealthy. Chat replies and decision comments both
go through this path, so she has one voice.

## Java side

| Class                         | Role                                                     |
| ----------------------------- | -------------------------------------------------------- |
| `ai/WorldSensor`              | samples the live server into the 30 training features    |
| `ai/PipWorldFeatures`         | assembles the 66-value input; owns action-recency memory |
| `ai/PipBrainInference`        | decrypts the model, runs ONNX, verifies label order      |
| `ai/PipDecisionEngine`        | safety floor → neural policy → rule-based instincts      |
| `ai/PipAction`                | the 18 actions, in exact model order                     |
| `ai/PipSpeechInference`       | decrypts `pip_speech.enc`, runs the 32 heads, realises text |
| `ai/PipLocalTalker`           | offline chat entry point; context keywords → drive bias  |
| `companion/CompanionManager`  | owns the voice; `say()` tries the model first            |
| `companion/PipBrainScheduler` | one decision per second per player, with cooldowns       |
| `companion/PipFlightController` | turns decisions into motion (see below)               |

### Movement

Pip's body is driven by a steering controller, not by damping velocity each tick. The old
approach (`setVelocity(velocity.multiply(0.72))` every two ticks, re-aimed at the owner's feet)
was a spring with no speed limit: it jittered while following, snapped between targets, and
never expressed intent.

`PipFlightController` keeps a velocity integrated toward a goal with speed and turn limits, so
turns are arcs. It has nine intents which the brain selects after every decision:

| Intent | Used for | Motion |
|---|---|---|
| `FOLLOW` | default | trails the owner, eases into a slow orbit when close |
| `ORBIT` | calm / silent | lazy circle around the owner's shoulders |
| `WANDER` | fetching, `WANDER` stance | slow lissajous drift |
| `HOLD` | `STAY` stance | frozen, tiny weave only |
| `ALERT` | healing, curing plague | darts to the owner's side at double speed |
| `PROTECT` | combat support | hovers low and close, between owner and harm |
| `RETREAT` | refusal, danger | backs off along the danger line, stays in sight |
| `PLAY` | greeting, soulbond | fast orbit around the owner's head |
| `DEJECTED` | ignored, low trust | trails lower and slower |

Urgent intents hold for 2.5-6 seconds then relax to the stance's resting intent, so one bad
moment does not leave Pip permanently in an alert pose. A catch-up term lets Pip exceed its
cruising speed when far behind; without it a sprinting owner outran Pip and the old
`teleportDistance` fallback fired every few seconds instead of flying.

### Safety floor

A simulation is not a server. Almost every critical moment is handled by the model, but the
life-threatening ones are handled by deterministic rules that the model **cannot** override:

- health < 20% → heal (or refuse, if trust < 30)
- air < 15% → water breathing
- falling < 45% health → slow falling

Everything else is the network's call. If the model is missing, unsure (< 55% confidence) or
the input is malformed, Pip falls back to its rule-based instincts rather than doing nothing.

### Inspecting it

```
/pip why     -> "Model: world model online (66 inputs, 18 actions)" + last decision and reason
```

Every decision logs its provenance at FINE level, e.g.
`brain:COMBAT_SUPPORT (81%)` or `rule: stamina` or `safety: critical health`.

## Constraints

| Constraint             | Target              | Actual                         |
| ---------------------- | ------------------- | ------------------------------ |
| Model size (quantised) | manageable in a jar | see `training_report.json`     |
| Parameters             | < 500K              | 12,390                         |
| Inference latency      | < 5 ms              | one small matmul chain         |
| Memory footprint       | < 10 MB             | session + 66 floats per player |
| Validation accuracy    | > 80% held out      | see `training_report.json`     |
| Speech parameters      | < 100K              | 59,011                         |
| Speech size            | in a jar            | 261 KB fp32 / 272 KB encrypted |
| Speech distinctness    | > 50% unseen states | 93.25% (373/400)               |
| Speech mood separation | mood changes words  | 0/6 identical lines            |

## Rebuilding

```bash
python3 -m venv .venv && .venv/bin/pip install numpy onnx onnxruntime cryptography
cd Archive/ml

# world model
.venv/bin/python pip_dataset.py --episodes 3000 --hours 1.5
.venv/bin/python train_world_policy.py --data pip_dataset.npz --epochs 30
.venv/bin/python encrypt_world_model.py --model pip_world_policy_int8.onnx

# voice
.venv/bin/python pip_corpus.py --count 40000 --seed 11 --out corpus_big.jsonl
.venv/bin/python pip_speech_model.py --data corpus_big.jsonl --epochs 20 --seed 3
.venv/bin/python encrypt_speech_model.py --model pip_speech.onnx
```

The world trainer exits non-zero if held-out accuracy drops below 80%, and the speech trainer
exits non-zero unless at least half of 400 unseen drive states produce distinct lines and mood
change alters her output. A regression cannot be shipped silently.
