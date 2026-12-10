# Pip's Drive Brain (v2)

The first brain mapped world state -> one of 18 actions. It was accurate and lifeless: it knew
the player was bleeding, but it could not *mind*, and it said the same thing whether it adored
you or hated you.

This version replaces the classifier with drives — internal parameters that behave like a
nervous system. Nothing is looked up; everything is felt.

```
                    ┌──────────────────────────────────────┐
  player side  ───▶ │                                      │
                    │ 10 drives, each low/med/high/EXTREME │
  server side  ───▶ │  drift · react · cross-saturate      │
                    │                                      │
  social side  ───▶ │                                      │
                    └───────────────┬──────────────────────┘
                                    │
                     ┌──────────────┼──────────────┐
                     ▼              ▼              ▼
                  URGE          REGISTER        WILL
             (act / hold back)  (how it     (how it
                                 sounds)      moves)
```

## The drives

| Drive | Rises with | Means |
|---|---|---|
| `attachment` | company, being clicked, time shared | how bonded Pip feels |
| `protectiveness` | owner hurt, threats, plague | drive to keep them alive |
| `vigilance` | mobs, night, storms, darkness | alertness to danger |
| `irritation` | recklessness, ignored warnings, hoarding | how much the owner grates |
| `attention_hunger` | silence, AFK, being ignored | wanting to be noticed |
| `confidence` | wins, milestones, being listened to | trust in its own judgement |
| `curiosity` | new terrain, caves, enchantments | urge to explore and comment |
| `fatigue` | time awake, plague, long sessions | how worn down it is |
| `patience` | trust, calm, time without friction | how long she waits before acting |
| `sanity` | pain, fatigue, irritation, fear | how well her composure is holding |

Each is a value in `[0,1]`, bucketed:

| Level | Range | Effect |
|---|---|---|
| `low` | 0.00 – 0.30 | barely colours anything |
| `medium` | 0.30 – 0.60 | shapes tone |
| `high` | 0.60 – 0.85 | drives decisions |
| `extreme` | 0.85 – 1.00 | overrides everything, acts even when it should not |

## Three mechanics that make it feel alive

**Drift.** Every drive relaxes toward a baseline at its own rate — excitement fades in a
minute, protectiveness lingers for half an hour. Moods that decay at different speeds are
what make a creature feel continuous instead of reset per event.

**Cross-saturation.** A drive pinned at 1.0 cannot rise further, so terror would flatline
exactly when things got worse. Instead the excess spills sideways: a maximally terrified Pip
becomes *irritable, exhausted and less confident*. EXTREME states escalate into different
behaviour rather than freezing.

**Thresholds, not triggers.** An event produces urges. Each urge has to beat a threshold built
from the *other* drives — confidence lowers it, fatigue and irritation raise it. This is where
"Pip knows the player was hit, and chooses not to act" lives. It is a real outcome, not a
missing branch:

> owner at 3 HP, Pip exhausted and resentful → protectiveness is maxed, intervention is
> urged, and the threshold is too high. **Pip says nothing.**

## Voice from drives

The runtime voice is a structured neural policy, not a template bank. The scheduler builds a
ten-value drive vector; the policy has 32 independent heads over it:

- **frame** — which of 144 grammar-safe sentence frames to use, grouped by register
- **slots** — 17 banks of typed words ("my glow", "the room", "your sword", "the water")
- **opener / tail** — optional per-register flourishes ("Listen.", "Tch.", "That's all.")

The schema assembles the chosen frame and slots, so the result is always grammatical, but the
combination is not a lookup: 400 unseen drive states produced 373 distinct lines, and 17.8% of
them were not in the training corpus. Register still colours the result because frames,
openers and tails are per-register:

| Dominant state | Example line |
|---|---|
| warm | "Your side is steady. Sit down before you fall." |
| cold | "Tch. I'm not repeating myself. The dark is older." |
| tired | "Hah... I'm running on empty. Don't ask for more. ..." |
| hollow | "The deep is familiar. That's all." |

`pip_voice.py` remains the reference for the hand-written fallback lines; it is not the runtime
generator.

## Movement from will

FOLLOW is still FOLLOW — the mode is a contract, and drives only choose the point inside it.
Within 1.6–6.5 blocks, mood decides where Pip sits and how it moves:

| Soul | Distance | Height | Speed | Reads as |
|---|---|---|---|---|
| fresh | 3.4 | 1.5 | 0.82 | steady |
| devoted | 1.6 | 1.2 | 1.25 | eager |
| resentful | 5.3 | 1.9 | 0.51 | sulking at the back |
| terrified | 2.2 | 2.1 | 0.71 | close, fast, twitchy |
| lonely | 1.6 | 1.9 | 1.15 | crowding for attention |
| exhausted | 4.8 | 1.6 | 0.25 | lagging |

Fear is *fast*; exhaustion is slow. When both are extreme they fight, and the movement profile
says so.

## What is perceived

Everything the plugin can read, from three sources:

- **player**: health, absorption, hunger, air, fire, fall, sprint/sneak/fly/swim, vehicle,
  hands, inventory fullness, block looked at, damage source and attacker, deaths, sleep, XP
- **server**: time, weather, light (sky and block), biome, dimension, Y level, underground,
  mobs and targets, other players, drops, TPS
- **social**: trust/affection/respect, active hours, friend online, days since friend,
  last interaction, times helped or refused

Damage is classified: hit by a **mob** and hit by a **player** produce different events
(a player's blow reads as personal and raises irritation as well as fear).

## Files

| File | Role |
|---|---|
| `pip_drives.py` | drives, levels, event impacts, spillover, urges, thresholds |
| `pip_perception.py` | sense streams → events, plus urge relevance context |
| `pip_voice.py` | hand-written fallback composer (reference) |
| `pip_corpus.py` | frames, slot banks, openers/tails, corpus + schema |
| `pip_speech_model.py` | trains the 32 heads, exports fp32 ONNX |
| `encrypt_speech_model.py` | bundles ONNX + schema into `pip_speech.enc` |
| `pip_instinct_movement.py` | drives → follow geometry and speed |
| `pip_brain_v2.py` | the whole creature; run it to watch a session |
| `test_drives.py` | behavioural tests for everything above |

```bash
python3 pip_brain_v2.py    # watch a session play out
python3 test_drives.py     # behavioural suite
```

## Still to do

- Hook the remaining Bukkit events into `PerceptionEngine` (DamageCause, PlayerInteract, etc.)
- Feed `MovementWill` into `PipFlightController` instead of fixed intents
- Persist drives per player so moods survive a restart
- Balance event weights against real sessions
