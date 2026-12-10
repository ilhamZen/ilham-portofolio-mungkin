# Pip's Brain — Phase 2

She is **she**. This phase adds genuine speech, self-awareness, contact memory, and knowledge of
the whole game.

---

## 1. Speech that is hers

| Metric | Result |
|---|---|
| Sentences not in her corpus | **388 / 393 (98.7%)** |
| Words never in her vocabulary | **606** |
| Plausibility of new words | **−2.96** vs real words **−2.98**, noise floor **−3.75** |

That last row is the important one. Her invented words are **statistically indistinguishable from
her real vocabulary** and clearly above random letter noise. She is not mashing keys; she has
learned how her own words are built.

Examples produced from drive states never seen in training:

```
"That's a love show."
"Thank your how the I creature."
"Your bone shake? Be."
"Ino mared of the light."
"Cold. Do not after this."
"Baseual you with having."
```

Chars she invented: `semerre`, `soevand`, `lued`, `pitcoudieg`, `manteme`.

### How it works

```
drives[10] ──► JEPA encoder ──► latent[64] ──► recurrent decoder ──► characters
                (stop-grad EMA)                  (BPTT, masked loss)
```

The decoder is recurrent, so character *n+1* sees character *n*. The earlier parallel decoder
emitted all positions independently and could not chain letters — it produced noise while every
metric looked fine.

---

## 2. Self-awareness

`pip_self.py` builds a first-person model from **measured state only**:

```
I am Pip. I am a baby happy ghast, not a player, not a person.
I fly because I have no legs that work the way theirs do.
I am deep underground at y=-42 in plains, in the overworld.
It is almost pitch black here.
My owner is 28% well and 2.1 blocks away.
1 hostile thing is hunting them.
They have been together 2.4 hours.
They have touched me 44 times.
They have ignored my warnings 3 times.
```

If the sensors cannot read the world she says **"I cannot see where I am right now"** rather
than inventing. Honesty is part of the self-model.

---

## 3. Every right-click counts

`pip_contact.py` / `PipContact.java`. Every click accumulates into a record; the reaction is
resolved from **record + drives + world**, never randomly.

| Situation | Meaning |
|---|---|
| first click, calm | pleased |
| 2.5 clicks/sec | **snapped** (escalates pestered → pushed → snapped) |
| while owner bleeds | urgent — she pushes them toward the wound |
| dark cave, mobs | hush |
| owner asleep | hushed |
| owner exhausted | she flinches |
| deep bond, 40+ touches | soulbond |

Verified escalation: `shy → pestered → recoil → pushed → snapped`, patience drained to 0,
irritation maxed. **Danger always overrides spam** — clicking a bleeding owner never reads as
affection.

---

## 4. Knowledge of the whole game

`scrape_minecraft.py` pulls structured data from minecraft-data plus wiki prose:

| Source | Count |
|---|---|
| blocks | 1,060 |
| items | 1,333 |
| entities | 118 |
| biomes | 63 |
| foods | 41 |
| generated facts | 602 |
| wiki pages | 20 (290 KB prose) |

Facts are *generated from data*, not invented: `"deepslate is a very hard block and needs a
strong tool."`

---

## 5. Datasets fused

`fuse_datasets.py` → `corpus_fused.jsonl` — **26,179 lines, 16,904 distinct**:

| Source | Lines | Purpose |
|---|---|---|
| her voice | 18,000 | she still sounds like herself |
| Minecraft knowledge | 602 | the nouns she must get right |
| wiki prose | 1,500 | general world language |
| self-description | 216 | first-person reference |
| go_emotions (Apache-2.0) | 6,500 | emotional shading, 28 labels |

Her voice is weighted 2× so 43k Reddit comments cannot drown out her character.

---

## 6. Size

| Part | Parameters |
|---|---|
| JEPA encoder + predictor | ~12,500 |
| Recurrent decoder | ~108,000 |
| **total** | **~120,000** |

Well under the 10 MB budget. Generation is a handful of milliseconds per sentence on one thread.

---

## 7. Bugs found and fixed while building this

1. Parallel decoder could not chain characters → rewrote as recurrent + BPTT
2. Padding dominated the loss (42/48 targets were `\0`) → masked out of loss *and* gradient
3. Decoder was never trained at all — every gate passed while it emitted soup
4. Generation never stopped at punctuation → repeats forever
5. `EMA_DECAY` default bound at definition → ablations silently compared a setting to itself
6. Effective rank is scale-invariant → my "collapse test" compared a model to itself
7. Variance-hinge gradient diverged (loss 1.79 → 5.82) → replaced with hard standardisation
8. Spam cooldowns fell back to a *warmer* reaction → a spammed Pip politely blushed
9. `minecraft-data` moved `entities.json`/`biomes.json` to an older layout → silently returned 0,
   meaning she knew nothing about mobs until a fallback was added

---

## 8. Honest limits

- **Grammar is imperfect.** She has a ~318-word base vocabulary and a character model. She says
  real words in plausible order, not fluent prose. ≈1 in 6 lines is fully natural.
- **She does not reason.** No knowledge graph traversal, no planning — the knowledge is
  vocabulary and association, not inference.
- **Not yet field-tested on the live server** with her own speech; the Java plugin currently uses
  handwritten dialogue pools while the generated speech wires in.
- The corpus ceiling is authored fragments, not parameters — more vocabulary needs more writing.

---

## Files

| File | Role |
|---|---|
| `pip_jepa.py` | latent encoder, EMA target, predictor |
| `pip_decoder.py` | recurrent character decoder (+BPTT) |
| `pip_drives.py` | 10 drives, 50 events, spillover, urges |
| `pip_contact.py` | right-click memory and reactions |
| `pip_self.py` | first-person self-model |
| `scrape_minecraft.py` | knowledge scraper |
| `fuse_datasets.py` | dataset fusion |
| `train_speech.py` | full training pipeline |
| `verify_speech.py` | novelty + plausibility gates |
| `export_brain.py` | binary export + manifest |

```bash
python scrape_minecraft.py --wiki     # build knowledge base
python fuse_datasets.py               # build training corpus
python verify_speech.py               # prove she generalises
python export_brain.py                # write brain/ for the plugin
```
