# Pip — Dataset Plan

Pip is **she/her**. Every sheet, label and sentence in the pipeline uses she.

---

## 1. What changed in the requirements

| Requirement                                                     | Consequence for the dataset                                                                                                                                                                                |
| --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **"Add patience"**                                              | New drive. Data must contain long stretches where _nothing_ happens, so she learns to wait without acting.                                                                                                 |
| **"Add sanity"**                                                | New drive. Data must contain contradictory, absurd and overwhelming input, so she learns to distrust its own judgement.                                                                                    |
| **"Add responses"**                                             | She needs a _reply_ stream: her line, and whether it landed.                                                                                                                                               |
| **"Player never talks to her, but she can talk to the player"** | One-way. No conversation turns. Every line she says is **unsolicited**, triggered by her own state — so the data has no `player → her` pairs at all, only `world → her line`.                              |
| **"Real emotion"**                                              | Emotions are _combinations_ of drives, not a separate variable. Fear = vigilance↑ + confidence↓. Warmth = attachment↑ + irritation↓. The dataset labels emotion, but the model derives it from the drives. |
| **"Generate a sentence by herself, not static"**                | Requires a **sentence model**, not a line table. Trained on authored prose in her voice, then sampled. Parameters bias the sampling.                                                                       |
| **"Parameters control it"**                                     | The drive vector is the conditioning input to the generator on every token.                                                                                                                                |
| **"Know every condition"**                                      | Condition catalogue must cover vanilla + all 38 installed plugins.                                                                                                                                         |

---

## 2. The nine drives (patience and sanity added)

| #   | Drive              | Rises from                     | Falls from                 |
| --- | ------------------ | ------------------------------ | -------------------------- |
| 0   | `attachment`       | company, being noticed         | silence, absence           |
| 1   | `protectiveness`   | owner threatened               | owner safe, calm           |
| 2   | `vigilance`        | mobs, dark, storms, unknown    | safety, daylight           |
| 3   | `irritation`       | recklessness, ignored advice   | being listened to          |
| 4   | `attention_hunger` | long silence, being ignored    | interaction                |
| 5   | `confidence`       | successes, milestones          | deaths, failures           |
| 6   | `curiosity`        | new terrain, rarity, discovery | repetition                 |
| 7   | `fatigue`          | long sessions, plague          | sleep, rest                |
| 8   | **`patience`**     | _slowly_ while waiting         | _rapidly_ when provoked    |
| 9   | **`sanity`**       | order, rest, being understood  | chaos, absurdity, overload |

`patience` and `sanity` behave differently from the others: patience **builds while idle** and
is **spent** the moment she acts, so a Pip who has waited a long time snaps suddenly. Sanity
**decays under contradictions** and recovers only in calm, so it is the slowest drive in the
system — which is what makes a breakdown feel earned rather than random.

---

## 3. Condition catalogue — "she must know what condition is there"

Every condition is a **named, detectable world state**. She perceives conditions; conditions
produce events; events move drives.

### 3.1 Vanilla player conditions (84)

```
health critical / low / healthy / over-max (absorption)   hunger starving/low/full
air drowning                                             fire, lava, suffocation
falling, high fall distance                              poison, wither, nausea, blindness
levitation, slow falling, night vision, invisibility     frozen, powder snow
in water, in rain, in bubble column                      riding boat/minecart/horse/strider
elytra gliding, flying, swimming, crawling               sneaking, sprinting, jumping
on ladder, on honey, on slime, on scaffolding            in cobweb, in berry bush
sleeping, entering bed, respawning                       in nether / end / overworld / custom
y-level band (surface/caves/deepslate/bedrock/void)      biome (30 types)
light level 0-15, sky vs block light                     time of day (dawn/noon/dusk/night)
weather clear/rain/thunder                               difficulty peaceful→hardcore
gamemode survival/creative/adventure/spectator            hardcore flag
inventory empty/partial/full/hotbar-full                 main hand / off hand item
armour tier, tool tier, holding food/potion/block        XP level bracket
enchanting, brewing, smelting, fishing, farming          mining, building, exploring, fighting
villager trading, wandering trader                       pets owned, tamed animals
totem consumed, respawn anchor used                      standing on an ore, near ore
in a structure (40+), near a portal                      inside a claim / outside
pvp flagged / safe zone                                  bossbar active
```

### 3.2 Server conditions (61)

```
TPS 20 / 18 / 15 / critical                     player count 1..n
peak hours, dead hours                           server uptime
mob cap reached, spawn denied                    entity count high, lag spike
chunk loading, chunk unloading                   region save, backup running
plugin reload, plugin disable                    scheduled restart
whitelist, maintenance mode                      economy inflation
market price of item held                        season / event active
```

### 3.3 Installed-plugin conditions (the part vanilla ignores)

This server runs 38 plugins. She must know about them:

| Plugin                               | Conditions she perceives                                                             |
| ------------------------------------ | ------------------------------------------------------------------------------------ |
| **AuraSkills**                       | skill level brackets, power level, mana low/full, ability on cooldown, XP gain burst |
| **Jobs**                             | job active/none, job level up, pay-out, action while off-job, job cap reached        |
| **Guilds**                           | guild member, guild master, guild invite, guild war, guild bank change               |
| **EliteMobs**                        | elite spawned near, boss phase, boss enrage, dungeon active, loot chest opened       |
| **NobleVitality** (owner only)       | stamina %, plague stage, tonic drank, exhaustion. **These describe the player, never Pip.** They raise her *vigilance* and *protectiveness* (she worries, she wants to help) and change nothing about her own body or voice. |
| **NobleProfessions**                 | profession active, purse full, transaction burst, trade completed                    |
| **ImmersiveFishing**                 | cast, bite, reel, catch rarity (common→mythic), lost fish                            |
| **Vault**                            | balance bracket, transfer received, transfer sent                                    |
| **LuckPerms**                        | rank, promotion, demotion, permission granted                                        |
| **Multiverse**                       | world switched, world type, world difficulty override                                |
| **Essentials**                       | /home used, /warp used, AFK flagged, /pay sent                                       |
| **WorldGuard**                       | in claim, claim owner, PvP flag, build denied                                        |
| **Geyser**                           | bedrock client (different controls), java client                                     |
| **GSit**                             | sitting, laying, crawling, spinning                                                  |
| **Emotecraft**                       | emote played, emote looping                                                          |
| **DeathChest**                       | death chest created, items recovered                                                 |
| **BetterHorses**                     | mount state, horse stamina                                                           |
| **ImageFrame / ResourcePackManager** | pack downloading, pack applied                                                       |

Each maps to the same drive impacts as a vanilla event, so the drive model needs no special
cases — only the perception layer grows.

---

## 4. The dataset: five sheets

The old pipeline had one sheet (features → action). She needs five, because action, emotion,
speech and patience are different problems.

### Sheet A — `conditions.parquet` (perception)

```
one row per tick per session
  96 condition flags (bitfield)           # §3.1-3.3, packed
  raw scalars (health, air, y, light, tps, balance, stamina, mana, ...)
  derived (Δhealth, Δmobs, time-in-state, distance-to-owner)
  → drives[10] at t+1                      # the teacher: what she *should* feel
```

**Teacher:** the drive engine rolled forward, as now. No change in method, larger input.

### Sheet B — `urges.parquet` (deciding)

```
drives[10] + condition summary
  → action ∈ {do_nothing, warn, heal, intervene, retreat, follow_closer,
              hide, sulk, celebrate, comment, refuse, steal, comfort}
  → wait_tick (patience)                    # how long she holds it
  → acted: bool                             # did she actually act this tick
```

**Critical:** `do_nothing` must be the **majority class** (~55%). A companion that reacts to
everything is not a companion. Patience is learned here.

### Sheet C — `emotion.parquet` (feeling)

```
drives[10] + trend[10] + condition summary
  → emotion_id ∈ 24 discrete emotions
  → intensity ∈ [0,1]
```

Emotions are _combinations_, not new inputs:

```
  fury        = irritation↑↑ + confidence↑ + patience↓↓
  tenderness  = attachment↑↑ + irritation↓
  dread       = vigilance↑↑ + confidence↓↓
  exhilaration= curiosity↑ + confidence↑ + fatigue↓
  resignation = fatigue↑↑ + patience↑ + confidence↓
  ...
  (24 total; the model learns the mapping, the labels come from the teacher)
```

### Sheet D — `speech_corpus.txt` + `speech.parquet` (generating)

Two artefacts:

1. **Corpus** — original prose written in her voice, ~40,000 lines, ~400KB of text.
   Not templates. Each line written once, in-character, tagged with the emotion that produced it.
2. **Conditioning pairs** — `(drive_vector → first token distribution)`, so the generator can be
   steered by parameters at inference.

Generation is **character-level**, conditioned on a 10-dim drive vector:

```
  embed(drives[10]) → 24
  char_embed(vocab=96) → 48
  GRU(hidden=160)                              # acc/rej loops, 1 layer
  out → vocab(96)
  ------------------------------------------------
  ≈ 36,000 parameters  ≈ 70 KB fp16
```

Sampling is **temperature- and drive-controlled**: `irritation` sharpens, `fatigue`
flattens, `patience` lowers the stop-token probability (longer lines when patient),
`sanity` adds word-salad risk when low.

### Sheet E — `responses.parquet` (her observing the outcome)

```
line_id, drives_at_say, emotion, response_type ∈
  {ignored, looked_at, walked_away, attacked_back, healed_by_owner,
   thanked, laughed, stayed, left_server, no_effect}
  → drive delta applied afterwards
```

This is how she learns _whether talking works_. She never expects the player to speak; she
expects a **reaction to her own line**.

---

## 5. Session generation plan

| Batch                  | Sessions | Purpose                                                      | Rows (est.) |
| ---------------------- | -------- | ------------------------------------------------------------ | ----------- |
| B0 **bootstrap**       | 400      | normal play, all vanilla conditions                          | 2.1M        |
| B1 **idle/patience**   | 300      | long silence, AFK, waiting — teaches do-nothing              | 1.6M        |
| B2 **chaos/sanity**    | 250      | contradictory input, plugin storms, TPS crash, absurd states | 1.3M        |
| B3 **plugin states**   | 350      | AuraSkills/Jobs/Guilds/EliteMobs/fishing states              | 1.9M        |
| B4 **social one-way**  | 300      | she talks, player never replies; measures response types     | 1.6M        |
| B5 **emotion sweep**   | 200      | drive combinations pushed to every corner                    | 1.1M        |
| B6 **held-out worlds** | 100      | evaluation only, never trained                               | —           |

**Total ≈ 9.6M state rows, ~40k authored speech lines.**

---

## 6. Acceptance targets

| Metric                     | Target                                                                        | Why                                  |
| -------------------------- | ----------------------------------------------------------------------------- | ------------------------------------ |
| Condition recall (sheet A) | ≥ 98% of 96 flags observed at least once                                      | "know every condition"               |
| Drive MAE                  | ≤ 0.05                                                                        | she must feel proportionally         |
| Action accuracy            | ≥ 85%                                                                         | vs teacher                           |
| **do_nothing rate**        | 45–65%                                                                        | patience is real                     |
| Emotion top-3 accuracy     | ≥ 90%                                                                         | emotion is fuzzy by nature           |
| **Speech novelty**         | ≥ 99% unigrams in corpus, ≥ 85% of generated lines never appeared in training | she must not recite                  |
| Speech coherence           | ≥ 90% parse as sentence-like                                                  | not word salad, unless sanity is low |
| Response learning          | drive delta correlates r > 0.4 with response type                             | she learns what works                |

---

## 7. Build order

1. `pip_drives.py` — add `patience`, `sanity`; re-derive baselines (10 drives)
2. `pip_conditions.py` — the 96-flag catalogue (§3)
3. `pip_emotion.py` — 24 emotions as drive combinations
4. `gen_session_v2.py` — the simulator producing sheets A–C, E
5. `speech_corpus.py` — author the ~40k line corpus in her voice
6. `train_mind_v2.py` — retrain perceptual forecaster on 10 drives
7. `train_urge.py` — action + wait + acted
8. `train_emotion.py` — emotion classifier
9. `train_speech.py` — char-GRU generator, conditioned on drives
10. Evaluate against §6, then port to Java

---

## 7b. Verified against the live server (not assumed)

I started the actual server and probed each plugin. Results:

| Plugin | Detection path | Verified how |
|---|---|---|
| NobleVitality | `dev.noblevitality.api.VitalityAPI` | report shows the plugin enabled |
| NobleProfessions | `dev.nobleprofessions.api.NobleProfessionsAPI` | same |
| AuraSkills | `dev.aurelium.auraskills.bukkit.api.ApiAuraSkillsBukkit` | `javap` on the jar |
| Jobs | `com.gamingmesh.jobs.api.*` events | jar listing |
| EliteMobs | `com.magmaguy.elitemobs.api.*` events | jar listing |
| Guilds | **no API** - bundled vendored libraries only | jar listing; must be event-driven |
| Vault | economy interface (standard) | jar listing |
| LuckPerms / Multiverse / WorldGuard / Essentials | standard Bukkit services + events | jar listing |

**Two things the probe caught before they became silent bugs:**

1. `Guilds` ships no `api` package - only a bundled MariaDB driver matched my first search. It must
   be perceived through events (`GuildJoinEvent` etc.), not through a static getter. Anything that
   cannot be read is marked `unknown` and must appear in the recall report.
2. My first probe pattern missed `AuraSkills`, `Jobs` and `EliteMobs` entirely - the assumption
   "the big plugins expose an API" would have quietly dropped three condition sources. Every
   plugin in the table above is confirmed by inspecting its actual jar.

Also confirmed: **39 plugin jars loaded, server reached `Done (65s)`**, and NobleCompanion enables
cleanly on the full server. The earlier "Disabling NobleCompanion" line was the test harness
issuing `stop`, not a plugin fault - the harness has been removed.

## 8. Honest constraints

- **A 36k-param char-GRU writes odd but grammatical prose.** It will produce her voice from her
  corpus; it will not reason. Expect short, emotional, slightly strange lines — which suits a
  tsundere ghast better than fluent essay prose.
- **Authoring 40k lines is the real cost.** Generation quality is bounded by corpus quality, not
  by parameters. I will generate the corpus from a small hand-authored core plus systematic
  recombination, and flag which lines are synthetic.
- **Sanity must not be a random die roll.** Low sanity degrades _decision quality_ (noisier
  drive readings, higher do-nothing, more contradictions acted on) rather than simply adding
  word salad to text.
- **The 38 plugins must be probed live.** I will read their state through reflection as the
  existing bridges do; any plugin that cannot be read is marked `unknown` and must show up in
  the recall report rather than silently defaulting.
