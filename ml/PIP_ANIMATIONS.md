# Pip's Animations

## The constraint that shaped the design

`HappyGhast` exposes **no animation API**. Checking the Paper 26.3 jar:

```
org.bukkit.entity.HappyGhast
  playHurtAnimation(float)      <- inherited, the only "animation" call
  setPose(Pose)
  swingMainHand() / swingOffHand()
```

There is no limb rig, no tail, no mouth. The usual plugin answer is a particle burst every tick,
which looks exactly like a particle burst every tick — not like a creature.

So the rig is built from what the server *can* animate precisely.

## Two techniques, both native

### 1. Display entities as body parts

`ItemDisplay` and `BlockDisplay` accept a full `Transformation` (offset, rotation, scale) with an
**interpolation duration**. The server sends a keyframe; the **client** tweens between them. That
means smooth motion for a handful of updates per second, instead of 20 packets per second.

Pip's rig:

| Part | Entity | Placement |
|---|---|---|
| 4 glow sacs | `ItemDisplay` (glowstone) | along the underside |
| tail | `BlockDisplay` (sea lantern) | trailing behind, swings |

Every part is invulnerable, silent, non-persistent, non-colliding, and removed with her.

### 2. Vanilla pose calls

`playHurtAnimation(angle)` for flinches, `setPose` for the body smear of a dive or recoil.

## Twelve clips, chosen by her drives

The clip is **derived from drive state**, not from a scheduler. That is the whole point: her body
must agree with her voice, so a frightened Pip shivers while saying something frightened.

| Clip | Chosen when | Reads as |
|---|---|---|
| `FLINCH` | hit just landed | pain, recoil |
| `SHIVER` | vigilance ≥ 0.85 | terror |
| `SAG_EXHAUSTED` | fatigue ≥ 0.85 | collapse |
| `RIP_FLARE` | protectiveness ≥ 0.85 | guards, bristles |
| `PUFF_UP` | irritation ≥ 0.85 | indignation |
| `SNEAK_LOW` | confidence ≤ 0.15 | cowed, hiding |
| `SPIN_JOY` | attachment ≥ 0.85, curiosity ≥ 0.6 | delight |
| `IDLE_DROOP` | fatigue ≥ 0.6 | tired, sulking |
| `IDLE_ALERT` | vigilance ≥ 0.6 | on watch |
| `IDLE_BREATHE` | otherwise | alive, resting |
| `DIVE_FORWARD` | lunging | commitment |
| `RECOIL_BACK` | retreating | fear |

**Speed and amplitude also come from drives**: `speed = 1 + (vigilance − 0.25) × 1.2 − fatigue × 0.6`.
A terrified Pip shivers fast; an exhausted one sags slowly. The same clip is a different
performance at a different drive level.

## Keyframing

Each clip is 2–4 keys of `(x, y, z, pitch, yaw, roll, scale)` interpolated linearly between
frames. Examples:

```
SHIVER        4-frame loop, ±0.04 blocks, ±4° jitter     (high frequency, tiny amplitude)
SPIN_JOY      24-frame, full 360° yaw, +0.40 lift        (celebration)
SAG_EXHAUSTED 70-frame loop, −0.55 down, 18° forward     (slow, heavy)
PUFF_UP       18-frame: scale 1.0 → 1.18 → 1.24 → 1.02   (inflate, hold, deflate)
```

## Cost

- 5 display entities per companion, spawned once
- ~4–8 transform updates/second while moving, **0 at rest** (client interpolates)
- Partners: `FreeMinecraftModels` and `InteractionVisualizer` are already installed on this server
  and could drive full custom models later; the rig deliberately uses only vanilla entities so it
  works with or without them.

## Verified

- Compiles against the real Paper API (77 classes, zero errors)
- Deployed: `PipAnimation.class`, `PipRig.class` + 6 inner classes confirmed in the shipped jar
- All 12 clip names present in the compiled bytecode
- Server boots with the build: `NobleCompanion enabled. Pip is ready`
- `/pip why` reports the current clip, e.g. `Animation: shiver x1.42`

## TODO

- Playtest the rig in-game and tune amplitudes (they are guesses until seen)
- Add a talking animation driven by the speech generator
- Colour-shift the sacs by emotion via `setGlowColorOverride`
