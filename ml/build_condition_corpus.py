#!/usr/bin/env python3
"""Builds Pip's condition-tagged speech corpus for JEPA training.

The whole point is the bridge the runtime uses:

    live condition -> drive signature -> decoder says something about THAT condition

so the corpus must contain, for every condition, real lines tagged with drive vectors drawn
from that condition's signature. When the server later reports "deep_dark + low food", the same
signature is reconstructed and the decoder produces a line about the deep dark - not a random
mood sentence.

Four sources, each tagged with `source` so the mix stays auditable:

    condition  hand-written lines per condition (65 conditions) x drive variations
    emotion    dair/emotion + empathetic_dialogues mapped to drive vectors via EMOTION_DRIVES
    knowledge  templated Minecraft facts (baseline drives)
    world      short Minecraft scene/commentary sentences (curious, bright)

Every text is <= 48 characters, because the JEPA decoder window is MAX_LEN=48. Longer text is
silently truncated at training time and she would never finish a thought, so the builder
enforces the limit rather than letting training hide the bug.
"""

from __future__ import annotations

import glob
import json
import os
import random
import re

import pip_drives as drv
import pip_conditions as cond
from fuse_datasets import EMOTION_DRIVES, drives_from_emotion, sentences_from

OUT = "corpus_jepa.jsonl"
NOISE = 0.06          # drive-vector jitter so a condition spans a range, not a single point


def _drive_names() -> list[str]:
    return list(drv.DRIVE_NAMES)


def _idx(name: str) -> int:
    return drv.DRIVE_NAMES.index(name)


def _clip(v: float) -> float:
    return max(0.03, min(0.98, v))


def _base() -> list[float]:
    return [drv.BASELINE[n] for n in drv.DRIVE_NAMES]


def signature_vector(signature: dict[str, float], rng: random.Random,
                    noise: float = NOISE) -> list[float]:
    """Baseline drives pushed toward a condition's signature, with jitter."""
    vec = _base()
    for name, bias in signature.items():
        if name in drv.DRIVE_NAMES:
            vec[_idx(name)] = _clip(0.5 + bias)
    for i in range(len(vec)):
        vec[i] = _clip(vec[i] + rng.gauss(0.0, noise))
    return vec


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _short(text: str, limit: int = 48) -> str | None:
    text = _clean(text)
    if not (2 <= len(text) <= limit):
        return None
    if any(ch in text for ch in "|{}<>[]"):
        return None
    return text


# --------------------------------------------------------------------------------------
# condition rows
# --------------------------------------------------------------------------------------
def load_conditions(repeats: int = 7) -> list[dict]:
    """Each condition line is emitted `repeats` times with different drive vectors.

    Repetition across drive states is deliberate: it teaches the model that a *meaning* maps to
    a *region* of drive space rather than one exact string, which is what lets her recombine
    into new words at sampling time instead of echoing memorised lines.
    """
    rng = random.Random(11)
    rows: list[dict] = []
    for key, c in cond.all_conditions().items():
        for r in range(repeats):
            vec = signature_vector(c.signature, rng)
            for line in c.lines:
                rows.append({"text": line, "drives": vec, "source": "condition",
                             "condition": key, "register": c.register})
    return rows


# --------------------------------------------------------------------------------------
# emotion rows (dair 6-class + empathetic dialogues)
# --------------------------------------------------------------------------------------
DAIR_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def load_dair(path: str, per_label: int = 350) -> list[dict]:
    if not os.path.exists(path):
        return []
    by_label: dict[str, list[str]] = {lab: [] for lab in DAIR_LABELS}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            lab = row.get("label_text") or DAIR_LABELS[int(row.get("label", 0))]
            if lab in by_label:
                text = _short(row["text"])
                if text:
                    by_label[lab].append(text)
    rows = []
    for lab, texts in by_label.items():
        drives = drives_from_emotion(lab)
        for text in texts[:per_label]:
            rows.append({"text": text, "drives": drives, "source": "emotion",
                         "register": _register_for_drives(drives)})
    return rows


# Map an unknown empathetic subsplit word onto the nearest known emotion.
_EMPATHY_ALIASES = {
    "lonely": "sadness", "sad": "sadness", "grieving": "sadness", "guilty": "sadness",
    "afraid": "fear", "terrified": "fear", "anxious": "fear", "nervous": "fear",
    "angry": "anger", "annoyed": "anger", "furious": "anger", "jealous": "anger",
    "happy": "joy", "joyful": "joy", "excited": "joy", "content": "joy", "impressed": "joy",
    "trusting": "love", "grateful": "love", "caring": "love", "faithful": "love",
    "surprised": "surprise", "amazed": "surprise", "curious": "surprise",
    "embarrassed": "sadness", "disappointed": "sadness", "lonely": "sadness",
    "confused": "surprise", "nostalgic": "love", "prepared": "joy", "proud": "joy",
    "hopeful": "joy", "excited": "joy", "sentimental": "love", "apprehensive": "fear",
}


def load_empathetic(path: str, limit: int = 2200) -> list[dict]:
    if not os.path.exists(path):
        return []
    rng = random.Random(23)
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            sub = (row.get("subsplit") or "neutral").lower()
            lab = _EMPATHY_ALIASES.get(sub, sub if sub in EMOTION_DRIVES else "neutral")
            drives = drives_from_emotion(lab)
            for ref in row.get("references", [])[:1]:
                # take the empathetic reply (after the last speaker turn) as something she says
                turns = [t.strip() for t in ref.split("\n") if t.strip()]
                for turn in turns:
                    if ":" in turn:
                        turn = turn.split(":", 1)[1].strip()
                    turn = _short(turn)
                    if turn and rng.random() < 0.5:
                        rows.append({"text": turn, "drives": drives, "source": "empathy",
                                     "register": _register_for_drives(drives)})
                        if len(rows) >= limit:
                            return rows
    return rows


def _register_for_drives(drives: list[float]) -> str:
    """Picks the register whose target drives are nearest the vector (mirrors pip_voice)."""
    best, best_d = "warm", 1e9
    for name, targets in _REGISTER_DRIVE_TARGETS.items():
        d = 0.0
        for drive, target in targets.items():
            if drive in drv.DRIVE_NAMES:
                d += (drives[_idx(drive)] - target) ** 2
        if d < best_d:
            best, best_d = name, d
    return best


# register -> the drive levels that define it (subset, mirrors pip_voice REGISTERS)
_REGISTER_DRIVE_TARGETS = {
    "warm":   {"attachment": 0.7, "attention_hunger": 0.4},
    "cold":   {"irritation": 0.7, "patience": 0.35},
    "afraid": {"vigilance": 0.8, "confidence": 0.25},
    "hollow": {"fatigue": 0.6, "attention_hunger": 0.6},
    "proud":  {"confidence": 0.85, "attachment": 0.55},
    "sad":    {"sanity": 0.45, "fatigue": 0.6, "attachment": 0.5},
    "urgent": {"protectiveness": 0.85, "vigilance": 0.8},
    "bright": {"curiosity": 0.8, "confidence": 0.7},
}


# --------------------------------------------------------------------------------------
# knowledge + world commentary
# --------------------------------------------------------------------------------------
def load_knowledge(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            text = _short(json.loads(line)["text"])
            if text:
                rows.append({"text": text, "drives": _base(), "source": "knowledge"})
    return rows


_WORLD_SIG = {"curiosity": 0.30, "confidence": 0.10, "attachment": 0.05}


def load_world_commentary(paths: list[str], limit: int = 1600) -> list[dict]:
    """Short Minecraft scene/caption sentences she can remark on."""
    rng = random.Random(31)
    rows: list[dict] = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                raw = json.loads(line).get("text", "")
                # strip the [SOURCE ...] header lines in webtext dumps
                if raw.startswith("[SOURCE") or raw.startswith("=") or not raw.strip():
                    continue
                for sentence in sentences_from(raw):
                    text = _short(sentence)
                    if text and rng.random() < 0.35:
                        rows.append({"text": text,
                                     "drives": signature_vector(_WORLD_SIG, rng),
                                     "source": "world"})
                        if len(rows) >= limit:
                            return rows
    return rows


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main() -> None:
    print("building condition-tagged corpus ...")
    rows: list[dict] = []

    cond_rows = load_conditions(repeats=7)
    print(f"  condition rows : {len(cond_rows)}")
    rows += cond_rows

    dair = load_dair("datasets/downloaded/emotion_dair.jsonl", per_label=350)
    print(f"  emotion (dair) : {len(dair)}")
    rows += dair

    empathy = load_empathetic("datasets/downloaded/empathetic_dialogues.jsonl", limit=2200)
    print(f"  empathetic     : {len(empathy)}")
    rows += empathy

    knowledge = load_knowledge("knowledge/knowledge_facts.jsonl")
    print(f"  knowledge      : {len(knowledge)}")
    rows += knowledge

    world = load_world_commentary(
        ["datasets/downloaded/mc_gameplay_captions.jsonl",
         "datasets/downloaded/mc_webtext2.jsonl"], limit=1600)
    print(f"  world          : {len(world)}")
    rows += world

    # keep her existing voice so the fusion does not forget how she already talks
    voice = []
    if os.path.exists("corpus_fused.jsonl"):
        with open("corpus_fused.jsonl") as f:
            for line in f:
                r = json.loads(line)
                text = _short(r["text"])
                if text and r.get("source") in (None, "voice", "self"):
                    voice.append({"text": text, "drives": r["drives"],
                                  "source": r.get("source", "voice")})
        print(f"  her voice      : {len(voice)} (from corpus_fused)")
        rows += voice

    rng = random.Random(5)
    rng.shuffle(rows)

    # final length gate
    kept = [r for r in rows if len(r["text"]) <= 48]
    dropped = len(rows) - len(kept)

    by_source: dict[str, int] = {}
    for r in kept:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1

    with open(OUT, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nwrote {OUT}: {len(kept)} rows (dropped {dropped} over 48 chars)")
    for src, n in sorted(by_source.items(), key=lambda kv: -kv[1]):
        print(f"    {src:12s} {n}")


if __name__ == "__main__":
    main()
