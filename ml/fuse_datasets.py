#!/usr/bin/env python3
"""Fuses every dataset into one training corpus for Pip.

Sources
-------
  corpus.jsonl                     her own voice (authored, drive-conditioned)
  knowledge/knowledge_facts.jsonl  Minecraft facts generated from game data
  knowledge/wiki/*.txt             Minecraft wiki prose (sentences extracted)
  datasets/go_emotions.parquet     43,410 emotional sentences with 28 emotion labels
  pip_self.py                      first-person self-description (generated, not scraped)

Why fusion rather than more fine-tuning
---------------------------------------
Her model is ~12k parameters. A 43k-row emotional dataset cannot be absorbed as raw text: it
would swamp her own voice and she would start sounding like Reddit. So each source is used for
what it can actually teach at this scale:

  * self-description  -> teaches first-person reference ("I am...", "my owner...")
  * Minecraft facts   -> teaches her world vocabulary, the nouns she must get right
  * emotions          -> teaches emotional shading, sampled to a controlled ratio
  * her own voice     -> keeps her sounding like herself; weighted highest

The output keeps a `source` tag on every line so the training mix is auditable and so memorisation
can be measured per-source.
"""

from __future__ import annotations

import glob
import json
import os
import random
import re

EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]

# Emotion -> drive vector. The mapping is what lets an emotional sentence inform her drives
# rather than being decorative text.
EMOTION_DRIVES = {
    "admiration":   {"confidence": 0.75, "attachment": 0.65},
    "amusement":    {"curiosity": 0.7, "attachment": 0.6},
    "anger":        {"irritation": 0.9, "confidence": 0.6},
    "annoyance":    {"irritation": 0.7, "patience": 0.35},
    "approval":     {"confidence": 0.65, "attachment": 0.6},
    "caring":       {"protectiveness": 0.85, "attachment": 0.8},
    "confusion":    {"curiosity": 0.6, "sanity": 0.45},
    "curiosity":    {"curiosity": 0.9},
    "desire":       {"attention_hunger": 0.8},
    "disappointment": {"confidence": 0.3, "attachment": 0.4},
    "disapproval":  {"irritation": 0.65},
    "disgust":      {"irritation": 0.75},
    "embarrassment": {"confidence": 0.25, "attachment": 0.55},
    "excitement":   {"curiosity": 0.85, "confidence": 0.7},
    "fear":         {"vigilance": 0.95, "confidence": 0.2},
    "gratitude":    {"attachment": 0.85, "confidence": 0.65},
    "grief":        {"attachment": 0.7, "sanity": 0.4},
    "joy":          {"curiosity": 0.7, "attachment": 0.8},
    "love":         {"attachment": 0.95},
    "nervousness":  {"vigilance": 0.7, "confidence": 0.3},
    "optimism":     {"confidence": 0.75, "curiosity": 0.6},
    "pride":        {"confidence": 0.9},
    "realization":  {"sanity": 0.7, "curiosity": 0.6},
    "relief":       {"vigilance": 0.2, "attachment": 0.6},
    "remorse":      {"confidence": 0.3, "attachment": 0.6},
    "sadness":      {"attachment": 0.5, "sanity": 0.5, "fatigue": 0.6},
    "surprise":     {"curiosity": 0.8, "vigilance": 0.6},
    "neutral":      {},
}


def drives_from_emotion(label: str) -> list[float]:
    import pip_drives as drv
    base = [drv.BASELINE[name] for name in drv.DRIVE_NAMES]
    for name, value in EMOTION_DRIVES.get(label, {}).items():
        if name in drv.DRIVE_NAMES:
            base[drv.DRIVE_NAMES.index(name)] = value
    return base


def sentences_from(text: str) -> list[str]:
    """Splits wiki prose into usable sentences."""
    text = re.sub(r"\s+", " ", text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for sentence in parts:
        sentence = sentence.strip()
        if not (15 <= len(sentence) <= 120):
            continue
        if sentence.count("(") > 2 or "|" in sentence or "{" in sentence:
            continue
        out.append(sentence)
    return out


def load_voice(path: str, limit: int) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            rows.append({"text": row["text"], "drives": row["drives"], "source": "voice"})
            if len(rows) >= limit:
                break
    return rows


def load_facts(path: str) -> list[dict]:
    import pip_drives as drv
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            fact = json.loads(line)["text"]
            rows.append({"text": fact,
                         "drives": [drv.BASELINE[n] for n in drv.DRIVE_NAMES],
                         "source": "knowledge"})
    return rows


def load_wiki(folder: str, per_doc: int = 120) -> list[dict]:
    import pip_drives as drv
    rows = []
    for path in glob.glob(os.path.join(folder, "*.txt")):
        with open(path) as f:
            for sentence in sentences_from(f.read())[:per_doc]:
                rows.append({"text": sentence,
                             "drives": [drv.BASELINE[n] for n in drv.DRIVE_NAMES],
                             "source": "wiki"})
    return rows


def load_self_description() -> list[dict]:
    import pip_self
    import pip_drives as drv
    rows = []
    # Several situations, so the self-model is not one fixed paragraph.
    setups = [
        dict(),                                                     # calm, healthy
        dict(y_level=-42, underground=True, light=2, mobs_nearby=3,
             mobs_targeting=1, owner_health=0.22, plague_stage=2, stamina=0.15),
        dict(is_night=True, storming=True, mobs_nearby=1, owner_health=0.6),
        dict(y_level=120, biome="mountains", hours_with_owner=0.3),
    ]
    for setup in setups:
        model = pip_self.SelfModel()
        for key, value in setup.items():
            setattr(model.situation, key, value)
        for line in model.describe():
            rows.append({"text": line,
                         "drives": [drv.BASELINE[n] for n in drv.DRIVE_NAMES],
                         "source": "self"})
    return rows


def load_emotions(path: str, per_label: int = 400) -> list[dict]:
    try:
        import pandas as pd
    except ImportError:
        print("  ! pandas/pyarrow missing; skipping emotions")
        return []
    if not os.path.exists(path):
        return []
    frame = pd.read_parquet(path)
    by_label: dict[str, list[str]] = {}
    for _, row in frame.iterrows():
        labels = row["labels"]
        if hasattr(labels, "tolist"):
            labels = labels.tolist()
        if not labels:
            continue
        name = EMOTION_LABELS[int(labels[0])]
        if len(by_label.get(name, [])) >= per_label:
            continue
        text = str(row["text"]).strip()
        if 10 <= len(text) <= 120:
            by_label.setdefault(name, []).append(text)

    rows = []
    for label, texts in by_label.items():
        for text in texts:
            rows.append({"text": text, "drives": drives_from_emotion(label),
                         "emotion": label, "source": "emotion"})
    return rows


def main() -> None:
    rng = random.Random(5)
    print("fusing datasets ...")

    voice = load_voice("corpus.jsonl", limit=9000)
    facts = load_facts("knowledge/knowledge_facts.jsonl")
    wiki = load_wiki("knowledge/wiki")
    self_desc = load_self_description()
    emotions = load_emotions("datasets/go_emotions.parquet", per_label=250)

    # Weighting: her own voice dominates so she still sounds like her. Knowledge gives her the
    # nouns; emotion gives shading; self-description anchors first person.
    combined = []
    combined += voice * 2
    combined += facts
    combined += wiki[:1500]
    combined += self_desc * 6
    combined += emotions
    rng.shuffle(combined)

    with open("corpus_fused.jsonl", "w") as f:
        for row in combined:
            f.write(json.dumps(row) + "\n")

    counts: dict[str, int] = {}
    for row in combined:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    print(f"\nwrote {len(combined):,} lines -> corpus_fused.jsonl")
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {name:10s} {n:6d} ({n / len(combined) * 100:.1f}%)")

    unique = len({row["text"] for row in combined})
    print(f"  distinct texts: {unique:,}")


if __name__ == "__main__":
    main()
