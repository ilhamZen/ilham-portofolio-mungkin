#!/usr/bin/env python3
"""Expands the condition corpus to feed a ~60M-parameter model.

A 60M model memorises a 23k-row corpus instantly and the novelty gate would only measure
recall. This script grows the training set with every short, real sentence available - the
28-label GoEmotions set, the full dair set, more empathetic turns, and more Minecraft wiki
prose - each mapped to a drive vector so every row still teaches "condition/emotion -> drives
-> words".

Output: corpus_talk.jsonl, every line <= 48 chars (the decoder window).
"""

from __future__ import annotations

import json
import os
import random
import re

import pandas as pd

import pip_drives as drv
from fuse_datasets import EMOTION_DRIVES, drives_from_emotion, sentences_from
from build_condition_corpus import (_short, signature_vector, _base, _register_for_drives,
                                    _WORLD_SIG)

OUT = "corpus_talk.jsonl"
LIMIT = 48

# Standard GoEmotions label ids -> names (matches EMOTION_DRIVES keys).
GO_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]


def load_go_emotions(path: str, per_label: int = 1100) -> list[dict]:
    if not os.path.exists(path):
        return []
    df = pd.read_parquet(path)
    by_label: dict[str, list[str]] = {lab: [] for lab in GO_LABELS}
    for _, row in df.iterrows():
        labels = row["labels"]
        if labels is None or len(labels) == 0:
            continue
        lab = GO_LABELS[int(labels[0])]
        text = _short(row["text"])
        if text:
            by_label[lab].append(text)
    rows = []
    for lab, texts in by_label.items():
        drives = drives_from_emotion(lab)
        reg = _register_for_drives(drives)
        for text in texts[:per_label]:
            rows.append({"text": text, "drives": drives, "source": "go_emotion",
                         "register": reg})
    return rows


def load_dair_full(path: str, per_label: int = 1200) -> list[dict]:
    from build_condition_corpus import DAIR_LABELS
    if not os.path.exists(path):
        return []
    by_label: dict[str, list[str]] = {lab: [] for lab in DAIR_LABELS}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            lab = DAIR_LABELS[int(r.get("label", 0))]
            text = _short(r["text"])
            if text:
                by_label[lab].append(text)
    rows = []
    for lab, texts in by_label.items():
        drives = drives_from_emotion(lab)
        reg = _register_for_drives(drives)
        for text in texts[:per_label]:
            rows.append({"text": text, "drives": drives, "source": "emotion",
                         "register": reg})
    return rows


def load_empathetic_more(path: str, limit: int = 6000) -> list[dict]:
    from build_condition_corpus import _EMPATHY_ALIASES
    if not os.path.exists(path):
        return []
    rng = random.Random(77)
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            sub = (r.get("subsplit") or "neutral").lower()
            lab = _EMPATHY_ALIASES.get(sub, sub if sub in EMOTION_DRIVES else "neutral")
            drives = drives_from_emotion(lab)
            reg = _register_for_drives(drives)
            for ref in r.get("references", [])[:1]:
                for turn in ref.split("\n"):
                    turn = turn.strip()
                    if not turn:
                        continue
                    if ":" in turn:
                        turn = turn.split(":", 1)[1].strip()
                    turn = _short(turn)
                    if turn and rng.random() < 0.6:
                        rows.append({"text": turn, "drives": drives, "source": "empathy",
                                     "register": reg})
                        if len(rows) >= limit:
                            return rows
    return rows


def load_webtext_more(path: str, limit: int = 12000) -> list[dict]:
    if not os.path.exists(path):
        return []
    rng = random.Random(91)
    rows = []
    with open(path) as f:
        for line in f:
            raw = json.loads(line).get("text", "")
            if raw.startswith("[SOURCE") or raw.startswith("=") or not raw.strip():
                continue
            for sentence in sentences_from(raw):
                text = _short(sentence)
                if text and rng.random() < 0.5:
                    rows.append({"text": text,
                                 "drives": signature_vector(_WORLD_SIG, rng),
                                 "source": "world"})
                    if len(rows) >= limit:
                        return rows
    return rows


def main() -> None:
    rows: list[dict] = []
    # keep everything already built
    with open("corpus_jepa.jsonl") as f:
        for line in f:
            rows.append(json.loads(line))
    print(f"base corpus_jepa : {len(rows)}")

    go = load_go_emotions("datasets/go_emotions.parquet", per_label=1100)
    print(f"  go_emotions    : {len(go)}"); rows += go

    dair = load_dair_full("datasets/downloaded/emotion_dair.jsonl", per_label=1200)
    print(f"  dair full      : {len(dair)}"); rows += dair

    emp = load_empathetic_more("datasets/downloaded/empathetic_dialogues.jsonl", limit=6000)
    print(f"  empathetic     : {len(emp)}"); rows += emp

    wt = load_webtext_more("datasets/downloaded/mc_webtext2.jsonl", limit=12000)
    print(f"  webtext prose  : {len(wt)}"); rows += wt

    rng = random.Random(5)
    rng.shuffle(rows)
    kept = [r for r in rows if len(r["text"]) <= LIMIT]

    by_src: dict[str, int] = {}
    for r in kept:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    with open(OUT, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nwrote {OUT}: {len(kept)} rows")
    for s, n in sorted(by_src.items(), key=lambda kv: -kv[1]):
        print(f"    {s:12s} {n}")


if __name__ == "__main__":
    main()
