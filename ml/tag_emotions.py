#!/usr/bin/env python3
"""Tags the corpus with inline emotion markers and folds in the tsundere dataset.

Two jobs:

1. **Emotion tagging** - every line gets a `**emotion**` prefix derived from its drive vector, so
   the model learns to emit the marker itself instead of the runtime guessing.
2. **Tsundere fine-tuning** - 4,360 responses from `beyoru/psychology-tsundere-goo` are added with
   their own emotion inferred from wording. This is the fine-tune that gives her the tsundere
   register: prickly, embarrassed, warm underneath.

The dataset is used for *tone*, not for facts. It contains no Minecraft content, so it is capped at
a modest share of the corpus - enough to colour her voice, not enough to replace her world
knowledge with generic anime dialogue.
"""

from __future__ import annotations

import argparse
import json
import re

import pip_drives as drv
import pip_emotions

# Wording cues, checked in order against a lowercased line.
EMOTION_CUES = [
    ("flustered", ("b-baka", "baka", "w-what", "s-stop", "sh-shut", "h-hmph", "i-i")),
    ("shy", ("don't look", "dont look", "look away", "not that i", "don't read",
             "dont read", "embarrass")),
    ("gleeful", ("great", "wonderful", "perfect", "best day", "yay", "happy")),
    ("proud", ("i told you", "obviously", "you're welcome", "youre welcome", "i knew",
               "admit it", "correct")),
    ("indignant", ("how dare", "unfair", "not my fault", "i did nothing", "rude")),
    ("sulking", ("whatever", "fine then", "hmph", "suit yourself", "not talking")),
    ("annoyed", ("stop", "leave me", "annoying", "again", "don't push", "dont push")),
    ("huffy", ("idiot", "idot", "dummy", "moron", "shut up")),
    ("worried", ("are you okay", "be careful", "watch out", "please", "you're hurt",
                 "youre hurt")),
    ("alarmed", ("danger", "run", "behind you", "get down", "move")),
    ("fearful", ("scared", "afraid", "shaking", "trembling")),
    ("lonely", ("alone", "nobody", "no one", "left me", "you left")),
    ("wistful", ("remember", "used to", "i miss", "back then")),
    ("exhausted", ("tired", "sleep", "enough", "can't anymore", "cant anymore")),
    ("fond", ("i suppose", "i guess", "maybe you're", "maybe youre", "good job")),
]


def infer_emotion(text: str, drives: dict[str, float]) -> str:
    """Chooses an emotion from wording, falling back to the drive state."""
    lower = text.lower()
    for emotion, cues in EMOTION_CUES:
        if any(cue in lower for cue in cues):
            return emotion
    return pip_emotions.choose_emotion(drives)


def clean_response(text: str) -> str:
    """Strips markdown, roleplay asterisks, think blocks and anything not sayable in chat.

    The tsundere dataset puts the character's private reasoning in <think>...</think> blocks and
    the spoken line after it. Only the spoken part belongs in chat - the reasoning is exactly what
    made every sample exceed the length cap and be discarded.
    """
    text = re.sub(r"<\\?/?think>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]{0,30}>", "", text)
    text = re.sub(r"\*[^*]{0,40}\*", "", text)
    text = re.sub(r"\([^)]{0,40}\)", "", text)
    text = text.replace("*", "").replace("#", "")
    text = re.sub(r"\s+", " ", text).strip()
    # Keep the spoken sentence or two, dropping the long introspection that precedes it.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = []
    for sentence in sentences:
        if len(" ".join(kept + [sentence])) > 130:
            break
        kept.append(sentence)
    return " ".join(kept).strip()


def load_tsundere(path: str, limit: int) -> list[dict]:
    try:
        import pandas as pd
    except ImportError:
        return []
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        print(f"  ! tsundere dataset unavailable: {exc}")
        return []

    rows = []
    baseline = [drv.BASELINE[n] for n in drv.DRIVE_NAMES]
    for _, record in frame.iterrows():
        text = clean_response(str(record["response"]))
        if not (10 <= len(text) <= 140):
            continue
        drives = {name: baseline[i] for i, name in enumerate(drv.DRIVE_NAMES)}
        emotion = infer_emotion(text, drives)
        rows.append({"text": pip_emotions.wrap(text, emotion),
                     "drives": baseline, "emotion": emotion, "source": "tsundere"})
        if len(rows) >= limit:
            break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="corpus_ascii.jsonl")
    ap.add_argument("--output", default="corpus_tagged.jsonl")
    ap.add_argument("--tsundere", default="datasets/tsundere.parquet")
    ap.add_argument("--tsundere-share", type=float, default=0.18,
                    help="fraction of the final corpus that comes from the tsundere dataset")
    args = ap.parse_args()

    base: list[dict] = []
    with open(args.input) as f:
        for line in f:
            row = json.loads(line)
            drives = {name: row["drives"][i] for i, name in enumerate(drv.DRIVE_NAMES)}
            emotion = pip_emotions.choose_emotion(drives)
            base.append({"text": pip_emotions.wrap(row["text"], emotion),
                         "drives": row["drives"], "emotion": emotion,
                         "source": row.get("source", "voice")})

    limit = int(len(base) * args.tsundere_share / (1.0 - args.tsundere_share))
    tsundere = load_tsundere(args.tsundere, limit)
    print(f"base lines: {len(base):,} | tsundere lines added: {len(tsundere):,}")

    combined = base + tsundere
    with open(args.output, "w") as out:
        for row in combined:
            out.write(json.dumps(row) + "\n")

    counts: dict[str, int] = {}
    for row in combined:
        counts[row["emotion"]] = counts.get(row["emotion"], 0) + 1
    print(f"wrote {len(combined):,} lines -> {args.output}")
    for name, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {name:11s} {count:6d}")

    sample = [row["text"] for row in tsundere[:5]]
    print("\ntsundere samples:")
    for text in sample:
        print(f"  {text}")


if __name__ == "__main__":
    main()
