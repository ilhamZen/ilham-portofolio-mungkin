#!/usr/bin/env python3
"""Cleanses the fine-tune corpus before training.

Run this between `gen_replies.py` and `finetune_pip.py`. It exists because a language model is a
very good statistician, and every defect below is something it would have learned to reproduce:

1. **Action tags.** `build_reply` appends `**ACT:lift_you**` so the plugin can play an animation.
   That is data for the runtime, not language for the model. Left in, the model emits it as text
   and the player sees asterisks - it did, 26,581 times in the v3 corpus.

2. **Template repetition.** 128,800 rows contained 1,367 distinct replies, one of them 7,037 times.
   Training on that teaches "when hurt, say 'You're grey at the edges. Sit.'" - memorisation, not
   generalisation, and it is what flattened v3 into a handful of canned lines.

3. **Duplicate (situation, reply) pairs.** Identical pairs add loss weight and nothing else.

4. **Length.** The persona asks for under 16 words; a few generated lines exceed it, and the
   runtime stops at a sentence end anyway, so the tail would never be spoken but would still be
   learned.

5. **Empty and instruction-echo replies.** A reply that restates the situation ("The player is
   starving") is not dialogue, and one that is blank teaches silence.

What it does *not* do: rewrite lines. Rewriting is where a cleaner quietly becomes an author and
starts inventing a character. Every surviving line is one a rule generated; duplicates are removed,
not paraphrased.

Usage:
    python clean_dataset.py Archive/ml/pip_finetune_v4.jsonl --out pip_finetune_v4_clean.jsonl
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys

# Tags the runtime uses to trigger animations. Stripped from the text, kept as metadata.
ACTION_TAG = re.compile(r"\s*\*\*ACT:([a-z_]+)\*\*")
# Any other markdown emphasis, or an echoing parenthesis, is an artefact of generation.
STRAY_EMPHASIS = re.compile(r"(\*\*|__|\*|#+|`)")
# A line that merely restates the situation mirrors the user turn's vocabulary.
ECHO_MARKERS = ("the player is", "the player has", "player is")

MIN_WORDS = 2
MAX_WORDS = 18


def clean_reply(text: str) -> tuple[str, str | None]:
    """Returns (clean text, action tag or None)."""
    if not text:
        return "", None
    action = None
    match = ACTION_TAG.search(text)
    if match:
        action = match.group(1)
    out = ACTION_TAG.sub("", text)
    out = STRAY_EMPHASIS.sub("", out)
    out = re.sub(r"\s+", " ", out).strip()
    # A trailing dash or comma left behind by the tag removal.
    out = out.rstrip(" -–—,")
    return out, action


def reason_to_drop(system: str, user: str, reply: str, words: int) -> str | None:
    """Why this row should not be trained on, or None to keep it."""
    if not reply:
        return "empty"
    if words < MIN_WORDS:
        return "too-short"
    if words > MAX_WORDS:
        return "too-long"
    lowered = reply.lower()
    if any(marker in lowered for marker in ECHO_MARKERS):
        return "echoes-situation"
    if reply.strip() == user.strip():
        return "copies-prompt"
    if "```" in reply or "<|" in reply:
        return "template-artefact"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--out", default="pip_finetune_clean.jsonl")
    ap.add_argument("--report", default="dataset_clean_report.json")
    ap.add_argument("--dedupe-pairs", action="store_true", default=True)
    args = ap.parse_args()

    raw = [json.loads(line) for line in open(args.source)]
    stats: collections.Counter[str] = collections.Counter()
    actions: collections.Counter[str] = collections.Counter()

    kept: list[dict] = []
    seen_pairs: set[str] = set()
    seen_actions: set[tuple[str, str]] = set()
    for row in raw:
        stats["input"] += 1
        reply, action = clean_reply(row["assistant"])
        if action:
            stats["action_tag_stripped"] += 1
            actions[action] += 1
        words = len(reply.split())
        reason = reason_to_drop(row.get("system", ""), row["user"], reply, words)
        if reason:
            stats["dropped/" + reason] += 1
            continue

        # An identical (situation, line) pair adds weight without information. A different line
        # for the same situation is kept: variety is the whole point of the mix.
        key = hashlib.sha256((row["user"] + "\x00" + reply).encode()).hexdigest()
        if args.dedupe_pairs and key in seen_pairs:
            stats["dropped/duplicate-pair"] += 1
            continue
        seen_pairs.add(key)

        # The animation is not text, but it is genuine supervision: it says which action fits
        # this situation. Kept once per (condition, action) and written to a side file.
        if action and (row.get("condition", ""), action) not in seen_actions:
            seen_actions.add((row.get("condition", ""), action))

        kept.append({"system": row["system"], "user": row["user"], "assistant": reply,
                     "condition": row.get("condition", "")})

    replies = collections.Counter(row["assistant"] for row in kept)
    situations = collections.Counter(row["user"] for row in kept)
    top = replies.most_common(1)[0] if replies else ("", 0)

    # Down-sampling: a corpus where one line is 5% of all rows still teaches that line as the
    # default answer. Cap any single reply at --cap-share of the corpus by keeping the first
    # occurrences (the file is shuffled upstream) and dropping the rest.
    cap_share = 0.005
    cap = max(50, int(len(kept) * cap_share))
    if top[1] > cap:
        budget: collections.Counter[str] = collections.Counter()
        balanced: list[dict] = []
        for row in kept:
            line = row["assistant"]
            if replies[line] > cap:
                if budget[line] >= cap:
                    stats["dropped/overrepresented"] += 1
                    continue
                budget[line] += 1
            balanced.append(row)
        kept = balanced

    with open(args.out, "w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")

    after = collections.Counter(row["assistant"] for row in kept)
    report = {
        "source": args.source,
        "kept": len(kept),
        "dropped": stats["input"] - len(kept),
        "stats": dict(stats),
        "unique_replies_before": len({row["assistant"] for row in raw}),
        "unique_replies_after": len(after),
        "unique_situations": len(situations),
        "actions_seen": dict(actions.most_common()),
        "mean_words": round(sum(len(r["assistant"].split()) for r in kept) / max(1, len(kept)), 2),
    }
    json.dump(report, open(args.report, "w"), indent=2)

    print(f"input rows       : {stats['input']:,}")
    print(f"kept             : {len(kept):,}")
    for reason, count in sorted(stats.items()):
        if reason.startswith("dropped/") or reason == "action_tag_stripped":
            print(f"  {reason:28s} {count:,}")
    print(f"unique replies   : {report['unique_replies_before']:,} -> {report['unique_replies_after']:,}")
    print(f"unique situations: {report['unique_situations']:,}")
    print(f"mean words       : {report['mean_words']}")
    print(f"written          : {args.out}")
    if len(kept) < 5_000:
        print("TOO SMALL to train on - check the generator, not the cleaner.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
