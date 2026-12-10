#!/usr/bin/env python3
"""Normalises the corpus to plain ASCII before tokenizer training.

Why this exists: 1,053 of 26,179 corpus lines contained typographic punctuation (’ ” “), emoji,
soft hyphens and dashes, almost all from the go_emotions Reddit source. Byte-level BPE handles any
UTF-8 correctly *in principle*, but the tokenizer then contains multi-byte tokens that the Java
runtime decoded as mojibake (`âĢĻ` for an apostrophe) because the vocabulary file was written as
UTF-8 while read back through a path that assumed one byte per token.

Rather than patch the reader, this removes the problem at the source: Pip is a Minecraft companion
speaking in chat, and she has no use for emoji or curly quotes. Normalising to ASCII makes the
vocabulary single-byte, which makes the mojibake class of bug impossible.
"""

from __future__ import annotations

import argparse
import json
import unicodedata

REPLACEMENTS = {
    "\u2019": "'", "\u2018": "'",      # curly singles
    "\u201c": '"', "\u201d": '"',      # curly doubles
    "\u2013": "-", "\u2014": "-",      # en/em dash
    "\u2026": "...",                   # ellipsis
    "\u00ad": "",                      # soft hyphen
    "\u00a0": " ",                     # non-breaking space
    "\u00d7": "x",                     # multiplication sign
    "\u2022": "-",                     # bullet
}


def normalise(text: str) -> str:
    """Maps typographic punctuation to ASCII and drops anything still non-ASCII."""
    for source, target in REPLACEMENTS.items():
        text = text.replace(source, target)
    # Decompose accented letters, keep the base letter, drop combining marks.
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if ord(ch) < 128 or ch in "'\"")
    # Emoji and symbol blocks are removed entirely rather than replaced: "great 😂" is better as
    # "great" than as "great ?".
    text = "".join(ch if ord(ch) < 128 else "" for ch in text)
    return " ".join(text.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="corpus_fused.jsonl")
    ap.add_argument("--output", default="corpus_ascii.jsonl")
    args = ap.parse_args()

    kept = 0
    dropped = 0
    changed = 0
    with open(args.output, "w") as out:
        for line in open(args.input):
            row = json.loads(line)
            original = row["text"]
            clean = normalise(original)
            if not clean or len(clean) < 8:
                dropped += 1
                continue
            if clean != original:
                changed += 1
            row["text"] = clean
            out.write(json.dumps(row) + "\n")
            kept += 1

    print(f"kept {kept:,} lines ({changed:,} normalised), dropped {dropped:,}")
    remaining = sum(1 for line in open(args.output)
                    if any(ord(c) > 127 for c in json.loads(line)["text"]))
    print(f"non-ASCII lines remaining: {remaining}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
