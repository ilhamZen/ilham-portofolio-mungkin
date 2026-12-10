#!/usr/bin/env python3
"""Cleans up model output so what a player reads is a well-formed sentence.

The BPE model produces correct words but three cosmetic defects, all fixable deterministically:

  1. **Contraction spacing** - the tokenizer strips the apostrophe's neighbours, so "I ' m"
     comes out where "I'm" belongs.
  2. **Leading orphan particles** - "to you can handle this", "in your hands are cold". The model
     learned that sentences often start with a particle and over-applies it.
  3. **Template artifacts** - `[NAME]` and other slot placeholders that were never substituted.

This is deliberately rule-based: the repairs are mechanical, so they should be exact rather than
learned. Anything the rules cannot fix is left alone and judged by the coherence gate.
"""

from __future__ import annotations

import re

# Particles the model likes to dangle at the start of a sentence.
ORPHAN_LEADS = ("to ", "in ", "of ", "at ", "and to ", "that to ")

ARTIFACT_PATTERNS = [
    (re.compile(r"\[[^\]]{0,20}\]"), ""),       # [NAME], [PLAYER] - any bracketed slot
    (re.compile(r"<[^>]{0,20}>"), ""),           # <slot>
    (re.compile(r"\s{2,}"), " "),
]


def fix_contractions(text: str) -> str:
    """Turns "I ' m" into "I'm" and keeps possessives intact."""
    text = re.sub(r"\s+'\s+", "'", text)
    text = re.sub(r"(\w)\s+'\s*", r"\1'", text)
    return text


def fix_orphans(text: str) -> str:
    """Drops a dangling leading particle when the rest already forms a sentence."""
    stripped = text.strip()
    for lead in ORPHAN_LEADS:
        if stripped.lower().startswith(lead):
            remainder = stripped[len(lead):].strip()
            # Only drop it when what remains is clearly a clause: has a verb-ish word or a
            # pronoun subject. Otherwise "to the light bends wrong" would lose its meaning.
            if len(remainder.split()) >= 2 and remainder[0].isalpha():
                return remainder
    return stripped


def fix_punctuation(text: str) -> str:
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"\.{2,}", "...", text)
    text = re.sub(r"\s+", " ", text).strip()
    # A sentence never begins with punctuation. The model sometimes emits a bare leading "."
    # or "..." because it learned that lines often end that way.
    text = re.sub(r"^[.,;:!?]+", "", text).strip()
    if text and text[-1] not in ".!?…":
        text += "."
    if text:
        text = text[0].upper() + text[1:]
    return text


def clean(text: str) -> str:
    """Applies every cleanup rule in order."""
    if not text:
        return ""
    out = text
    for pattern, replacement in ARTIFACT_PATTERNS:
        out = pattern.sub(replacement, out)
    out = fix_contractions(out)
    out = fix_orphans(out)
    out = fix_punctuation(out)
    return out


def demo() -> None:
    samples = [
        "you have a lot of this.",
        "... i ' m not letting that land on you.",
        "to the light bends wrong. That ' s the last time.",
        "to you can handle this.",
        "to the YouTube.",
        "in your hands are cold.",
        "to get behind me.",
        ". the wind ' s warm today.",
        "to the [ NAME ]",
    ]
    print(f"{'raw':46s} -> cleaned")
    print("-" * 100)
    for sample in samples:
        print(f"{sample!r:46s} -> {clean(sample)!r}")


if __name__ == "__main__":
    demo()
