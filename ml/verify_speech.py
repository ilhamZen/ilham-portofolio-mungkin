#!/usr/bin/env python3
"""Verifies that Pip speaks words and sentences she was never taught.

This is the acceptance test for the whole phase. It asks three questions:

  1. Does she produce text that is not in the corpus, verbatim?
  2. Does she produce *words* that are not in her vocabulary?
  3. Do those novel words come from her own phonotactics (plausible for her letter
     distribution), or are they random noise?

Question 3 is the one that separates generalisation from corruption. A model that emits
"xqzwp" has not learned to speak; a model that emits "wollo", "kerm" and "rood" from
"I'll rood." has learned how her words are built.
"""

from __future__ import annotations

import json
import random
import re

import numpy as np

import pip_decoder as D
import pip_jepa as J


def words_of(text: str) -> set[str]:
    cleaned = "".join(c if c.isalpha() or c == "'" else " " for c in text.lower())
    return {w for w in cleaned.split() if w}


def letter_distribution(words: set[str]) -> dict[str, float]:
    """Unigram letter frequencies. Used to judge whether a novel word looks like her language."""
    counts: dict[str, int] = {}
    total = 0
    for word in words:
        for ch in word:
            counts[ch] = counts.get(ch, 0) + 1
            total += 1
    return {ch: n / total for ch, n in counts.items()} if total else {}


def plausibility(word: str, distribution: dict[str, float]) -> float:
    """Mean log-probability of the word's letters under her own distribution.

    Higher is more plausible. Random keyboard mashing scores very low; a new word built from her
    own sound inventory scores close to real words.
    """
    if not word:
        return -99.0
    total = 0.0
    for ch in word:
        total += np.log(max(1e-6, distribution.get(ch, 1e-6)))
    return float(total / len(word))


def main() -> None:
    items = J.load_corpus("corpus_fused.jsonl")
    corpus_text = {json.loads(line)["text"] for line in open("corpus_fused.jsonl")}
    corpus_word_set: set[str] = set()
    for text in corpus_text:
        corpus_word_set |= words_of(text)

    print(f"corpus: {len(corpus_text)} lines, {len(corpus_word_set)} distinct words")

    print("\ntraining encoder ...")
    jepa = J.PipJEPA(seed=1)
    J.train(jepa, items, epochs=2, lr=3e-4, verbose=False)
    raw = np.stack([jepa.encode(t, d)[0] for t, d in items])
    mean = raw.mean(axis=0, keepdims=True)
    std = np.sqrt(raw.var(axis=0, keepdims=True) + 1e-5)

    def latent_fn(ids, drives):
        z, _ = jepa.encode(ids, drives)
        return ((z - mean.reshape(-1)) / std.reshape(-1)).astype(np.float32)

    print("training decoder ...")
    decoder = D.RecurrentDecoder(seed=2)
    D.train_decoder(decoder, items, latent_fn, epochs=10, batch=24, lr=3e-3, verbose=False)

    # ---- generate from drive states that never appear in the corpus -------------------
    rng = np.random.default_rng(2024)
    generated: list[str] = []
    for _ in range(400):
        drives = np.clip(rng.normal(0.5, 0.3, J.DRIVES), 0.0, 1.0).astype(np.float32)
        z = latent_fn(np.zeros(J.MAX_LEN, dtype=np.int64), drives)
        text = decoder.generate(z, temperature=0.85, rng=rng)
        if text:
            generated.append(text)

    print(f"\ngenerated {len(generated)} lines from unseen drive states")

    # ---- 1. line novelty ---------------------------------------------------------------
    novel_lines = [g for g in generated if g not in corpus_text]
    line_rate = len(novel_lines) / max(1, len(generated))
    print(f"  1. new sentences      : {len(novel_lines)}/{len(generated)} ({line_rate:.1%})")

    # ---- 2. word novelty ---------------------------------------------------------------
    emitted: set[str] = set()
    for text in generated:
        emitted |= words_of(text)
    novel_words = emitted - corpus_word_set
    print(f"  2. vocabulary         : {len(emitted)} emitted, {len(novel_words)} new")
    if novel_words:
        print(f"     new words          : {', '.join(sorted(novel_words)[:30])}")

    # ---- 3. are the new words plausible? -----------------------------------------------
    distribution = letter_distribution(corpus_word_set)
    real_scores = [plausibility(w, distribution) for w in list(corpus_word_set)[:400]]
    # A random-token baseline: the same measure applied to shuffled letter soup.
    noise_words = {"".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), 6)) for _ in range(400)}
    noise_scores = [plausibility(w, distribution) for w in noise_words]
    novel_scores = [plausibility(w, distribution) for w in novel_words] if novel_words else [0.0]

    print(f"  3. plausibility       : real words {np.mean(real_scores):.2f}, "
          f"new words {np.mean(novel_scores):.2f}, random noise {np.mean(noise_scores):.2f}")
    plausible = np.mean(novel_scores) > np.mean(noise_scores)
    print(f"     her new words sit {'above' if plausible else 'BELOW'} the noise floor")

    # ---- verdict -----------------------------------------------------------------------
    checks = {
        "novel sentences > 80%": line_rate > 0.80,
        "at least 10 new words": len(novel_words) >= 10,
        "new words are plausible": plausible,
    }
    print()
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")

    print("\nsamples:")
    for text in novel_lines[:14]:
        print(f"    {text!r}")

    ok = all(checks.values())
    print("\nVERDICT:", "SHE SPEAKS" if ok else "NOT YET")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
