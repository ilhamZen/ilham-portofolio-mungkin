#!/usr/bin/env python3
"""Trains Pip's speech on the condition-tagged corpus: JEPA latent -> recurrent decoder.

Same proven three-stage pipeline as train_speech.py, pointed at corpus_jepa.jsonl (the
condition + emotion + world + voice fusion). The novelty gate is the point: she must invent
words that are not in her corpus, which only happens if the decoder learned how her words are
built rather than which exact strings exist.

Saves the trained JEPA + decoder + standardisation stats to brain/jepa_speech.npz so
export_brain.py can ship them to the Java plugin.
"""

from __future__ import annotations

import json
import sys

import numpy as np

import pip_decoder as D
import pip_jepa as J

CORPUS = "corpus_jepa.jsonl"
OUT_NPZ = "brain/jepa_speech.npz"


def augment(items, rng, copies: int = 3):
    """Perturbed copies so the decoder models character structure, not memorised strings."""
    out = list(items)
    for text_ids, drives in items:
        for _ in range(copies):
            ids = text_ids.copy()
            length = sum(1 for c in ids if c != 0)
            if length < 4:
                continue
            op = int(rng.integers(0, 3))
            position = int(rng.integers(1, length - 1))
            if op == 0:
                ids[position:length - 1] = ids[position + 1:length]
                ids[length - 1] = 0
            elif op == 1:
                if length < len(ids) - 1:
                    ids[position + 1:length + 1] = ids[position:length]
            else:
                ids[position], ids[position + 1] = ids[position + 1], ids[position]
            out.append((ids, drives))
    return out


def corpus_words() -> set[str]:
    words = set()
    for line in open(CORPUS):
        text = json.loads(line)["text"].lower()
        for token in "".join(c if c.isalpha() or c == "'" else " " for c in text).split():
            words.add(token)
    return words


def main() -> None:
    items = J.load_corpus(CORPUS)
    print(f"corpus: {len(items)} sentences")

    # ---- 1. JEPA latent space -----------------------------------------------------
    print("\n[1/3] training JEPA encoder ...")
    jepa = J.PipJEPA(seed=1)
    print(f"      jepa parameters: {jepa.param_count():,}")
    J.train(jepa, items, epochs=4, lr=3e-4, verbose=True)
    collapse = J.collapse_score(jepa, items)
    print(f"      collapse={collapse:.3f}")
    if collapse < J.MIN_COLLAPSE:
        print(f"REJECTED: collapsed ({collapse:.3f} < {J.MIN_COLLAPSE}); not saving.")
        sys.exit(1)

    # standardisation stats become part of the frozen interface
    raw = np.stack([jepa.encode(t, d)[0] for t, d in items])
    mean = raw.mean(axis=0, keepdims=True)
    std = np.sqrt(raw.var(axis=0, keepdims=True) + 1e-5)

    def latent_fn(ids, drives):
        z, _ = jepa.encode(ids, drives)
        return ((z - mean.reshape(-1)) / std.reshape(-1)).astype(np.float32)

    # ---- 2. recurrent decoder -----------------------------------------------------
    print("\n[2/3] training recurrent decoder ...")
    decoder = D.RecurrentDecoder(seed=2)
    print(f"      decoder parameters: {decoder.param_count():,}")
    augmented = augment(items, np.random.default_rng(3), copies=3)
    print(f"      with augmentation: {len(augmented):,} training sequences")
    D.train_decoder(decoder, augmented, latent_fn, epochs=12, batch=24, lr=3e-3, verbose=True)

    # ---- 3. novelty evaluation ----------------------------------------------------
    print("\n[3/3] evaluation")
    known = corpus_words()
    generated = []
    rng = np.random.default_rng(7)

    # Evaluate on interpolated drive states that never appeared in the corpus: measures
    # generalisation, not recall.
    holdout = items[-max(80, len(items) // 10):]
    for _ in range(300):
        a = holdout[rng.integers(len(holdout))][1]
        b = holdout[rng.integers(len(holdout))][1]
        mix = float(rng.uniform(0.15, 0.85))
        drives_i = np.clip(a * mix + b * (1.0 - mix) + rng.normal(0, 0.05, size=a.shape),
                           0.0, 1.0).astype(np.float32)
        blank = np.zeros_like(items[0][0])
        z = latent_fn(blank, drives_i)
        text = decoder.generate(z, temperature=float(rng.uniform(0.5, 0.85)), rng=rng)
        if text:
            generated.append(text)

    non_empty = [g for g in generated if g]
    print(f"      produced {len(non_empty)} lines from 300 latents")

    original = {json.loads(line)["text"] for line in open(CORPUS)}
    verbatim = sum(1 for g in non_empty if g in original)
    print(f"      verbatim copies: {verbatim}")

    emitted = set()
    for text in non_empty:
        for token in "".join(c if c.isalpha() or c == "'" else " " for c in text.lower()).split():
            emitted.add(token)
    novel_words = emitted - known
    print(f"      distinct words emitted: {len(emitted)}")
    print(f"      words NOT in corpus: {len(novel_words)}")
    if novel_words:
        print("      examples: " + ", ".join(sorted(novel_words)[:30]))

    print("\n      samples:")
    for text in non_empty[:15]:
        flag = "NEW " if text not in original else "copy"
        print(f"        [{flag}] {text!r}")

    novel_chars = sum(1 for g in non_empty if g not in original) / max(1, len(non_empty))
    total_params = jepa.param_count() + decoder.param_count()
    print(f"\n      char-level novelty: {novel_chars:.1%}")
    print(f"      total parameters: {total_params:,}")

    ok = len(novel_words) >= 5 and novel_chars >= 0.60
    print(f"      invented words: {len(novel_words)} (need >=5)  "
          f"novelty: {novel_chars:.1%} (need >=60%)")
    print("\nRESULT:", "PASS - she says things she was never taught"
          if ok else "NEEDS MORE TRAINING")

    # ---- save regardless so inspection is possible ---------------------------------
    import os
    os.makedirs("brain", exist_ok=True)
    arrays = {
        "enc0_w": jepa.enc[0].w, "enc0_b": jepa.enc[0].b,
        "enc1_w": jepa.enc[1].w, "enc1_b": jepa.enc[1].b,
        "pred0_w": jepa.pred[0].w, "pred0_b": jepa.pred[0].b,
        "pred1_w": jepa.pred[1].w, "pred1_b": jepa.pred[1].b,
        "latent_mean": mean.reshape(-1), "latent_std": std.reshape(-1),
        "dec0_w": decoder.wz, "dec0_b": decoder.bz,
    }
    # decoder recurrent weights, in the order RecurrentDecoder keeps them
    for name in ("wx", "wh", "wo", "bh", "bo"):
        if hasattr(decoder, name):
            arrays[f"dec_{name}"] = getattr(decoder, name)
    np.savez(OUT_NPZ, **arrays)
    print(f"\nsaved {OUT_NPZ}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
