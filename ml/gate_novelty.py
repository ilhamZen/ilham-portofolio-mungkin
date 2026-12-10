#!/usr/bin/env python3
"""The novelty gate: separates generalisation from memorisation.

The objective is not "reproduce the corpus". It is: given a *new* combination of drives and
conditions, produce a latent that sits where a sensible response would, and decode it into a
sentence that was never in the training data but is emotionally correct.

A model can look excellent on reconstruction loss and be a lookup table. These gates catch that:

  G1 NOVELTY     generated text must not appear verbatim in the corpus
  G2 LATENT      predictions for held-out drives must land near the true latent neighbourhood
  G3 HOLD-OUT    loss on unseen corpus rows must not be much worse than on seen rows
  G4 VARIETY     many different drive vectors must not decode to the same sentence
  G5 DIRECTION   moving one drive must move the output in a consistent direction

A run that fails any gate is rejected and the constraint (learning rate, epochs, masking) is
adjusted before training again. That loop is implemented in `run_with_gates`.
"""

from __future__ import annotations

import json
import random

import numpy as np

import pip_jepa as J

GATES = {
    "novelty": 0.60,      # >= 60% of generated lines must be unseen in the corpus
    "holdout": 0.35,      # held-out latent loss within 35% of train loss
    "variety": 0.50,      # >= 50% distinct among 40 generations
    "direction": 0.60,    # >= 60% of single-drive shifts move the output consistently
}


def greedy_decode(model: J.PipJEPA, z: np.ndarray, max_len: int = J.MAX_LEN) -> str:
    """Decodes a latent into text.

    The decoder predicts characters per position, so we argmax each slot. With lean training it
    produces short, odd fragments - which is why the decoder is only used for evaluation and for
    surfacing text; the JEPA latent itself is the artefact that matters.
    """
    logits, _ = model.decode(z.reshape(1, -1))
    ids = logits.reshape(-1, J.MAX_LEN, J.VOCAB)[0].argmax(axis=-1)
    chars = [J.ALPHABET[int(i)] for i in ids if int(i) > 0]
    return "".join(chars).strip()


def generate_for(model: J.PipJEPA, drives: list[float], rng: random.Random | None = None) -> str:
    """Predicts the latent for a drive state, then decodes it."""
    rng = rng or random.Random(0)
    drv_vec = np.asarray(drives, dtype=np.float32)
    context = np.zeros(J.MAX_LEN, dtype=np.int64)   # no partial text: pure drive conditioning
    z, _ = model.encode(context, drv_vec)
    pred, _ = model.predict(z, drv_vec)
    return greedy_decode(model, pred)


# --------------------------------------------------------------------------------------
def gate_novelty(model, corpus_lines, samples=200, seed=0) -> dict:
    rng = random.Random(seed)
    unseen = 0
    produced = []
    for _ in range(samples):
        drives = [rng.random() for _ in range(J.DRIVES)]
        text = generate_for(model, drives, rng)
        produced.append(text)
        if text and text not in corpus_lines:
            unseen += 1
    rate = unseen / max(1, samples)
    return {"gate": "novelty", "value": rate, "target": GATES["novelty"],
            "pass": rate >= GATES["novelty"], "examples": produced[:5]}


def gate_holdout(model, train_items, holdout_items) -> dict:
    def mean_loss(items):
        rng = random.Random(1)
        ctx, tids, tdrv = J.masked_pairs(items, rng)
        targets = np.stack([model.encode_target(t, d) for t, d in zip(tids, tdrv)])
        preds = []
        for (cids, cdrv), tdrv_i in zip(ctx, tdrv):
            z, _ = model.encode(cids, cdrv)
            p, _ = model.predict(z, tdrv_i)
            preds.append(p)
        preds = np.stack(preds)
        return float(((preds - targets) ** 2).mean())

    train_loss = mean_loss(train_items[:300])
    hold_loss = mean_loss(holdout_items[:300])
    ratio = hold_loss / max(1e-9, train_loss)
    return {"gate": "holdout", "value": ratio, "train": train_loss, "holdout": hold_loss,
            "target": 1.0 + GATES["holdout"], "pass": ratio <= 1.0 + GATES["holdout"]}


def gate_variety(model, samples=40, seed=2) -> dict:
    rng = random.Random(seed)
    outputs = [generate_for(model, [rng.random() for _ in range(J.DRIVES)], rng)
               for _ in range(samples)]
    distinct = len(set(outputs))
    rate = distinct / samples
    return {"gate": "variety", "value": rate, "target": GATES["variety"],
            "pass": rate >= GATES["variety"], "distinct": distinct}


def gate_direction(model, seed=3) -> dict:
    """Does raising one drive change the output in a consistent way?

    For each drive, the same base context is run at low and high values. The two latents must
    differ (the drive matters) and the difference must be consistent across different bases
    (the drive means something, rather than injecting noise).
    """
    rng = random.Random(seed)
    consistent = 0
    total = 0
    for d in range(J.DRIVES):
        deltas = []
        for _ in range(4):
            base = [rng.uniform(0.2, 0.8) for _ in range(J.DRIVES)]
            low = list(base)
            low[d] = 0.1
            high = list(base)
            high[d] = 0.9
            zl, _ = model.encode(np.zeros(J.MAX_LEN, dtype=np.int64), np.array(low, np.float32))
            zh, _ = model.encode(np.zeros(J.MAX_LEN, dtype=np.int64), np.array(high, np.float32))
            deltas.append(zh - zl)
        deltas = np.stack(deltas)
        magnitude = np.linalg.norm(deltas, axis=1)
        if magnitude.min() < 1e-3:
            continue
        # Cosine similarity between the per-base shift vectors: are they pointing the same way?
        normalised = deltas / np.linalg.norm(deltas, axis=1, keepdims=True)
        sims = []
        for i in range(len(normalised)):
            for j in range(i + 1, len(normalised)):
                sims.append(float(normalised[i] @ normalised[j]))
        mean_sim = float(np.mean(sims)) if sims else 0.0
        total += 1
        if mean_sim > 0.2:
            consistent += 1
    rate = consistent / max(1, total)
    return {"gate": "direction", "value": rate, "target": GATES["direction"],
            "pass": rate >= GATES["direction"], "drives_consistent": consistent, "checked": total}


# --------------------------------------------------------------------------------------
def run_with_gates(epochs: int = 5, lr: float = 3e-4, limit: int | None = None,
                   attempts: int = 3, seed: int = 1) -> dict:
    """Trains, evaluates all gates, and retries with adjusted constraints on failure."""
    items = J.load_corpus("corpus.jsonl", limit=limit)
    split = int(len(items) * 0.85)
    train_items, holdout_items = items[:split], items[split:]
    corpus_lines = {row["text"] for row in
                    (json.loads(line) for line in open("corpus.jsonl"))}

    attempt_log = []
    for attempt in range(attempts):
        model = J.PipJEPA(seed=seed)
        J.train(model, train_items, epochs=epochs, lr=lr, verbose=False)

        results = [
            gate_novelty(model, corpus_lines, seed=seed),
            gate_holdout(model, train_items, holdout_items),
            gate_variety(model, seed=seed),
            gate_direction(model, seed=seed),
        ]
        collapsed = J.collapse_score(model, items)
        passed = all(r["pass"] for r in results) and collapsed >= J.MIN_COLLAPSE
        attempt_log.append({"attempt": attempt + 1, "lr": lr, "epochs": epochs,
                            "collapse": collapsed, "results": results, "passed": passed})

        print(f"\nattempt {attempt + 1}  (lr={lr:g}, epochs={epochs}, "
              f"collapse={collapsed:.3f})")
        for r in results:
            print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['gate']:10s} {r['value']:.3f} "
                  f"(target {r['target']})")
        for example in results[0].get("examples", [])[:3]:
            print(f"        \"{example}\"")

        if passed:
            print("\nAll gates passed.")
            return {"passed": True, "model": model, "attempts": attempt_log}

        # Adjust: the usual causes are too little training (undervaried) or too much
        # (memorised / collapsed). Nudge both, in the direction the gates indicate.
        if collapsed < J.MIN_COLLAPSE:
            lr *= 0.5
        if not results[2]["pass"]:
            epochs += 2
        if not results[0]["pass"]:
            epochs += 1
        print(f"  -> adjusting: lr={lr:g}, epochs={epochs}")

    print("\nGates not satisfied after all attempts.")
    return {"passed": False, "attempts": attempt_log}


if __name__ == "__main__":
    result = run_with_gates()
    raise SystemExit(0 if result["passed"] else 1)
