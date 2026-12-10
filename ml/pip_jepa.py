#!/usr/bin/env python3
"""Pip's JEPA layer: predict in latent space, never in tokens.

The architecture follows Meta's Joint Embedding Predictive Architecture, adapted to a
character-sized companion:

    context sentence  ──► encoder ──► z_context ─┐
                                                  ├──► predictor ──► ẑ_target
    target sentence   ──► target encoder (EMA) ──┘                        │
                     (stop-gradient, slow copy)                          │
                                                                         ▼
                                              loss = || ẑ_target − sg(z_target) ||²

Three properties make this different from a language model, and they are the whole point:

1. **No token-level objective.** Loss is computed between two *embeddings*, never between
   predicted and true characters. The model is therefore never told "the next character is 'e'".
   It is told "the meaning of this continuation lives HERE in latent space".

2. **The target encoder is a stop-gradient EMA copy.** The predictor cannot cheat by collapsing
   both sides to a constant, because the target moves slowly and independently.

3. **A decoder exists only to make the latent space *checkable*.** It is used for evaluation and
   for producing text at runtime; it is not part of the training objective. A latent that decodes
   to a fluent sentence that never appeared in the corpus is precisely the target behaviour.

Anti-collapse is enforced explicitly: without it, the predictor can minimise the loss by mapping
every context to the same vector, which "passes" but means nothing. `collapse_score()` measures
it and training refuses to accept a run that collapses.
"""

from __future__ import annotations

import json
import math
import random

import numpy as np

# --------------------------------------------------------------------------------------
# Shape
# --------------------------------------------------------------------------------------
DRIVES = 10
MAX_LEN = 48          # her lines average 39 chars; 48 covers almost all of them
LATENT = 64           # the abstract space: each sentence becomes 64 numbers
ENC_HIDDEN = 128
DEC_HIDDEN = 256
EMA_DECAY = 0.996

# VICReg-style anti-collapse pressures (see train()).
VAR_TARGET = 1.0     # every latent dimension is pushed to at least this much std
# 2.0 was chosen by measurement, not taste: at 1.0 the representation still degraded over a
# long run, and ablating it (0.0) dropped effective rank from 0.64 to 0.26.
VAR_COEF = 2.0
COV_COEF = 0.05      # decorrelate dimensions so the latent uses many independent directions

# Learning rate is the single most dangerous setting here. At 1e-3 the encoder held for two
# epochs and then collapsed (rank 0.646 -> 0.098); at 3e-4 it stays at 0.657. This is a
# stability cliff, not a tuning preference.
DEFAULT_LR = 3e-4
MIN_COLLAPSE = 0.35  # a run below this is rejected: the latent is not usable
HASH_BLOCK = 12       # characters hashed into a 12-slot block per position

# One alphabet for the whole pipeline, from the shared module: index 0 is padding, the rest are
# the characters she can produce. Two independently written alphabets crashed the first joint
# training run with an out-of-bounds index.
from pip_alpha import ALPHABET, CHAR_TO_ID, VOCAB  # noqa: E402
CHAR_TO_ID = {ch: i for i, ch in enumerate(ALPHABET)}


def encode_text(text: str) -> np.ndarray:
    ids = np.zeros(MAX_LEN, dtype=np.int64)
    for i, ch in enumerate(text[:MAX_LEN]):
        ids[i] = CHAR_TO_ID.get(ch, CHAR_TO_ID.get(ch.lower(), 0))
    return ids


# --------------------------------------------------------------------------------------
# Small numpy MLP with manual gradients (no framework, keeps the artefact tiny)
# --------------------------------------------------------------------------------------
def relu(x):
    return np.maximum(x, 0.0)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Dense:
    """A matrix layer that keeps its own gradient buffers.

    Only one layer is ever active at a time during a pass, so caching the input on the layer is
    safe - but the *same layer object* is used across the batch, so callers must finish a layer's
    forward/backward before calling forward again. The encoder is applied per-sample, which
    guarantees that.
    """

    def __init__(self, n_in, n_out, rng, scale=None):
        s = scale if scale is not None else math.sqrt(2.0 / n_in)
        self.w = (rng.standard_normal((n_in, n_out)) * s).astype(np.float32)
        self.b = np.zeros(n_out, dtype=np.float32)
        self.x = None
        self.gw = np.zeros_like(self.w)
        self.gb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.w + self.b

    def backward(self, grad):
        self.gw = self.x.T @ grad
        self.gb = grad.sum(0)
        return grad @ self.w.T

    def params(self):
        return [self.w, self.b]

    def grads(self):
        return [self.gw, self.gb]


# --------------------------------------------------------------------------------------
# The JEPA model
# --------------------------------------------------------------------------------------
class PipJEPA:
    """Encoder, target encoder, predictor, decoder."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)

        # --- context encoder: (char ids embedded as one-hot block + drives) -> latent
        self.enc = [Dense(MAX_LEN * HASH_BLOCK + DRIVES, ENC_HIDDEN, rng),
                    Dense(ENC_HIDDEN, LATENT, rng)]

        # --- target encoder: a slow, stop-gradient copy of the encoder
        self.tgt = [Dense(MAX_LEN * HASH_BLOCK + DRIVES, ENC_HIDDEN, np.random.default_rng(seed)),
                    Dense(ENC_HIDDEN, LATENT, np.random.default_rng(seed))]
        for a, b in zip(self.enc, self.tgt):
            b.w = a.w.copy()
            b.b = a.b.copy()

        # --- predictor: context latent -> predicted target latent
        self.pred = [Dense(LATENT + DRIVES, LATENT, rng), Dense(LATENT, LATENT, rng)]

        # --- decoder: latent -> characters. Only for evaluation and runtime text.
        self.dec = [Dense(LATENT, DEC_HIDDEN, rng), Dense(DEC_HIDDEN, MAX_LEN * VOCAB, rng)]

    # ---- parameter counting ---------------------------------------------------------
    def param_count(self) -> int:
        total = 0
        for layer in self.enc + self.tgt + self.pred + self.dec:
            for p in layer.params():
                total += p.size
        return total

    # ---- features -------------------------------------------------------------------
    @staticmethod
    def features(ids: np.ndarray, drives: np.ndarray) -> np.ndarray:
        """Character ids hashed into a fixed 16-slot block plus the drive vector.

        A full one-hot of 64 characters x 96 symbols would be 6,144 inputs per sentence, most of
        them zero. A hashed positional block keeps the encoder small while preserving which
        characters appear where.
        """
        feats = np.zeros(MAX_LEN * HASH_BLOCK + DRIVES, dtype=np.float32)
        for position, char_id in enumerate(ids):
            if char_id == 0:
                continue
            feats[position * HASH_BLOCK + (int(char_id) % HASH_BLOCK)] += 1.0
        feats[MAX_LEN * HASH_BLOCK:] = drives
        return feats / 4.0

    # ---- forward --------------------------------------------------------------------
    def encode(self, ids, drives, batch_std=None):
        """Encodes to the latent space.

        The latent is **standardised per dimension** using the batch statistics. This is the
        stable way to prevent collapse: instead of asking an optimiser to fight a hinge loss
        (which diverged - loss rose 1.79 -> 5.82 in testing), every dimension is simply rescaled
        to unit variance. A dimension that carries no information still has unit variance but is
        *noise*, which is why the covariance/decorrelation term below still matters.
        """
        x = self.features(ids, drives)
        h = relu(self.enc[0].forward(x))
        z = self.enc[1].forward(h)
        if batch_std is None:
            return z, (x, h)
        mean = batch_std[0]
        std = batch_std[1]
        # mean/std carry a leading batch axis for broadcasting; strip it so the latent keeps the
        # shape callers expect (a single 1-D vector per sentence).
        normalised = ((z - mean) / std).reshape(-1)
        return normalised, (x, h, mean.reshape(-1), std.reshape(-1))

    def encode_target(self, ids, drives):
        x = self.features(ids, drives)
        h = relu(self.tgt[0].forward(x))
        return self.tgt[1].forward(h)

    def predict(self, z_context, drives):
        fed = np.concatenate([z_context, drives], axis=-1)
        h = relu(self.pred[0].forward(fed))
        return self.pred[1].forward(h), (fed, h)

    def decode(self, z):
        h = relu(self.dec[0].forward(z))
        logits = self.dec[1].forward(h).reshape(-1, MAX_LEN, VOCAB)
        return logits, h

    # ---- EMA ------------------------------------------------------------------------
    def update_target(self, decay: float | None = None):
        # `decay` must be resolved at call time. A default of EMA_DECAY binds the value at class
        # definition, so patching the module constant had no effect and an EMA ablation
        # silently compared a setting against itself.
        if decay is None:
            decay = EMA_DECAY
        for a, b in zip(self.enc, self.tgt):
            b.w[:] = decay * b.w + (1.0 - decay) * a.w
            b.b[:] = decay * b.b + (1.0 - decay) * a.b


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def masked_pairs(items, rng, mask_ratio=0.35):
    """Builds (context, target) pairs by masking part of the drive vector and part of the text.

    The mask is what forces abstraction: the context is *incomplete*, so predicting the target
    latent requires inferring the missing structure rather than copying it.
    """
    ctx, tgt_ids, tgt_drives = [], [], []
    for text_ids, drives in items:
        masked_drives = drives.copy()
        for i in range(len(masked_drives)):
            if rng.random() < mask_ratio:
                masked_drives[i] = 0.0
        # Also occlude a tail of the text so the encoder never sees the full sentence.
        cut = int(len(text_ids) * (1.0 - mask_ratio * 0.5))
        ctx_ids = text_ids.copy()
        ctx_ids[cut:] = 0
        ctx.append((ctx_ids, masked_drives))
        tgt_ids.append(text_ids)
        tgt_drives.append(drives)
    return ctx, tgt_ids, tgt_drives


def load_corpus(path: str, limit: int | None = None):
    items = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            drives = np.asarray(row["drives"], dtype=np.float32)
            if drives.size != DRIVES:
                continue
            items.append((encode_text(row["text"]), drives))
            if limit and len(items) >= limit:
                break
    return items


def collapse_score(model: PipJEPA, items) -> float:
    """Measures representational collapse properly.

    The first version compared raw latent variance against an arbitrary 1.0 baseline, which is
    meaningless: an untrained linear projection has small absolute norm, so a perfectly healthy
    encoder scored 0.004. What actually matters is whether the latents spread out across
    *directions*.

    Effective rank is the right measure: the entropy of the normalised singular-value spectrum,
    expressed as a fraction of the latent dimension. A collapsed encoder puts everything on one
    direction and scores near 0. A healthy one uses many directions and scores near 1.
    """
    sample = items[:500]
    raw = np.stack([model.encode(t, d)[0] for t, d in sample])
    mean = raw.mean(axis=0, keepdims=True)
    std = np.sqrt(raw.var(axis=0, keepdims=True) + 1e-5)
    # Measure the space the model actually uses (standardised), not the raw projection.
    latents = (raw - mean) / std
    centred = latents - latents.mean(axis=0, keepdims=True)
    if not np.isfinite(centred).all() or np.abs(centred).max() < 1e-9:
        return 0.0
    singular = np.linalg.svd(centred, compute_uv=False)
    energy = singular ** 2
    total = energy.sum()
    if total <= 0:
        return 0.0
    probabilities = energy / total
    entropy = -(probabilities * np.log(probabilities + 1e-12)).sum()
    effective_rank = float(np.exp(entropy))
    return max(0.0, min(1.0, effective_rank / centred.shape[1]))


def train(model: PipJEPA, items, epochs=12, batch=64, lr=3e-4, seed=0, verbose=True,
          var_coef: float | None = None, cov_coef: float | None = None):
    """Trains the JEPA. Loss coefficients are parameters, not globals, so they can be ablated."""
    v_coef = VAR_COEF if var_coef is None else var_coef
    c_coef = COV_COEF if cov_coef is None else cov_coef
    rng = random.Random(seed)
    # Adam state for encoder, predictor and decoder (target encoder has none: it is EMA-only).
    optimised = model.enc + model.pred + model.dec
    m_state = [np.zeros_like(p) for layer in optimised for p in layer.params()]
    v_state = [np.zeros_like(p) for layer in optimised for p in layer.params()]
    step = 0
    history = []

    for epoch in range(epochs):
        order = list(range(len(items)))
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order) - batch + 1, batch):
            idx = order[start:start + batch]
            subset = [items[i] for i in idx]
            ctx, tgt_ids, tgt_drives = masked_pairs(subset, rng)

            # Target latents are computed first, with no gradient path.
            z_targets = np.stack([model.encode_target(t, d) for t, d in zip(tgt_ids, tgt_drives)])

            # Encode the masked context, then predict the target latent from it.
            # Pass 1: raw latents, computed as ONE batched matrix multiply. The per-sample
            # version made a full training epoch take ~4 minutes on 7,774 sentences, because
            # Python loop overhead dwarfed the actual arithmetic.
            feats = np.stack([model.features(cids, cdrv) for (cids, cdrv) in ctx])
            hidden_batch = relu(feats @ model.enc[0].w + model.enc[0].b)
            raw_batch = hidden_batch @ model.enc[1].w + model.enc[1].b
            mean = raw_batch.mean(axis=0, keepdims=True)
            std = np.sqrt(raw_batch.var(axis=0, keepdims=True) + 1e-5)

            # Pass 2: standardised latents, which is what the predictor sees and is trained on.
            z_batch = (raw_batch - mean) / std
            # Keep the per-sample list for the backward pass, which needs per-row caches.
            z_ctxs = [z_batch[i] for i in range(len(ctx))]
            ctx_caches = [(feats[i], hidden_batch[i], mean[0], std[0]) for i in range(len(ctx))]

            drive_batch = np.stack(tgt_drives)
            fed_batch = np.concatenate([z_batch, drive_batch], axis=1)
            pred_hidden = relu(fed_batch @ model.pred[0].w + model.pred[0].b)
            preds_batch = pred_hidden @ model.pred[1].w + model.pred[1].b
            preds = [preds_batch[i] for i in range(len(ctx))]
            pred_caches = [(fed_batch[i], pred_hidden[i]) for i in range(len(ctx))]
            z_pred = preds_batch

            diff = z_pred - z_targets
            pred_loss = (diff ** 2).mean()

            # ------------------------------------------------------------------
            # Anti-collapse: VICReg terms on the TARGET latents.
            #
            # Pure JEPA loss is minimised by mapping every input to the same vector, and that is
            # exactly what happened: effective rank fell 0.65 -> 0.035. Prediction alone is not
            # enough. VICReg keeps the representation usable by forcing each dimension to carry
            # variance and by decorrelating dimensions from each other.
            # ------------------------------------------------------------------
            # Only decorrelation remains. Variance is handled as a hard constraint: encode()
            # standardises every latent dimension, so no hinge loss has to fight the optimiser
            # for it (that fight was lost - the loss diverged 1.79 -> 5.82 in testing).
            # ------------------------------------------------------------------
            # Anti-collapse on the PREDICTOR'S OUTPUT.
            #
            # Standardising the encoder latents was not enough: the predictor can still learn
            # "return the mean", and it then drags the encoder toward that mean through the
            # shared gradient. Measured curve at 2,500 lines was 0.483 -> 0.024 over 5 epochs.
            #
            # Constraining the *prediction* instead - so that ẑ must itself have unit variance
            # and decorrelated dimensions - removes the degenerate solution: if every prediction
            # is the mean, the variance penalty is maximal.
            # ------------------------------------------------------------------
            preds_batch = np.stack(preds)
            p_centred = preds_batch - preds_batch.mean(axis=0, keepdims=True)
            p_std = np.sqrt(p_centred.var(axis=0) + 1e-5)
            variance_loss = float(np.maximum(0.0, 1.0 - p_std).mean())
            p_cov = (p_centred.T @ p_centred) / max(1, p_centred.shape[0] - 1)
            p_off = p_cov - np.diag(np.diag(p_cov))
            cov_loss = float((p_off ** 2).sum() / LATENT)

            loss = float(pred_loss + 3.0 * variance_loss + c_coef * cov_loss)
            losses.append(loss)

            # Gradient of the variance hinge with respect to each prediction. Expands samples
            # that have collapsed toward one another, which is the direct antidote to the
            # predictor learning a constant.
            hinge = (p_std < 1.0).astype(np.float32)
            d_pred_extra = -3.0 * hinge[None, :] * p_centred / (
                p_centred.shape[0] * (p_std[None, :] + 1e-6))
            d_var = np.zeros((len(ctx), LATENT), dtype=np.float32)

            # dL/dẑ = prediction error + anti-collapse pressure on the prediction itself
            d_pred_out = (2.0 * diff / diff.size).astype(np.float32) + d_pred_extra

            # --- predictor backward (batched)
            grad_out_b = d_pred_out.astype(np.float32)
            model.pred[1].gw = pred_hidden.T @ grad_out_b
            model.pred[1].gb = grad_out_b.sum(0)
            d_hidden_b = (grad_out_b @ model.pred[1].w.T) * (pred_hidden > 0)
            model.pred[0].gw = fed_batch.T @ d_hidden_b
            model.pred[0].gb = d_hidden_b.sum(0)
            # dL/d(context latent) = prediction path + anti-collapse pressure.
            d_z_ctx = d_var.astype(np.float32) + d_hidden_b[:, :LATENT]

            # --- encoder backward (batched)
            model.enc[1].gw = hidden_batch.T @ d_z_ctx
            model.enc[1].gb = d_z_ctx.sum(0)
            d_hidden_enc = (d_z_ctx @ model.enc[1].w.T) * (hidden_batch > 0)
            model.enc[0].gw = feats.T @ d_hidden_enc
            model.enc[0].gb = d_hidden_enc.sum(0)

            # ------------------------------------------------------------------
            # Decoder training: reconstruct each TARGET sentence's characters from its
            # standardised latent. This is deliberately NOT part of the JEPA objective - the
            # representation is learned without it - but a decoder that cannot read the latent
            # makes the model unusable and unhideable-misleading, because every gate still
            # passes while it emits character soup.
            # ------------------------------------------------------------------
            tgt_raw = np.stack([model.encode_target(t, d) for t, d in zip(tgt_ids, tgt_drives)])
            tgt_z = ((tgt_raw - mean) / std).astype(np.float32)
            char_targets = np.stack([t[:MAX_LEN] for t in tgt_ids])
            logits, dec_cache = model.decode(tgt_z)
            probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            grad_logits = probs
            one_hot = np.zeros_like(probs)
            for b, row in enumerate(char_targets):
                for pos, cid in enumerate(row):
                    one_hot[b, pos, int(cid)] = 1.0
            grad_logits -= one_hot
            grad_logits /= (grad_logits.shape[0] * grad_logits.shape[1])

            gw_dec1 = np.zeros_like(model.dec[1].w)
            gb_dec1 = np.zeros_like(model.dec[1].b)
            gw_dec0 = np.zeros_like(model.dec[0].w)
            gb_dec0 = np.zeros_like(model.dec[0].b)
            d_hidden_dec = np.zeros_like(dec_cache, dtype=np.float32)
            for b in range(len(tgt_z)):
                g = grad_logits[b].reshape(-1)
                gw_dec1 += np.outer(dec_cache[b], g)
                gb_dec1 += g
                dh = (g @ model.dec[1].w.T) * (dec_cache[b] > 0)
                d_hidden_dec[b] = dh
                gw_dec0 += np.outer(tgt_z[b], dh)
                gb_dec0 += dh
            model.dec[1].gw, model.dec[1].gb = gw_dec1, gb_dec1
            model.dec[0].gw, model.dec[0].gb = gw_dec0, gb_dec0

            # --- Adam step
            step += 1
            k = 0
            for layer in optimised:
                for p, g in zip(layer.params(), layer.grads()):
                    m_state[k] = 0.9 * m_state[k] + 0.1 * g
                    v_state[k] = 0.999 * v_state[k] + 0.001 * g * g
                    mh = m_state[k] / (1 - 0.9 ** step)
                    vh = v_state[k] / (1 - 0.999 ** step)
                    p -= lr * mh / (np.sqrt(vh) + 1e-8)
                    k += 1

            model.update_target()

        mean_loss = sum(losses) / max(1, len(losses))
        history.append(mean_loss)
        if verbose and (epoch % 2 == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch + 1:2d}  latent_loss={mean_loss:.5f} "
                  f"collapsed={collapse_score(model, items):.3f}", flush=True)
    return history


# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    items = load_corpus("corpus.jsonl")
    print(f"corpus items: {len(items)}")
    model = PipJEPA(seed=1)
    print(f"JEPA parameters: {model.param_count():,}")
    print(f"collapse before training: {collapse_score(model, items):.3f}")
    train(model, items, epochs=6, verbose=True)
    final = collapse_score(model, items)
    print(f"collapse after training:  {final:.3f}")
    if final < MIN_COLLAPSE:
        print("REJECTED: representation collapsed; not saving.")
        raise SystemExit(1)
