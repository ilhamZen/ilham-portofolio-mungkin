#!/usr/bin/env python3
"""Pip's recurrent decoder: turns a latent into characters, one at a time.

The parallel decoder failed because it had to emit 48 positions *independently* from 64 numbers -
there is no way for character n+1 to know what character n was. This decoder carries a hidden
state through the sequence, so each character is conditioned on everything before it.

    latent z  ──► h(0) = tanh(Wz·z + bz)
                  for each position:
                      h(t) = tanh(Wx·x(t) + Wh·h(t-1) + bh)
                      y(t) = softmax(Wo·h(t) + bo)
                  x(t) = previous *true* character (teacher forcing while training)

Trained with full BPTT. Padding is masked out of the loss: 42 of 48 slots are empty, so without
masking the model's cheapest move is to predict "end of string" forever - which is exactly what
happened and looked like a mysterious failure until it was measured.
"""

from __future__ import annotations

import math

import numpy as np

import pip_jepa as J

HIDDEN = 128      # recurrence width
LATENT = J.LATENT
VOCAB = J.VOCAB
MAX_LEN = J.MAX_LEN


class RecurrentDecoder:
    """A one-layer tanh RNN over characters, conditioned on a JEPA latent."""

    def __init__(self, seed: int = 0, hidden: int = HIDDEN):
        rng = np.random.default_rng(seed)
        self.h = hidden
        # latent -> initial hidden state
        self.wz = (rng.standard_normal((LATENT, hidden)) * math.sqrt(2.0 / LATENT)).astype(np.float32)
        self.bz = np.zeros(hidden, dtype=np.float32)
        # character embedding -> hidden
        self.wx = (rng.standard_normal((VOCAB, hidden)) * math.sqrt(2.0 / VOCAB)).astype(np.float32)
        # recurrent
        self.wh = (rng.standard_normal((hidden, hidden)) * (1.0 / math.sqrt(hidden))).astype(np.float32)
        self.bh = np.zeros(hidden, dtype=np.float32)
        # hidden -> vocabulary
        self.wo = (rng.standard_normal((hidden, VOCAB)) * math.sqrt(1.0 / hidden)).astype(np.float32)
        self.bo = np.zeros(VOCAB, dtype=np.float32)

    def param_count(self) -> int:
        return sum(p.size for p in
                   (self.wz, self.bz, self.wx, self.wh, self.bh, self.wo, self.bo))

    # ---- forward ---------------------------------------------------------------------
    def initial(self, z: np.ndarray) -> np.ndarray:
        return np.tanh(z @ self.wz + self.bz)

    def run(self, z: np.ndarray, chars: np.ndarray, teacher: bool = True):
        """Runs the sequence. `chars` are the inputs (previous character)."""
        hidden = self.initial(z)
        states, hiddens = [], []
        h = hidden
        for t in range(MAX_LEN):
            x = self.wx[int(chars[t])] if teacher else None
            if teacher:
                h = np.tanh(x + h @ self.wh + self.bh)
            states.append(h)
            hiddens.append(h.copy())
            if not teacher:
                logits = h @ self.wo + self.bo
                probs = _softmax(logits)
                nxt = int(probs.argmax())
                chars = chars.copy() if t == 0 else chars
                chars[t + 1] = nxt if t + 1 < MAX_LEN else 0
        logits = np.stack([s @ self.wo + self.bo for s in states])
        return logits, hiddens

    def logits_for(self, z: np.ndarray, char_inputs: np.ndarray) -> tuple[np.ndarray, list]:
        """Teacher-forced forward pass returning logits per position and hidden states."""
        h = np.tanh(z @ self.wz + self.bz)
        hiddens = []
        logits = []
        for t in range(MAX_LEN):
            h = np.tanh(self.wx[int(char_inputs[t])] + h @ self.wh + self.bh)
            hiddens.append(h)
            logits.append(h @ self.wo + self.bo)
        return np.stack(logits), hiddens

    # ---- generation --------------------------------------------------------------------
    def generate(self, z: np.ndarray, seed_char: int = 0, temperature: float = 0.7,
                 rng: np.random.Generator | None = None, stop_at_end: bool = True) -> str:
        """Samples a sentence from the latent, one character at a time."""
        rng = rng or np.random.default_rng(0)
        h = np.tanh(z @ self.wz + self.bz)
        previous = seed_char
        out = []
        for _ in range(MAX_LEN):
            h = np.tanh(self.wx[int(previous)] + h @ self.wh + self.bh)
            probs = _softmax((h @ self.wo + self.bo) / max(1e-3, temperature))
            nxt = int(rng.choice(VOCAB, p=probs))
            if nxt == 0:
                if stop_at_end:
                    break
                continue
            ch = J.ALPHABET[nxt]
            out.append(ch)
            previous = nxt
            # A sentence is over at terminal punctuation. Without this the model keeps emitting
            # characters forever and repeats the pattern it was trained on, which reads as
            # "the decoder is broken" when it is really "the decoder was never told to stop".
            if stop_at_end and ch in ".!?" and len(out) > 3:
                break
        return "".join(out).strip()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    e = np.exp(shifted)
    return e / e.sum()


# --------------------------------------------------------------------------------------
# Training with BPTT
# --------------------------------------------------------------------------------------
def train_decoder(decoder: RecurrentDecoder, items, latent_fn, epochs: int = 12,
                  batch: int = 32, lr: float = 5e-3, seed: int = 0, verbose: bool = True):
    """Trains on (latent, text) pairs.

    `latent_fn(ids, drives)` returns the standardised latent, so the decoder learns to read
    exactly the representation the JEPA encoder produces at runtime.
    """
    rng = np.random.default_rng(seed)
    params = [decoder.wz, decoder.bz, decoder.wx, decoder.wh, decoder.bh, decoder.wo, decoder.bo]
    m_state = [np.zeros_like(p) for p in params]
    v_state = [np.zeros_like(p) for p in params]
    step = 0
    history = []

    for epoch in range(epochs):
        order = rng.permutation(len(items))
        losses = []
        for start in range(0, len(order) - batch + 1, batch):
            idx = order[start:start + batch]
            grads_wz = np.zeros_like(decoder.wz)
            grads_bz = np.zeros_like(decoder.bz)
            grads_wx = np.zeros_like(decoder.wx)
            grads_wh = np.zeros_like(decoder.wh)
            grads_bh = np.zeros_like(decoder.bh)
            grads_wo = np.zeros_like(decoder.wo)
            grads_bo = np.zeros_like(decoder.bo)
            total_loss = 0.0
            counted = 0

            for i in idx:
                ids, drives = items[i]
                text = [int(c) for c in ids]
                length = sum(1 for c in text if c != 0)
                if length < 2:
                    continue
                z = latent_fn(ids, drives)
                inputs = np.zeros(MAX_LEN, dtype=np.int64)
                inputs[1:] = text[:-1]          # teacher forcing: previous true character

                logits, hiddens = decoder.logits_for(z, inputs)

                # Loss over real characters only. Position 0 is the start token, so targets are
                # the text itself; padding is excluded.
                probs = np.stack([_softmax(lg) for lg in logits])
                grad_logits = probs.copy()
                for t in range(length):
                    grad_logits[t, text[t]] -= 1.0
                losses_here = -np.log(np.clip([probs[t, text[t]] for t in range(length)], 1e-9, 1.0))
                total_loss += float(losses_here.sum())
                counted += length

                # zero-out padding positions
                for t in range(length, MAX_LEN):
                    grad_logits[t, :] = 0.0
                grad_logits /= max(1, length)

                # --- output layer
                grads_wo += np.stack(hiddens).T @ grad_logits
                grads_bo += grad_logits.sum(0)

                # --- BPTT through the recurrence
                dh_next = np.zeros(decoder.h, dtype=np.float32)
                for t in reversed(range(MAX_LEN)):
                    dh = grad_logits[t] @ decoder.wo.T + dh_next
                    # tanh derivative
                    dpre = dh * (1.0 - hiddens[t] ** 2)
                    grads_bh += dpre
                    grads_wx[int(inputs[t])] += dpre
                    prev_h = hiddens[t - 1] if t > 0 else np.tanh(z @ decoder.wz + decoder.bz)
                    grads_wh += np.outer(prev_h, dpre)
                    dh_next = dpre @ decoder.wh.T

                # --- into the initial hidden state and back to the latent
                d_h0 = dh_next * (1.0 - np.tanh(z @ decoder.wz + decoder.bz) ** 2)
                grads_bz += d_h0
                grads_wz += np.outer(z, d_h0)

            # --- Adam
            step += 1
            for k, (p, g) in enumerate(zip(params, [grads_wz, grads_bz, grads_wx,
                                                    grads_wh, grads_bh, grads_wo, grads_bo])):
                m_state[k] = 0.9 * m_state[k] + 0.1 * g
                v_state[k] = 0.999 * v_state[k] + 0.001 * g * g
                mh = m_state[k] / (1 - 0.9 ** step)
                vh = v_state[k] / (1 - 0.999 ** step)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)

            if counted:
                losses.append(total_loss / counted)
        mean = sum(losses) / max(1, len(losses))
        history.append(mean)
        if verbose and (epoch % 2 == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch + 1:2d}  char_loss={mean:.4f}  perplexity={math.exp(min(20, mean)):.1f}",
                  flush=True)
    return history
