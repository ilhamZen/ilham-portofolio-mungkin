#!/usr/bin/env python3
"""Loader for the exported brain, and the reference implementation of the binary format.

The format, per file:

    magic      8 bytes   e.g. b"NCPJ1\\0\\0\\0"
    then, repeated:
        rows   uint32 little-endian
        cols   uint32 little-endian
        data   rows * cols float16 values, row-major

Each matrix carries its own header, so the file is self-describing and a truncated file is
detected (the last tensor would be short) instead of silently producing garbage weights.

A reference loader matters: the Java runtime implements this format independently, and any
disagreement between them shows up here first.
"""

from __future__ import annotations

import json
import struct

import numpy as np

MAGIC = {
    "jepa_encoder.bin": b"NCPJ1\x00\x00\x00",
    "jepa_predictor.bin": b"NCPP1\x00\x00\x00",
    "speech_decoder.bin": b"NCSD1\x00\x00\x00",
}


def load(path: str) -> list[np.ndarray]:
    """Reads a brain file into an ordered list of float32 matrices."""
    with open(path, "rb") as f:
        data = f.read()
    name = path.rsplit("/", 1)[-1]
    magic = MAGIC.get(name)
    if magic is not None:
        if not data.startswith(magic):
            raise ValueError(f"{path}: bad magic {data[:8]!r}")
        pos = 8
    else:
        pos = 0

    out: list[np.ndarray] = []
    while pos < len(data):
        if pos + 8 > len(data):
            raise ValueError(f"{path}: truncated header at byte {pos}")
        rows, cols = struct.unpack("<II", data[pos:pos + 8])
        pos += 8
        count = rows * cols
        if pos + count * 2 > len(data):
            raise ValueError(f"{path}: truncated tensor {len(out)} "
                             f"({rows}x{cols} needs {count * 2} bytes, {len(data) - pos} left)")
        flat = np.frombuffer(data[pos:pos + count * 2], dtype=np.float16).astype(np.float32)
        pos += count * 2
        out.append(flat.reshape(rows, cols))
    return out


class Brain:
    """The exported brain, usable without re-training anything."""

    def __init__(self, folder: str = "brain"):
        self.folder = folder
        with open(f"{folder}/manifest.json") as f:
            self.manifest = json.load(f)

        encoder = load(f"{folder}/jepa_encoder.bin")
        (self.w1, self.b1, self.w2, self.b2, self.mean, self.std) = encoder
        predictor = load(f"{folder}/jepa_predictor.bin")
        (self.pw1, self.pb1, self.pw2, self.pb2) = predictor
        decoder = load(f"{folder}/speech_decoder.bin")
        # Written in order: wz, wx, wh, wo, bz, bh, bo.
        self.dz, self.dx, self.dh, self.dout = decoder[0], decoder[1], decoder[2], decoder[3]
        self.dbz = decoder[4].reshape(-1)
        self.dbh = decoder[5].reshape(-1)
        self.dbo = decoder[6].reshape(-1)

    # ---- latent ----------------------------------------------------------------------
    def encode(self, features: np.ndarray) -> np.ndarray:
        hidden = np.maximum(features @ self.w1 + self.b1, 0.0)
        latent = hidden @ self.w2 + self.b2
        # Standardise, then flatten: the encoder is applied to a single sentence here, but the
        # stored biases carry a leading axis from export, so the result is 2-D until reshaped.
        return ((latent - self.mean.reshape(-1)) / self.std.reshape(-1)).reshape(-1)

    def predict(self, latent: np.ndarray, drives: np.ndarray) -> np.ndarray:
        fed = np.concatenate([latent.reshape(-1), drives.reshape(-1)])
        hidden = np.maximum(fed @ self.pw1 + self.pb1, 0.0)
        return (hidden @ self.pw2 + self.pb2).reshape(-1)

    # ---- speech ----------------------------------------------------------------------
    def speak(self, drives: np.ndarray, alphabet: str, max_len: int = 48,
              temperature: float = 0.8, seed: int = 0) -> str:
        rng = np.random.default_rng(seed)
        hash_block = 12
        features = np.zeros(max_len * hash_block + len(drives), dtype=np.float32)
        features[-len(drives):] = drives
        features /= 4.0

        latent = self.encode(features)
        latent = self.predict(latent, drives)

        hidden = np.tanh(latent @ self.dz + self.dbz)
        previous = 0
        out = []
        for _ in range(max_len):
            hidden = np.tanh(self.dx[previous] + hidden @ self.dh + self.dbh)
            logits = (hidden @ self.dout + self.dbo) / max(1e-3, temperature)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            nxt = int(rng.choice(len(probs), p=probs))
            if nxt == 0:
                break
            ch = alphabet[nxt]
            out.append(ch)
            previous = nxt
            if ch in ".!?" and len(out) > 3:
                break
        return "".join(out).strip()


if __name__ == "__main__":
    import pip_jepa as J

    brain = Brain()
    print(f"loaded brain: {brain.manifest['parameters']['total']:,} parameters, "
          f"collapse {brain.manifest['collapse_score']:.3f}")
    print("\nspeaking straight from brain/*.bin:\n")
    rng = np.random.default_rng(9)
    for _ in range(12):
        drives = np.clip(rng.normal(0.5, 0.25, 10), 0.0, 1.0).astype(np.float32)
        print("   ", repr(brain.speak(drives, J.ALPHABET, seed=int(rng.integers(1 << 30)))))
