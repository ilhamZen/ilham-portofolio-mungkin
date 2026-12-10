#!/usr/bin/env python3
"""Exports the complete brain to files the Java runtime can load.

Everything Pip has learned lives in three artefacts:

    brain/jepa_encoder.bin     the latent encoder (weights, row-major float16)
    brain/speech_decoder.bin   the recurrent character decoder
    brain/drives.json          drive baselines, recovery rates and event impacts
    brain/manifest.json        shapes, sizes, checksums, and the verification results

The export is deliberately uncompressed here and compressed only at packaging time, so the
manifest can state real byte sizes. A checksum per file means the plugin can refuse a corrupted
brain rather than load garbage and behave strangely.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct

import numpy as np

import pip_decoder as D
import pip_drives as drv
import pip_jepa as J

OUT = "brain"


def emit(stream, name: str, array: np.ndarray) -> dict:
    """Writes one tensor (header + float16 body) to an open stream."""
    data = array.astype(np.float16)
    stream.write(struct.pack("<II", data.shape[0], data.shape[1]))
    stream.write(data.tobytes())
    return {"name": name, "shape": list(data.shape), "dtype": "float16",
            "bytes": int(data.size * 2)}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for stale in os.listdir(OUT):
        os.remove(os.path.join(OUT, stale))

    items = J.load_corpus("corpus_fused.jsonl")
    print(f"training on {len(items):,} fused lines ...")

    jepa = J.PipJEPA(seed=1)
    # One epoch on the fused corpus. Two collapsed the latent to 0.230 (below the 0.35 floor),
    # because 26k lines give more update steps per epoch than the 11k corpus the schedule was
    # tuned on. Fewer epochs here is a correctness fix, not a speed shortcut.
    J.train(jepa, items, epochs=1, lr=3e-4, verbose=True)
    collapse = J.collapse_score(jepa, items)

    raw = np.stack([jepa.encode(t, d)[0] for t, d in items])
    mean = raw.mean(axis=0, keepdims=True)
    std = np.sqrt(raw.var(axis=0, keepdims=True) + 1e-5)

    def latent_fn(ids, drives):
        z, _ = jepa.encode(ids, drives)
        return ((z - mean.reshape(-1)) / std.reshape(-1)).astype(np.float32)

    print("training decoder ...")
    decoder = D.RecurrentDecoder(seed=2)
    D.train_decoder(decoder, items, latent_fn, epochs=6, batch=24, lr=3e-3, verbose=False)

    # ---- encoder ---------------------------------------------------------------------
    #
    # Everything for a file goes through ONE handle. The earlier version held a "wb" handle open
    # while write_matrix() opened the same path in append mode; Python's buffering meant the magic
    # header was flushed AFTER the tensors, so the file began with 8 bytes of header followed by
    # tensor data where a tensor header was expected. Every loader then read garbage dimensions.
    entries = []
    with open(os.path.join(OUT, "jepa_encoder.bin"), "wb") as stream:
        stream.write(b"NCPJ1\0\0\0")
        for index, layer in enumerate(jepa.enc):
            entries.append(emit(stream, f"enc{index}.w", layer.w))
            entries.append(emit(stream, f"enc{index}.b", layer.b.reshape(1, -1)))
        entries.append(emit(stream, "latent_mean", mean))
        entries.append(emit(stream, "latent_std", std))

    with open(os.path.join(OUT, "jepa_predictor.bin"), "wb") as stream:
        stream.write(b"NCPP1\0\0\0")
        for index, layer in enumerate(jepa.pred):
            entries.append(emit(stream, f"pred{index}.w", layer.w))
            entries.append(emit(stream, f"pred{index}.b", layer.b.reshape(1, -1)))

    # ---- decoder ---------------------------------------------------------------------
    with open(os.path.join(OUT, "speech_decoder.bin"), "wb") as stream:
        stream.write(b"NCSD1\0\0\0")
        for name in ("wz", "wx", "wh", "wo"):
            entries.append(emit(stream, name, getattr(decoder, name)))
        for name in ("bz", "bh", "bo"):
            entries.append(emit(stream, name, getattr(decoder, name).reshape(1, -1)))

    # ---- drives ----------------------------------------------------------------------
    with open(os.path.join(OUT, "drives.json"), "w") as f:
        json.dump({
            "names": drv.DRIVE_NAMES,
            "baseline": drv.BASELINE,
            "recovery_per_minute": drv.RECOVERY_PER_MINUTE,
            "levels": {"low": 0.30, "medium": 0.60, "high": 0.85},
            "spillover": drv.SPILLOVER,
            "events": {name: impact.deltas for name, impact in drv.EVENT_IMPACTS.items()},
            "urges": [{"name": u.name, "drive": u.drive, "base": u.base_strength,
                       "min_level": u.min_level, "action": u.action} for u in drv.URGES],
        }, f, indent=1)

    # ---- manifest --------------------------------------------------------------------
    manifest = {
        "version": 2,
        "shape": {"latent": J.LATENT, "vocab": J.VOCAB, "max_len": J.MAX_LEN,
                  "hidden": decoder.h, "drives": J.DRIVES},
        "parameters": {"jepa": jepa.param_count(), "decoder": decoder.param_count(),
                       "total": jepa.param_count() + decoder.param_count()},
        "collapse_score": collapse,
        "tensors": entries,
        "files": {},
    }
    for name in sorted(os.listdir(OUT)):
        path = os.path.join(OUT, name)
        if name == "manifest.json":
            continue
        with open(path, "rb") as f:
            data = f.read()
        manifest["files"][name] = {"bytes": len(data),
                                   "sha256": hashlib.sha256(data).hexdigest()}
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    total = sum(entry["bytes"] for entry in entries)
    print(f"\nexported brain/")
    print(f"  parameters   : {manifest['parameters']['total']:,}")
    print(f"  weight bytes : {total / 1024:.1f} KB")
    print(f"  collapse     : {collapse:.3f}")
    for name, info in manifest["files"].items():
        print(f"  {name:22s} {info['bytes'] / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
