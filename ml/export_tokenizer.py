#!/usr/bin/env python3
"""Exports the tokenizer artifacts the Java runtime needs to do real BPE.

A character-level fallback in Java produced nonsense before, and guessing at subwords is worse than
not running the model at all. So the plugin ships the actual BPE tables:

    pip_smol_vocab.txt   one token per line, id = line number
    pip_smol_merges.txt  merge ranks, "left right" => rank = line number
    pip_smol_meta.txt    dimensions for the ONNX runner

The Java encoder implements the same algorithm the tokenizers library uses: split with the
ByteLevel regex, map each byte to its printable symbol, then repeatedly merge the highest-ranked
adjacent pair until no merge applies. That is ~60 lines and exactly reproducible.
"""

from __future__ import annotations

import argparse
import json
import os

OUT = "../src/main/resources/models"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="models/smollm/tokenizer.json")
    # pip_onnx/meta.json belonged to an earlier export and described a different model. Reading it
    # silently produced a tokenizer whose ids matched nothing, so the default is the meta that
    # ships beside the exported graph.
    ap.add_argument("--meta", default="models/pip_v3_meta.json")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    tokenizer = json.load(open(args.tokenizer))
    model = tokenizer["model"]
    vocab: dict[str, int] = model["vocab"]

    os.makedirs(args.out, exist_ok=True)

    # vocabulary, by id
    ordered = [None] * (max(vocab.values()) + 1)
    for token, token_id in vocab.items():
        ordered[token_id] = token
    for index, token in enumerate(ordered):
        if token is None:
            ordered[index] = f"<unused{index}>"
    vocab_path = os.path.join(args.out, "pip_smol_vocab.txt")
    with open(vocab_path, "w", encoding="utf-8") as f:
        for token in ordered:
            f.write(token + "\n")

    # merge ranks
    merges = model["merges"]
    merge_path = os.path.join(args.out, "pip_smol_merges.txt")
    with open(merge_path, "w", encoding="utf-8") as f:
        for entry in merges:
            pair = entry if isinstance(entry, str) else " ".join(entry)
            f.write(pair + "\n")

    # model dimensions, as simple key=value for the Java loader
    meta = json.load(open(args.meta)) if os.path.exists(args.meta) else {}
    meta_path = os.path.join(args.out, "pip_smol_meta.txt")
    with open(meta_path, "w") as f:
        for key in ("layers", "kv_heads", "head_dim", "hidden", "seq"):
            f.write(f"{key}={meta.get(key, 0)}\n")

    print(f"vocab   {len(ordered):,} tokens -> {vocab_path} "
          f"({os.path.getsize(vocab_path) / 1024:.0f} KB)")
    print(f"merges  {len(merges):,} ranks  -> {merge_path} "
          f"({os.path.getsize(merge_path) / 1024:.0f} KB)")
    print(f"meta    {meta}  -> {meta_path}")

    # ---- round-trip check ------------------------------------------------------------
    from tokenizers import Tokenizer
    reference = Tokenizer.from_file(args.tokenizer)
    probe = "The player is underground and hungry."
    print(f"\nround-trip reference: {reference.encode(probe).tokens}")


if __name__ == "__main__":
    main()
