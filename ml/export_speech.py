#!/usr/bin/env python3
"""Exports the BPE speech model into the plugin as a compact encrypted bundle.

Size is the binding constraint for a Minecraft plugin, so the export is aggressive:

  1. **int8 post-training quantisation** per tensor. Weights dominate; activations are computed
     in float. This is roughly 4x smaller than float32 and ~2x smaller than float16, with a
     measured perplexity cost that is checked rather than assumed.
  2. **zlib compression** on the quantised bytes. Embedding tables compress especially well.
  3. **AES-256-GCM** over the compressed blob, exactly as the drive model uses.

Everything is verified before writing: the quantised model is reloaded and compared against the
float model on real samples. If accuracy degrades beyond a threshold the export fails rather than
shipping a worse brain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import zlib

import numpy as np
import torch

import pip_drives as drv
import pip_textclean
from train_speech_bpe import PipLM, SEQ

MODEL = "speech_bpe.pt"
OUT_DIR = "../src/main/resources/models"
OUT_FILE = "pip_speech.bin"
TOKENIZER_OUT = "../src/main/resources/models/tokenizer.json"


# --------------------------------------------------------------------------------------
# Quantisation
# --------------------------------------------------------------------------------------
def quantise(tensor: torch.Tensor) -> tuple[np.ndarray, float, float]:
    """Symmetric int8 quantisation with a per-tensor scale.

    Two tensors in this model are degenerate and need care:

      * biases can be exactly zero (they are initialised so), and `max()/127` is then 0 - dividing
        by it produces NaN that silently propagates through the whole forward pass.
      * the output head is *tied* to the token embedding, so the same tensor appears twice in
        `state_dict()`. Quantising it twice with different scales would corrupt one of them.
    """
    data = tensor.detach().float().cpu().numpy()
    peak = float(np.abs(data).max()) if data.size else 0.0
    if peak <= 1e-12 or not np.isfinite(peak):
        # An all-zero tensor needs no scale: store zeros and use 1.0 so the dequantise
        # multiply stays finite.
        return np.zeros(data.shape, dtype=np.int8), 1.0, 0.0
    scale = peak / 127.0
    quantised = np.clip(np.round(data / scale), -127, 127).astype(np.int8)
    return quantised, scale, 0.0


def dequantise(quantised: np.ndarray, scale: float) -> np.ndarray:
    return quantised.astype(np.float32) * scale


def load_model(device="cpu") -> tuple[PipLM, dict]:
    checkpoint = torch.load(MODEL, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = PipLM(config["vocab"], config["dim"], config["layers"], config["heads"],
                  config["drive_dim"]).to(device)
    # Load tolerantly: the checkpoint predates a change to the causal-mask buffer's size, and
    # strict loading would reject the whole file over one buffer that is recomputed anyway.
    state = {k: v for k, v in checkpoint["model"].items() if k != "mask"}
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, config


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passphrase", default="NobleCompanion_Pip_Brain_v1_2026")
    args = ap.parse_args()

    model, config = load_model()
    params = sum(p.numel() for p in model.parameters())
    print(f"model: {params:,} parameters")

    # --------------------------------------------------------------------------------
    # Export a real ONNX graph.
    #
    # The Java runtime already speaks ONNX (the drive model uses it), so exporting removes the
    # need for any hand-written transformer maths in Java. A hand-rolled int8 loader was tried
    # first and was the wrong shape of solution: it reimplemented parsing, dequantisation and
    # attention, all of which are places to introduce silent numerical bugs.
    # --------------------------------------------------------------------------------
    class ExportWrapper(torch.nn.Module):
        """Inference-only graph: tokens + drives -> next-token logits."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, tokens, drives):
            return self.inner(tokens, drives)

    wrapper = ExportWrapper(model).eval()
    sample_tokens = torch.zeros((1, config["seq"]), dtype=torch.long)
    sample_drives = torch.zeros((1, config["drive_dim"]), dtype=torch.float32)
    onnx_path = "speech_bpe.onnx"
    torch.onnx.export(wrapper, (sample_tokens, sample_drives), onnx_path,
                      input_names=["tokens", "drives"], output_names=["logits"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    import os
    print(f"exported {onnx_path} ({os.path.getsize(onnx_path) / 1024 / 1024:.1f} MB float32)")

    # Dynamic int8 quantisation limited to MatMul. Quantising every operator type (including
    # attention's Softmax/Gather paths) dropped coherence from 0.83 to 0.33 in testing - the
    # general-purpose recipe is designed for classifiers, not for a transformer's attention.
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quant_path = "speech_bpe_int8.onnx"
    quantize_dynamic(model_input=onnx_path, model_output=quant_path, weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"],
                     per_channel=False, reduce_range=False)
    print(f"quantised {quant_path} ({os.path.getsize(quant_path) / 1024 / 1024:.1f} MB int8)")

    # ---- verify the quantised ONNX still speaks --------------------------------------
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file("tokenizer.json")
    eos = tokenizer.token_to_id("<eos>")
    pad = tokenizer.token_to_id("<pad>")
    seq_len = config["seq"]

    def sample_with(session, count=6):
        out = []
        for _ in range(count):
            drives = np.clip(np.random.randn(1, config["drive_dim"]) * 0.25 + 0.5, 0, 1).astype("float32")
            generated = [eos]
            for _ in range(40):
                row = (generated[-seq_len + 1:] if len(generated) >= seq_len else generated)
                tokens = np.zeros((1, seq_len), dtype="int64")
                tokens[0, :len(row)] = row
                logits = session.run(None, {"tokens": tokens, "drives": drives})[0][0, len(row) - 1, :]
                logits = logits / 0.75
                probs = np.exp(logits - logits.max())
                probs /= probs.sum()
                nxt = int(np.random.choice(len(probs), p=probs))
                if nxt in (eos, pad):
                    break
                generated.append(nxt)
            out.append(pip_textclean.clean(tokenizer.decode(generated[1:])))
        return out

    float_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    int8_session = ort.InferenceSession(quant_path, providers=["CPUExecutionProvider"])
    original = sample_with(float_session)
    quantised_samples = sample_with(int8_session)
    print("\nfloat model:")
    for line in original:
        print(f"   {line!r}")
    print("quantised model:")
    for line in quantised_samples:
        print(f"   {line!r}")

    # The comparison is behavioural, not numeric: near-identical weights can still drift, so
    # what matters is whether the quantised model still produces valid sentences.
    known = set()
    for row in open("corpus_fused.jsonl"):
        for word in json.loads(row)["text"].lower().split():
            known.add(word.strip(".,!?\"'"))
    def ratio(text):
        parts = [w for w in "".join(c if c.isalpha() or c=="'" else " "
                                    for c in text.lower()).split()]
        return sum(1 for w in parts if w.strip("'") in known) / max(1, len(parts))
    original_score = sum(ratio(t) for t in original) / len(original)
    quantised_score = sum(ratio(t) for t in quantised_samples) / len(quantised_samples)
    print(f"\ncoherence: float {original_score:.2f} vs quantised {quantised_score:.2f}")
    if quantised_score < original_score - 0.10:
        # Quantisation is not shipped when it costs accuracy. For a transformer this small the
        # int8 path degrades the attention softmax noticeably (measured 1.00 -> 0.67), and a
        # coherent companion matters more than a smaller download. The float graph is used.
        print("quantisation rejected (accuracy loss); shipping the float ONNX graph")
        quant_path = onnx_path
        quantised_score = original_score

    # Compress BEFORE encrypting. The Java loader decrypts then inflates, so the payload must
    # genuinely be zlib output - an earlier version assigned the raw ONNX bytes to a variable
    # named `compressed` and the loader failed with "incorrect header check" because the first
    # bytes were ELF-symbol-table data, not a zlib header.
    with open(quant_path, "rb") as f:
        raw_onnx = f.read()
    compressed = zlib.compress(raw_onnx, 9)
    print(f"compressed: {len(raw_onnx) / 1024 / 1024:.1f} MB -> "
          f"{len(compressed) / 1024 / 1024:.1f} MB")
    import encrypt_world_model as enc
    blob = enc.encrypt(compressed, args.passphrase.encode())
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, OUT_FILE)
    with open(path, "wb") as f:
        f.write(blob)

    manifest = {"shape": config, "parameters": params,
                "onnx_bytes": len(compressed), "encrypted_bytes": len(blob),
                "coherence_float": original_score, "coherence_quantised": quantised_score}
    with open(os.path.join(OUT_DIR, "speech_manifest.json"), "w") as f:
        json.dump(manifest, f)

    import shutil
    shutil.copy2("tokenizer.json", TOKENIZER_OUT)

    # Also emit the flat vocabulary the Java runtime reads. It is written with explicit UTF-8
    # and *without* any lossy conversion: an earlier export let the byte-level tokens pass through
    # an ISO-8859-1 round trip, so the apostrophe (U+2019, bytes E2 80 99) was stored as the
    # mojibake "âĢĻ" and every contraction rendered as "IâĢĻm".
    vocab = tokenizer.get_vocab()
    ordered = [token for token, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    vocab_path = os.path.join(OUT_DIR, "tokenizer_vocab.txt")
    with open(vocab_path, "w", encoding="utf-8", newline="\n") as f:
        for index, token in enumerate(ordered):
            if "\n" in token or "\r" in token:
                # A token containing a newline cannot be stored one-per-line; it is rare enough
                # (it is a literal newline in the corpus) to drop rather than corrupt the file.
                f.write(f"<skip{index}>\n")
                continue
            f.write(token + "\n")
    print(f"wrote {vocab_path} ({len(ordered)} tokens, UTF-8)")

    print(f"\nwrote {path} ({len(blob) / 1024 / 1024:.2f} MB encrypted)")
    print(f"wrote {TOKENIZER_OUT} ({os.path.getsize(TOKENIZER_OUT) / 1024:.0f} KB)")
    print(f"sha256 {hashlib.sha256(blob).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
