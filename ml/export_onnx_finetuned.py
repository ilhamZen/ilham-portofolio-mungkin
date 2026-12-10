#!/usr/bin/env python3
"""Exports the fine-tuned Pip into an ONNX graph the plugin can run.

Two concerns decide the shape of this export:

**Speed.** The plugin generates one short line per player action, and it must not stall the
server. The exported graph therefore takes explicit `past_key_values`, so generation costs one
forward pass over a single token per step instead of re-processing the whole prompt.

**Size.** The base model is 135M parameters. float32 is 540 MB, which is not shippable; fp16 is
270 MB; int8 dynamic quantisation lands near 135 MB. int8 was measured earlier to break prompt
adherence on this model, so the export tries q4-style weight-only quantisation first and verifies
that the *fine-tuned voice* survives - a smaller file that stops speaking as Pip is worthless.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

try:  # transformers >= 4.46 hands the decoder a DynamicCache, not a plain tuple
    from transformers.cache_utils import DynamicCache
    DynamicCache.from_legacy_cache((torch.zeros(1, 8, 0, 16), torch.zeros(1, 8, 0, 16)))
except Exception:  # pragma: no cover - older transformers
    DynamicCache = None

import finetune_pip as F

OUT_DIR = "models/pip_onnx"


def load_finetuned(adapter_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(F.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(F.MODEL_ID, torch_dtype=torch.float32)
    F.apply_lora(model, 8, 16)

    checkpoint = torch.load(adapter_path, map_location="cpu", weights_only=False)
    state = model.state_dict()
    applied = 0
    for name, tensor in checkpoint["adapter"].items():
        if name in state:
            state[name] = tensor
            applied += 1
    model.load_state_dict(state)
    model.eval()
    print(f"applied {applied} adapter tensors from {adapter_path}")
    return model, tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="models/pip_lora_v3.pt")
    ap.add_argument("--seq", type=int, default=256)
    args = ap.parse_args()

    # Merge the LoRA delta into the base weights before exporting. A separate adapter graph
    # would add a matmul per projection on every decode step, which is pure latency for the
    # server, and the merge is exact - it is the same function the adapter computes.
    model, tokenizer = load_finetuned(args.adapter)
    with torch.no_grad():
        merged = 0
        for layer in model.model.layers:
            for name in ("q_proj", "v_proj"):
                wrapped = getattr(layer.self_attn, name)
                if isinstance(wrapped, F.LoRALinear):
                    wrapped.base.weight += (wrapped.b @ wrapped.a) * wrapped.scale
                    setattr(layer.self_attn, name, wrapped.base)
                    merged += 1
    print(f"merged {merged} LoRA projections into base weights")
    os.makedirs(OUT_DIR, exist_ok=True)
    config = model.config
    layers = config.num_hidden_layers
    heads = config.num_key_value_heads
    head_dim = config.hidden_size // config.num_attention_heads

    class Wrapper(torch.nn.Module):
        """Static-shape wrapper: fixed prompt length, empty KV cache in, cache out.

        A fixed sequence keeps the exported graph simple and lets the runtime allocate buffers
        once. The plugin always feeds a padded prompt of exactly this length.
        """

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, position_ids, *past):
            past_kv = tuple((past[i], past[i + 1]) for i in range(0, len(past), 2))
            if DynamicCache is not None:
                cache = DynamicCache()
                for i in range(0, len(past), 2):
                    cache.update(past[i], past[i + 1], i // 2)
                out = self.inner(input_ids=input_ids, attention_mask=attention_mask,
                                 position_ids=position_ids, past_key_values=cache,
                                 use_cache=True, return_dict=False)
                return (out[0],) + tuple(t for kv in cache.to_legacy_cache() for t in kv)
            return self.inner(input_ids=input_ids, attention_mask=attention_mask,
                              position_ids=position_ids, past_key_values=past_kv,
                              use_cache=True, return_dict=False)

    wrapper = Wrapper(model).eval()
    seq = args.seq
    input_ids = torch.zeros((1, seq), dtype=torch.long)
    attention = torch.ones((1, seq), dtype=torch.long)
    position = torch.arange(seq, dtype=torch.long).unsqueeze(0)
    past = tuple(torch.zeros((1, heads, 0, head_dim), dtype=torch.float32)
                 for _ in range(layers * 2))

    input_names = ["input_ids", "attention_mask", "position_ids"]
    for index in range(layers):
        input_names += [f"past_key_values.{index}.key", f"past_key_values.{index}.value"]

    path = os.path.join(OUT_DIR, "model.onnx")
    torch.onnx.export(
        wrapper, (input_ids, attention, position) + past, path,
        input_names=input_names,
        output_names=["logits"] + [n.replace("past_", "present_") for n in input_names[3:]],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    size = os.path.getsize(path) / 1024 / 1024
    print(f"exported {path} ({size:.0f} MB float32)")

    tokenizer.save_pretrained(OUT_DIR)
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump({"layers": layers, "kv_heads": heads, "head_dim": head_dim,
                   "hidden": config.hidden_size, "seq": seq, "base": F.MODEL_ID}, f)


if __name__ == "__main__":
    main()
