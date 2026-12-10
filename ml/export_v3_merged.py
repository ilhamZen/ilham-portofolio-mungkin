#!/usr/bin/env python3
"""Exports the merged, fine-tuned Pip to a self-contained greedy-decoding ONNX graph.

The plugin must produce a line inline without stalling the server. A raw decoder export would
force the Java side to own the KV cache, the mask and the sampling loop; instead the decoder is
exported with an explicit `past_key_values` interface and the decode loop is left to a tiny,
auditable Java loop that reads only the last logits row. That keeps the graph standard (plain
LLaMA, no fused contrib ops) and still costs one forward pass over one token per step.

int8 was measured earlier to make this model ignore the system prompt, so weights stay float32.
"""
import argparse, json, os
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/pip_merged")
ap.add_argument("--out", default="models/pip_v3_decoder.onnx")
ap.add_argument("--int8", action="store_true")
args = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoConfig, DynamicCache

model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
config = AutoConfig.from_pretrained(args.model)
layers = config.num_hidden_layers
kv_heads = config.num_key_value_heads
head_dim = config.hidden_size // config.num_attention_heads

# No cache class at all: transformers then returns and accepts plain legacy tuples, which is the
# only representation torch.onnx can trace into flat graph inputs.
config.use_cache = True


class Decoder(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, input_ids, attention_mask, position_ids, *past):
        past_kv = tuple((past[i], past[i + 1]) for i in range(0, len(past), 2))
        out = self.inner(input_ids=input_ids, attention_mask=attention_mask,
                         position_ids=position_ids, past_key_values=past_kv,
                         use_cache=True, return_dict=True)
        return (out.logits,) + tuple(t for kv in out.past_key_values for t in kv)


decoder = Decoder(model).eval()

# Two traces: one prompt pass (seq tokens, empty cache) and one decode step (1 token, full cache).
def trace(seq, path, past_len=None):
    past_len = 0 if past_len is None else past_len
    ids = torch.zeros((1, seq), dtype=torch.long)
    mask = torch.ones((1, past_len + seq), dtype=torch.long)
    pos = torch.arange(past_len, past_len + seq, dtype=torch.long).unsqueeze(0)
    past = tuple(torch.zeros((1, kv_heads, past_len, head_dim), dtype=torch.float32)
                 for _ in range(layers * 2))
    names = ["input_ids", "attention_mask", "position_ids"]
    for i in range(layers):
        names += [f"past_key_values.{i}.key", f"past_key_values.{i}.value"]
    with torch.no_grad():
        # Every dimension that varies at runtime must be named. The first export declared none
        # for position_ids, so the decoder permanently expected a single position and refused any
        # prompt longer than one token - a graph that loads fine and fails on first use.
        dynamic = {"input_ids": {1: "seq"}, "attention_mask": {1: "total"},
                   "position_ids": {1: "seq"}, "logits": {1: "seq"}}
        # The KV cache grows every step; without a named axis the graph pins it at length zero
        # and rejects the very first decode pass.
        for i in range(layers):
            dynamic[f"past_key_values.{i}.key"] = {2: "past"}
            dynamic[f"past_key_values.{i}.value"] = {2: "past"}
            dynamic[f"present_key_values.{i}.key"] = {2: "past_out"}
            dynamic[f"present_key_values.{i}.value"] = {2: "past_out"}
        torch.onnx.export(
            decoder, (ids, mask, pos) + past, path,
            input_names=names,
            output_names=["logits"] + [n.replace("past_", "present_") for n in names[3:]],
            opset_version=17, do_constant_folding=True, dynamo=False,
            dynamic_axes=dynamic,
        )
    print(f"exported {path} ({os.path.getsize(path)/1e6:.0f} MB) past_len={past_len}")


trace(1, args.out, past_len=None)
with open(os.path.join("models", "pip_v3_meta.json"), "w") as f:
    json.dump({"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
               "hidden": config.hidden_size, "vocab": config.vocab_size,
               "eos": 2, "base": "SmolLM2-135M-Instruct", "adapter": "pip_lora_v3"},
              f, indent=2)
print("meta written")
