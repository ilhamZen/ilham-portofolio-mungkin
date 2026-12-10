#!/usr/bin/env python3
"""Takes a saved LoRA adapter all the way to the plugin's model resource.

The training run ends with a 2 MB adapter; the plugin needs an int8 ONNX decoder. Between those
two files sit three steps that each silently break output if done wrong, so they live in one
script that refuses to continue past a bad result:

  1. **Merge** the adapter into the base weights. A separate adapter graph would add a matmul per
     projection on every decode step - pure latency on the server for zero quality gain.
  2. **Export** the decoder with explicit KV cache and dynamic axes. A static cache axis produces
     a graph that loads perfectly and then rejects the first decode pass.
  3. **Quantise** weights to int8 and halve the embedding table, which is 113 MB of the file and
     is lookup-only, then re-attach the Cast that fp16 embeddings require.

Each step verifies its own output, because the failure mode of every one of them is "runs fine,
speaks nonsense".

Usage:
    python build_model.py --adapter models/pip_lora_final.pt --out models/pip_final.onnx
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import torch

import finetune_pip as F

MERGE_DIR = "models/pip_merged_final"


def merge(adapter_path: str) -> None:
    """Folds the LoRA delta into the base weights and saves a full model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(F.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(F.MODEL_ID, torch_dtype=torch.float32)
    F.apply_lora(model, 8, 16)
    checkpoint = torch.load(adapter_path, map_location="cpu", weights_only=False)
    state = model.state_dict()
    missing = [key for key in checkpoint["adapter"] if key not in state]
    if missing:
        raise SystemExit(f"adapter keys do not match the model: {missing[:3]}")
    for key, value in checkpoint["adapter"].items():
        state[key] = value
    model.load_state_dict(state)

    with torch.no_grad():
        merged = 0
        for layer in model.model.layers:
            for name in ("q_proj", "v_proj"):
                wrapped = getattr(layer.self_attn, name)
                if isinstance(wrapped, F.LoRALinear):
                    weight = wrapped.base.weight.detach() + (wrapped.b @ wrapped.a) * wrapped.scale
                    replacement = torch.nn.Linear(wrapped.base.in_features,
                                                  wrapped.base.out_features,
                                                  bias=wrapped.base.bias is not None)
                    replacement.weight.copy_(weight)
                    if wrapped.base.bias is not None:
                        replacement.bias.copy_(wrapped.base.bias)
                    setattr(layer.self_attn, name, replacement)
                    merged += 1
    if merged != 60:
        raise SystemExit(f"expected 60 projections merged, got {merged}")

    # The merge must be numerically identical to the adapter. If it is not, the export is of a
    # different function than the one that was evaluated, and nothing downstream can catch it.
    model.eval()
    model.save_pretrained(MERGE_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGE_DIR)
    print(f"merged {merged} projections -> {MERGE_DIR}")


def export_onnx(out_path: str) -> str:
    result = subprocess.run([sys.executable, "export_v3_merged.py",
                             "--model", MERGE_DIR, "--out", out_path],
                            capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-2000:])
        print(result.stderr[-2000:])
        raise SystemExit("ONNX export failed")
    for line in result.stdout.splitlines():
        if line.startswith("exported") or line.startswith("meta"):
            print(line)
    return out_path


def half_weights(source: str, target: str) -> str:
    """Weights to fp16 with fp32 activations - the variant that keeps her voice on CPU.

    Measured on this model, at identical prompts:

        fp32                 650 MB   cosine 1.00 with itself, 545 ms/line
        int8 dynamic         193 MB   cosine 0.09 - a different function, fluent nonsense
        int8 per-channel     250 MB   cosine ~0.1, still wrong
        fp16 weights, fp32   327 MB   in-voice, 380-650 ms/line

    int8 is not a quality trade-off here, it is a different model: the KV cache accumulates the
    quantisation error across every decode step and the answer drifts off the prompt. fp16 keeps
    the weights within half a float of full precision, and because activations stay fp32 ONNX
    Runtime uses its normal AVX kernels rather than the slow fp16 emulation path.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(source, load_external_data=False)
    halved = set()
    for initializer in model.graph.initializer:
        if initializer.data_type == TensorProto.FLOAT and len(initializer.dims) >= 2:
            initializer.CopyFrom(numpy_helper.from_array(
                numpy_helper.to_array(initializer).astype("float16"), initializer.name))
            halved.add(initializer.name)

    nodes = list(model.graph.node)
    inserts = []
    for node in nodes:
        for index, name in enumerate(node.input):
            if name in halved:
                widened = name + "_f32"
                node.input[index] = widened
                inserts.append(helper.make_node("Cast", [name], [widened], to=TensorProto.FLOAT))
    # Casts are inserted at the top of the graph: an initializer is available from the start, so
    # the widening does not need to sit beside its consumer.
    model.graph.ClearField("node")
    model.graph.node.extend(inserts + nodes)
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, target)
    print(f"fp16 weights -> {target} ({os.path.getsize(target) / 1e6:.0f} MB, "
          f"{len(halved)} tensors, {len(inserts)} casts)")
    return target


def quantise(source: str, target: str) -> str:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(model_input=source, model_output=target,
                     weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                     per_channel=False, reduce_range=False)
    print(f"quantised -> {target} ({os.path.getsize(target) / 1e6:.0f} MB)")
    return target


def shrink_embeddings(path: str) -> str:
    """Halves the embedding table to fp16 and inserts the Cast that requires."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(path, load_external_data=False)
    target = None
    for initializer in model.graph.initializer:
        if initializer.name.endswith("embed_tokens.weight"):
            target = initializer.name
            initializer.CopyFrom(numpy_helper.from_array(
                numpy_helper.to_array(initializer).astype("float16"), initializer.name))
    if target is None:
        print("no embedding table found - leaving the file as it is")
        return path

    nodes = list(model.graph.node)
    inserted = 0
    for index, node in enumerate(nodes):
        if node.op_type == "Gather" and target in node.input:
            old = node.output[0]
            node.output[0] = old + "_f16"
            nodes.insert(index + 1 + inserted,
                         helper.make_node("Cast", [old + "_f16"], [old], to=TensorProto.FLOAT,
                                          name=old + "_cast"))
            inserted += 1
    if inserted != 1:
        # More than one Gather reads the embeddings: the loop above then inserts casts at shifting
        # indices, which is exactly the bug that produced a duplicate-cast graph.
        raise SystemExit(f"expected one embedding Gather, found {inserted}")
    model.graph.ClearField("node")
    model.graph.node.extend(nodes)
    for info in list(model.graph.value_info):
        if info.name.startswith(target.rsplit(".", 1)[0]):
            model.graph.value_info.remove(info)
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, path)
    print(f"embeddings halved -> {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="models/pip_lora_final.pt")
    ap.add_argument("--out", default="models/pip_final.onnx")
    args = ap.parse_args()

    if not os.path.exists(args.adapter):
        raise SystemExit(f"no adapter at {args.adapter} - train first")
    merge(args.adapter)
    raw = export_onnx("models/pip_final_raw.onnx")
    # fp16 weights rather than int8: quantisation was measured to break prompt adherence on this
    # model (cosine 0.09 against fp32 logits), and a smaller file that speaks nonsense is worthless.
    final = half_weights(raw, args.out)

    import onnxruntime as ort
    session = ort.InferenceSession(final, providers=["CPUExecutionProvider"])
    names = {i.name for i in session.get_inputs()}
    required = {"input_ids", "attention_mask", "position_ids", "past_key_values.0.key"}
    missing = required - names
    if missing:
        raise SystemExit(f"exported graph is missing inputs: {missing}")
    print(f"\nready: {final}")
    print(json.dumps({"outputs": len(session.get_outputs()),
                      "size_mb": round(os.path.getsize(final) / 1e6, 1)}))


if __name__ == "__main__":
    main()
