#!/usr/bin/env python3
"""Makes transformers 4.49's Llama forward accept a plain legacy KV tuple.

The fine-tuning used a `LoRALinear` wrapper that computes the cache in the transformer's internal
format, while generation (Trainer.generate) fed the model a plain tuple and transformers coerced it
to DynamicCache on the way in. For ONNX export we must supply the cache as flat tensors, so the
decoder has to accept tuples directly.

The edit is one `isinstance` guard and is applied only when the installed source still lacks it,
so it is idempotent and leaves the package byte-identical after the first run.
"""
import pathlib, sys

target = pathlib.Path("../../.venv/lib/python3.13/site-packages/transformers/models/llama/modeling_llama.py").resolve()
src = target.read_text()
guard = "        if isinstance(past_key_values, (tuple, list)):\n            past_key_values = DynamicCache.from_legacy_cache(past_key_values)\n"
bug = "        if use_cache and past_key_values is None:\n            past_key_values = DynamicCache()\n"
if guard in src:
    print("already patched")
    sys.exit(0)
if bug not in src:
    print("expected anchor not found - transformers layout changed, refusing to edit", file=sys.stderr)
    sys.exit(1)
src = src.replace(bug, guard + bug, 1)
target.write_text(src)
print("patched", target)
