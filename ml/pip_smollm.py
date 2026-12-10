#!/usr/bin/env python3
"""Runs SmolLM2-135M-Instruct through ONNX Runtime with a KV cache.

This replaces the hand-trained tiny model. A 135M instruct-tuned Llama already speaks fluent
English; the only thing it needs is Pip's voice, which is supplied by a system prompt rather than
by fine-tuning - at this size a prompt is enough to fix register, and it costs nothing to change.

The KV cache matters: without it every generated token re-runs the whole prompt, which is O(n²)
and hopeless on a game server. With it, each step is one forward pass over a single new token.
"""

from __future__ import annotations

import json
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_DIR = "models/smollm"

# Pip's voice. Short, prickly, warm underneath, and explicitly told not to be cruel - that is the
# difference between a tsundere and a bully.
SYSTEM_PROMPT = (
    "You are Pip, a small floating companion in a Minecraft world. You are a tsundere: prickly and "
    "proud on the surface, fond of the player underneath, and you always deny caring. "
    "Rules: speak in one short sentence, under 18 words. Never narrate actions. Never use emoji. "
    "Do not insult the player's worth, appearance or intelligence - tease their choices, not them. "
    "Never ask the player to reply. Mention what you can see (health, mobs, light, depth, hunger) only "
    "if it matters right now."
)


class SmolLM:
    def __init__(self, model_dir: str = MODEL_DIR):
        self.session = ort.InferenceSession(f"{model_dir}/model_int8.onnx",
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
        config = json.load(open(f"{model_dir}/config.json"))
        self.layers = config["num_hidden_layers"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config.get("num_key_value_heads", self.heads)
        self.hidden = config["hidden_size"]
        self.head_dim = self.hidden // self.heads
        self.eos = self.tokenizer.token_to_id("<|im_end|>") or self.tokenizer.token_to_id("</s>")

    # ---- chat formatting ------------------------------------------------------------
    def render(self, system: str, user: str) -> str:
        return (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n")

    # ---- generation -----------------------------------------------------------------
    def generate(self, situation: str, max_new: int = 32, temperature: float = 0.8,
                 top_k: int = 40) -> tuple[str, float]:
        """Generates one reply to a described situation. Returns (text, milliseconds)."""
        prompt = self.render(SYSTEM_PROMPT, situation)
        ids = self.tokenizer.encode(prompt).ids
        started = time.perf_counter()

        produced: list[int] = []
        cache: dict[str, np.ndarray] = {}

        for step in range(max_new):
            if step == 0:
                input_ids = np.array([ids], dtype=np.int64)
            else:
                input_ids = np.array([[produced[-1]]], dtype=np.int64)

            total = len(ids) + len(produced)
            attention = np.ones((1, total), dtype=np.int64)
            # Positions must continue from where the cache left off, not restart at 0.
            if step == 0:
                position = np.arange(len(ids), dtype=np.int64)[None, :]
            else:
                position = np.array([[total - 1]], dtype=np.int64)

            feeds = {"input_ids": input_ids, "attention_mask": attention,
                     "position_ids": position}
            for layer in range(self.layers):
                for kind in ("key", "value"):
                    name = f"past_key_values.{layer}.{kind}"
                    empty = np.zeros((1, self.kv_heads, 0, self.head_dim), dtype=np.float32)
                    feeds[name] = cache.get(name, empty)

            outputs = self.session.run(None, feeds)
            logits = outputs[0][0, -1, :]
            # Cache is keyed by the provider's own output names, so a reordering of the graph
            # cannot silently corrupt the state the way positional indexing would.
            cache = {}
            for index in range(self.layers):
                cache[f"past_key_values.{index}.key"] = outputs[1 + index * 2]
                cache[f"past_key_values.{index}.value"] = outputs[2 + index * 2]

            token = self._sample(logits, temperature, top_k)
            if token is None or token == self.eos:
                break
            produced.append(token)
            text = self.tokenizer.decode(produced)
            if text.rstrip().endswith((".", "!", "?")) and len(text) > 14:
                break

        elapsed = (time.perf_counter() - started) * 1000
        text = self.tokenizer.decode(produced).strip()
        # The model occasionally emits its own speaker tag; strip anything non-dialogue.
        for marker in ("<|im_end|>", "<|im_start|>", "assistant", "`"):
            text = text.replace(marker, "")
        return text.strip(), elapsed

    @staticmethod
    def _sample(logits: np.ndarray, temperature: float, top_k: int) -> int | None:
        logits = logits.astype(np.float64) / max(temperature, 1e-5)
        if top_k:
            kth = np.sort(logits)[-top_k]
            logits = np.where(logits < kth, -np.inf, logits)
        logits -= logits.max()
        probs = np.exp(logits)
        total = probs.sum()
        if total <= 0 or not np.isfinite(total):
            return None
        probs /= total
        return int(np.random.choice(len(probs), p=probs))


def main() -> None:
    print("loading SmolLM2-135M-Instruct (int8) ...")
    model = SmolLM()
    print(f"layers={model.layers} heads={model.heads} kv_heads={model.kv_heads} "
          f"hidden={model.hidden}\n")

    situations = [
        "The player right-clicked you doing nothing at all.",
        "The player right-clicked you while at 15% health with three zombies chasing them.",
        "The player right-clicked you deep underground in near-total darkness.",
        "The player right-clicked you after being ignored for two hours.",
        "The player right-clicked you in the middle of a thunderstorm at night.",
        "The player just found diamonds at y=-54.",
        "The player has been standing still for ten minutes.",
        "The player right-clicked you for the thirtieth time in a minute.",
    ]
    for situation in situations:
        text, ms = model.generate(situation)
        print(f"  [{ms:6.0f} ms] {situation[:52]:54s}")
        print(f"            -> {text!r}")


if __name__ == "__main__":
    main()
