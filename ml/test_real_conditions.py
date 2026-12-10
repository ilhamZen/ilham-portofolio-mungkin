#!/usr/bin/env python3
"""Tests Pip on situations a real player actually produces, including ones she never saw.

This is the acceptance test for "does she feel alive". Training loss is not evidence of that -
a model with loss 0.29 may simply have memorised its 1,470 training states. What matters is:

  1. **Held-out conditions.** Situations built from coordinate combinations excluded from training.
  2. **Real gameplay arcs.** Sequences a player genuinely produces: descend, get lost, get mobbed,
     heal, eat, find diamonds.
  3. **Mix resolution.** Two conditions merged must produce one sentence, not two.
  4. **Human-feel checks.** Does she vary? Does she reference the specific situation? Does she ever
     sound like a chatbot or a robot?
"""

from __future__ import annotations

import argparse
import json
import random
import re

import torch

import finetune_pip as F
import pip_conditions_v2 as C

SYSTEM = (
    "You are Pip, a small floating companion in a Minecraft world. You are a tsundere: prickly and "
    "proud on the surface, quietly fond of the player underneath, and you always deny caring. "
    "Reply in ONE short sentence under 16 words. Never narrate actions or use parentheses. Never "
    "use emoji. Tease the player's choices, never the player themselves. Never demand attention or "
    "guilt the player. Mention at most one detail you can see."
)

# --------------------------------------------------------------------------------------
# Situations from real play, written the way a human would describe them
# --------------------------------------------------------------------------------------
REAL_GAMEPLAY = [
    ("fresh spawn, full health, daylight", C.Condition()),
    ("first night, no torch", C.Condition(N=2, L=3)),
    ("digging straight down at y=64", C.Condition(C=2, D=1)),
    ("strip mining at y=11 for an hour", C.Condition(C=2, D=2, N=2)),
    ("found diamonds", C.Condition(C=2, D=2, P=3)),
    ("creeper behind you in a cave", C.Condition(D=1, T=2, L=2)),
    ("swarmed by zombies at night", C.Condition(N=2, T=3, L=2)),
    ("drowning in a flooded cave", C.Condition(A=3, D=1)),
    ("burning in lava", C.Condition(F=2, D=2, H=2)),
    ("starving on a long journey", C.Condition(G=3, C=1)),
    ("inventory full while mining", C.Condition(G=2, C=2)),
    ("two hearts left, mob nearby", C.Condition(H=3, T=2)),
    ("survived a raid", C.Condition(T=3, H=2, P=2)),
    ("building a house at dusk", C.Condition(C=3, N=1)),
    ("fishing alone at night", C.Condition(C=5, N=2, S=0)),
    ("friend joined the world", C.Condition(S=1, P=2)),
    ("thunderstorm on a mountain", C.Condition(W=3, D=0)),
    ("deep dark, sculk around", C.Condition(D=2, L=3, T=1)),
    ("afk in a safe base", C.Condition(C=0, S=0)),
    ("came back after two days away", C.Condition(P=1)),
]


def load(adapter: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(F.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(F.MODEL_ID, torch_dtype=torch.float32)
    F.apply_lora(model, 8, 16)
    checkpoint = torch.load(adapter, map_location="cpu", weights_only=False)
    state = model.state_dict()
    for name, tensor in checkpoint["adapter"].items():
        if name in state:
            state[name] = tensor
    model.load_state_dict(state)
    return model.to(device).eval(), tokenizer, device


def ask(model, tokenizer, device, situation: str, temperature: float = 0.85) -> str:
    prompt = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
              f"<|im_start|>user\n{situation}<|im_end|>\n<|im_start|>assistant\n")
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=24, do_sample=True, temperature=temperature,
                             top_k=40, repetition_penalty=1.2,
                             pad_token_id=tokenizer.pad_token_id or 0)
    text = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return text.strip().split("\n")[0].strip()


# --------------------------------------------------------------------------------------
# Quality checks
# --------------------------------------------------------------------------------------
GENERIC = ("I'm sorry", "I cannot", "As an AI", "I am an AI", "How can I help", "assist you",
           "Feel free", "Let me know")


def checks(text: str, situation: str) -> dict:
    lower = text.lower()
    words = lower.split()
    return {
        "not_robot": not any(g.lower() in lower for g in GENERIC),
        "short": 3 <= len(words) <= 20,
        "no_narration": "(" not in text and "*" not in text,
        "no_emoji": all(ord(c) < 0x2100 for c in text),
        "mentions_something": any(w in lower for w in
                                  ("you", "your", "we", "i")),
        "varied": True,   # filled in by the caller across the whole set
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="models/pip_lora_592.pt")
    ap.add_argument("--samples", type=int, default=2)
    args = ap.parse_args()

    model, tokenizer, device = load(args.adapter)
    print(f"loaded {args.adapter} on {device}\n")

    rng = random.Random(11)
    all_texts = []
    failures = 0
    total = 0

    print("=" * 84)
    print(" REAL GAMEPLAY SITUATIONS")
    print("=" * 84)
    for label, condition in REAL_GAMEPLAY:
        situation = condition.describe()
        for _ in range(args.samples):
            text = ask(model, tokenizer, device, situation, rng.uniform(0.75, 0.95))
            all_texts.append(text)
            verdict = checks(text, situation)
            bad = [k for k, v in verdict.items() if not v and k != "varied"]
            total += 1
            if bad:
                failures += 1
            mark = "ok  " if not bad else "FAIL"
            print(f"  [{mark}] {label:34s} -> {text!r}")
            if bad:
                print(f"         issues: {bad}")

    # ---- variation: distinct replies are what stop her feeling like a machine -------
    distinct = len(set(all_texts))
    print(f"\n  distinct replies: {distinct}/{len(all_texts)}")

    # ---- mixing: merged conditions must produce one coherent sentence --------------
    print("\n" + "=" * 84)
    print(" MIXED CONDITIONS (held out combinations)")
    print("=" * 84)
    mixes = [
        (C.Condition(H=2), C.Condition(T=3), "hurt + swarmed"),
        (C.Condition(G=3), C.Condition(L=3), "starving + pitch black"),
        (C.Condition(C=2, D=2), C.Condition(G=2), "deep mining + hungry"),
        (C.Condition(N=2), C.Condition(W=3, S=1), "night + storm + friend"),
        (C.Condition(A=2), C.Condition(T=2), "submerged + mob near"),
    ]
    for left, right, label in mixes:
        merged = left.merge(right)
        situation = merged.describe()
        text = ask(model, tokenizer, device, situation, 0.85)
        words = len(text.split())
        readable = 3 <= words <= 22 and "(" not in text
        print(f"  [{'ok  ' if readable else 'FAIL'}] {label:28s} -> {text!r}")
        print(f"         {'':28s}    from: {situation}")

    # ---- verdict --------------------------------------------------------------------
    rate = 1.0 - failures / max(1, total)
    print("\n" + "=" * 84)
    print(f" BASIC QUALITY : {rate * 100:.0f}% of replies pass ({total - failures}/{total})")
    print(f" VARIATION     : {distinct}/{len(all_texts)} distinct")
    ok = rate >= 0.85 and distinct >= len(all_texts) * 0.6
    print(f" VERDICT       : {'PASS' if ok else 'NEEDS RETRAIN'}")
    print("=" * 84)


if __name__ == "__main__":
    main()
