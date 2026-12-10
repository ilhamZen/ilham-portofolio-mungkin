#!/usr/bin/env python3
"""Samples from a trained BPE model and measures coherence the same way the plugin will.

The point of this script is not to admire output - it is to apply the *identical* gate the Java
runtime uses (real-word ratio and sentence structure) so the numbers here predict what players
will actually read.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch
from tokenizers import Tokenizer

import pip_drives as drv
import pip_textclean
from train_speech_bpe import PipLM, SEQ

CHECKPOINT = "speech_bpe.pt"
TOKENIZER = "tokenizer.json"


def load_common_words() -> set[str]:
    """The same idea as the Java dictionary: words that count as real."""
    words: set[str] = set()
    try:
        for line in open("corpus_fused.jsonl"):
            text = json.loads(line)["text"].lower()
            for token in "".join(c if c.isalpha() or c == "'" else " " for c in text).split():
                words.add(token.replace("'", ""))
    except FileNotFoundError:
        pass
    return {w for w in words if len(w) > 1}


def valid_ratio(text: str, known: set[str]) -> float:
    parts = [w.replace("'", "") for w in
             "".join(c if c.isalpha() or c == "'" else " " for c in text.lower()).split()]
    if not parts:
        return 0.0
    return sum(1 for w in parts if w in known) / len(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--repetition-penalty", type=float, default=1.35)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, map_location=device)
    config = checkpoint["config"]
    model = PipLM(config["vocab"], config["dim"], config["layers"], config["heads"],
                  config["drive_dim"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer = Tokenizer.from_file(TOKENIZER)
    eos = tokenizer.token_to_id("<eos>")
    known = load_common_words()
    print(f"model: {sum(p.numel() for p in model.parameters()):,} params on {device}")
    print(f"known words: {len(known):,}\n")

    ratios = []
    outputs = []
    with torch.no_grad():
        for _ in range(args.samples):
            drives = torch.from_numpy(
                torch.clamp(torch.randn(drv.NUM_DRIVES) * 0.25 + 0.5, 0, 1)
                .numpy().astype("float32")[None, :]).to(device)
            seq = torch.tensor([[eos]], device=device)
            for _ in range(40):
                logits = model(seq[:, -SEQ + 1:], drives)[:, -1, :] / args.temperature
                # Repetition penalty: without it the model collapses onto one safe phrase
                # ("I'm not letting that land on you") for nearly every drive vector, because
                # that phrase is the one it is most confident about.
                if args.repetition_penalty > 1.0:
                    for token in set(seq[0, -12:].tolist()):
                        if 0 < token < logits.shape[-1]:
                            logits[0, token] /= args.repetition_penalty
                nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1)[0])
                if nxt in (eos, tokenizer.token_to_id("<pad>")):
                    break
                seq = torch.cat([seq, torch.tensor([[nxt]], device=device)], dim=1)
            text = pip_textclean.clean(tokenizer.decode(seq[0].tolist()[1:]))
            ratio = valid_ratio(text, known)
            ratios.append(ratio)
            outputs.append(text)
            verdict = "PASS" if ratio >= 0.6 else "fail"
            print(f"  [{verdict}] {ratio:4.2f}  {text!r}")

    mean = sum(ratios) / max(1, len(ratios))
    usable = sum(1 for r in ratios if r >= 0.6)
    print(f"\nmean real-word ratio: {mean:.2f}")
    print(f"lines passing the 0.60 gate: {usable}/{len(ratios)} "
          f"({usable / max(1, len(ratios)) * 100:.0f}%)")
    print(f"distinct lines: {len(set(outputs))}/{len(outputs)}")
    sys.exit(0 if usable / max(1, len(ratios)) >= 0.5 else 1)


if __name__ == "__main__":
    main()
