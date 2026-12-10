#!/usr/bin/env python3
"""Trains Pip's BPE tokenizer: the fix for word fragmentation.

The character-level model produced `fenelco` for "feel" because it has no concept of a word -
it predicts symbols and hopes they cluster into English. BPE fixes this structurally: common
character sequences become single tokens, so "the", "feel", "mining" and "bored" are atomic.

With vocabulary 5000 over a corpus of this size, most words become one or two tokens, and the
model can no longer fragment them mid-syllable.

Output: tokenizer.json (the tokenizers library format) plus a plain-text vocabulary the Java
runtime can load without any dependency.
"""

from __future__ import annotations

import argparse
import json
import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

CORPUS_FILES = ["corpus_ascii.jsonl"]


def gather_texts() -> list[str]:
    texts: list[str] = []
    for path in CORPUS_FILES:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = row.get("text")
                if text and len(text) <= 200:
                    texts.append(text)
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--out", default="tokenizer.json")
    args = ap.parse_args()

    texts = gather_texts()
    print(f"training corpus: {len(texts):,} lines")

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    #
    # ByteLevel alone handles whitespace, and it does so by encoding a leading space as the 'Ġ'
    # glyph, which the ByteLevel decoder restores exactly. An earlier version chained a
    # Whitespace() pre-tokeniser in front, which *discards* the space and records no marker - so
    # every decoded sentence came out with all its words run together ("Iamnotinthemood") even
    # though each token was a correct word. Word-level splitting is now achieved by ByteLevel's
    # own regex, which preserves the boundary in the token itself.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.save(args.out)

    # ---- measure the actual improvement ----------------------------------------------
    test_words = ["feel", "mining", "bored", "tired", "creature", "holding", "stamina",
                  "melts", "lingering", "afraid", "patience", "soulbond"]
    print("\nhow many tokens each word needs (1 = atomic, no fragmentation):")
    fragmented = 0
    for word in test_words:
        encoding = tokenizer.encode(word)
        pieces = encoding.tokens
        if len(pieces) > 1:
            fragmented += 1
        print(f"  {word:12s} {len(pieces)} token(s)  {pieces}")

    sample = ("I am tired. You keep running with no stamina and I keep catching you.")
    print(f"\nsample sentence -> {len(tokenizer.encode(sample).tokens)} tokens")

    # ---- plain text vocab for the Java runtime ---------------------------------------
    vocab = tokenizer.get_vocab()
    ordered = [token for token, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    with open("tokenizer_vocab.txt", "w", encoding="utf-8") as f:
        for token in ordered:
            f.write(token.replace("\n", "\\n").replace("\t", "\\t") + "\n")

    size = os.path.getsize(args.out)
    print(f"\nwrote {args.out} ({size / 1024:.1f} KB) and tokenizer_vocab.txt "
          f"({len(ordered)} tokens)")
    print(f"words still fragmented: {fragmented}/{len(test_words)}")


if __name__ == "__main__":
    main()
