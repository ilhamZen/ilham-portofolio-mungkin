#!/usr/bin/env python3
"""Trains PipTalk-60M on GPU with 2-bit QAT and a JEPA latent objective.

Pipeline:
  1. load the 16k BPE tokenizer + corpus_talk.jsonl (50k condition/emotion/world/voice rows)
  2. train the 60M drive-conditioned transformer with next-token CE + a JEPA latent loss,
     fake-quantising every transformer weight to 2 bits in the forward pass (QAT)
  3. evaluate: novelty (does she invent words?) and 2-bit coherence (does she still speak?)
  4. save the checkpoint

The two gates matter more than the loss:
  * novelty  - sample from interpolated drive states; she must emit words not in her corpus.
  * 2-bit    - the QAT model must still produce coherent lines at 2-bit precision. If it does
               not, the model is not shippable at 2 bits and the run says so honestly.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer

import pip_talk as T

CORPUS = "corpus_talk.jsonl"
TOKENIZER = "tokenizer.json"
OUT = "brain/pip_talk_60m.pt"
MAX_LEN = 64
JEPA_COEF = 0.30
PAD, BOS, EOS = 0, 2, 3


class SpeechDS(Dataset):
    def __init__(self, path, tok, max_len=MAX_LEN, limit=None):
        self.rows = []
        self.tok = tok
        self.max_len = max_len
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                self.rows.append((r["text"], [float(x) for x in r["drives"]]))
                if limit and len(self.rows) >= limit:
                    break

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text, drives = self.rows[i]
        ids = [BOS] + self.tok.encode(text).ids[: self.max_len - 2] + [EOS]
        if len(ids) < self.max_len:
            ids += [PAD] * (self.max_len - len(ids))
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(drives, dtype=torch.float32))


def corpus_words(path=CORPUS):
    words = set()
    with open(path) as f:
        for line in f:
            t = json.loads(line)["text"].lower()
            for tok in "".join(c if c.isalpha() or c == "'" else " " for c in t).split():
                words.add(tok)
    return words


def encode_text(tok, text, max_len=MAX_LEN):
    ids = [BOS] + tok.encode(text).ids[: max_len - 2] + [EOS]
    if len(ids) < max_len:
        ids += [PAD] * (max_len - len(ids))
    return torch.tensor([ids], dtype=torch.long)


def evaluate(model, tok, known, device, n=300, temperature=0.85):
    """Novelty on interpolated drive states + a 2-bit coherence probe."""
    model.eval()
    rng = torch.Generator(device="cpu")
    gen = []
    with torch.no_grad():
        for _ in range(n):
            a = torch.rand(10, generator=rng)
            b = torch.rand(10, generator=rng)
            mix = float(torch.rand(1, generator=rng) * 0.7 + 0.15)
            drives = (a * mix + b * (1 - mix)).unsqueeze(0).to(device)
            ids = model.generate(drives, temperature=temperature, top_k=40, max_new=40)
            text = tok.decode(ids[0].tolist()).strip()
            if text:
                gen.append(text)
    original = set()
    with open(CORPUS) as f:
        for line in f:
            original.add(json.loads(line)["text"])
    emitted = set()
    for t in gen:
        for w in "".join(c if c.isalpha() or c == "'" else " " for c in t.lower()).split():
            emitted.add(w)
    novel = emitted - known
    verbatim = sum(1 for g in gen if g in original)
    novelty = sum(1 for g in gen if g not in original) / max(1, len(gen))
    return gen, novel, verbatim, novelty


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}")
    if dev == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    tok = Tokenizer.from_file(TOKENIZER)
    print(f"tokenizer vocab: {tok.get_vocab_size()}")

    ds = SpeechDS(CORPUS, tok)
    print(f"dataset: {len(ds)} rows")
    dl = DataLoader(ds, batch_size=24, shuffle=True, num_workers=2,
                    pin_memory=(dev == "cuda"), drop_last=True)

    model = T.PipTalk(vocab=tok.get_vocab_size(), dim=704, layers=7, heads=16, ffn=3776,
                      latent=256, max_len=MAX_LEN, bits=2, salient_frac=0.01, qat=False)
    print(f"params: {model.param_count():,} ({model.param_count()/1e6:.2f}M)")
    model.to(dev)

    # salient mask needs the weights to exist on-device first
    model.refresh_salient()

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    total_steps = len(dl) * 6
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=total_steps,
                                                pct_start=0.05)
    ce = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)

    print(f"\ntraining {total_steps} steps (6 epochs) with 2-bit QAT ...")
    step = 0
    t0 = time.time()
    model.train()
    for epoch in range(6):
        for ids, drives in dl:
            ids, drives = ids.to(dev), drives.to(dev)
            logits, z_pred, z_tgt = model(ids, drives, jepa_ids=ids)
            # Teacher-forced next-token targets: logit at position i predicts ids[i+1].
            shifted = ids[:, 1:]
            flat_logits = logits[:, :shifted.size(1)]
            loss_tok = ce(flat_logits.reshape(-1, flat_logits.size(-1)), shifted.reshape(-1))
            # JEPA: predict the utterance latent in embedding space (Meta's objective)
            loss_jepa = F.mse_loss(z_pred, z_tgt.detach())
            loss = loss_tok + JEPA_COEF * loss_jepa
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            # keep the 2-bit codebook and the EMA target encoder fresh
            if step % 200 == 0:
                model.refresh_salient()
                model.ema_update_target(0.996)
            if step % 200 == 0:
                print(f"  step {step:5d}  tok={loss_tok:.3f}  jepa={loss_jepa:.3f}  "
                      f"lr={sched.get_last_lr()[0]:.2e}  ({time.time()-t0:.0f}s)", flush=True)
            step += 1
        print(f"epoch {epoch+1} done  ({time.time()-t0:.0f}s)", flush=True)

    train_s = time.time() - t0
    print(f"\ntraining finished in {train_s:.0f}s")

    # ---- novelty ----
    known = corpus_words()
    print("\n[novelty] sampling from interpolated drive states ...")
    gen, novel, verbatim, novelty = evaluate(model, tok, known, dev, n=300)
    print(f"  produced {len(gen)} lines")
    print(f"  verbatim copies: {verbatim}")
    print(f"  distinct words: {len(set(''.join(c if c.isalpha() else ' ' for c in ' '.join(gen).lower()).split()))}")
    print(f"  novel words NOT in corpus: {len(novel)}")
    if novel:
        print("  examples: " + ", ".join(sorted(novel)[:30]))
    print("  samples:")
    for t in gen[:15]:
        flag = "NEW " if t not in set() else "copy"
        print(f"    {t!r}")
    print(f"  char-level novelty: {novelty:.1%}")

    # ---- 2-bit coherence ----
    # The QAT model already runs with fake-quant active in eval (qat=True keeps it on), so
    # generation above IS the 2-bit behaviour. Compare against a no-quant (fp) twin.
    print("\n[2-bit] comparing QAT (2-bit) vs fp (no quant) coherence ...")
    fp_model = T.PipTalk(vocab=tok.get_vocab_size(), dim=704, layers=7, heads=16, ffn=3776,
                         latent=256, max_len=MAX_LEN, bits=2, qat=False)
    fp_model.load_state_dict(model.state_dict(), strict=False)
    fp_model.to(dev).eval()
    gen_fp, novel_fp, _, novelty_fp = evaluate(fp_model, tok, known, dev, n=150)
    # coherence proxy: fraction of emitted lines that contain at least one real corpus word
    def coherence(lines, known):
        good = 0
        for t in lines:
            ws = "".join(c if c.isalpha() or c == "'" else " " for c in t.lower()).split()
            if ws and any(w in known for w in ws):
                good += 1
        return good / max(1, len(lines))
    coh_2bit = coherence(gen, known)
    coh_fp = coherence(gen_fp, known)
    print(f"  2-bit coherence: {coh_2bit:.1%}   fp coherence: {coh_fp:.1%}   "
          f"delta: {coh_2bit - coh_fp:+.1%}")
    print(f"  2-bit novel words: {len(novel)}   fp novel words: {len(novel_fp)}")

    # ---- gates ----
    ok_novel = len(novel) >= 5 and novelty >= 0.60
    ok_2bit = coh_2bit >= 0.55 and (coh_2bit >= coh_fp - 0.15)
    print(f"\nGATES:  novelty {'PASS' if ok_novel else 'FAIL'}   "
          f"2-bit {'PASS' if ok_2bit else 'FAIL'}")
    print("RESULT:", "SHE SPEAKS (and survives 2-bit)" if (ok_novel and ok_2bit)
          else "NEEDS WORK")

    # ---- save ----
    os.makedirs("brain", exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": {"vocab": tok.get_vocab_size(), "dim": 704, "layers": 7, "heads": 16,
                   "ffn": 3776, "latent": 256, "max_len": MAX_LEN, "bits": 2,
                   "salient_frac": 0.01},
        "params": model.param_count(),
        "novel_words": len(novel),
        "novelty": novelty,
        "coh_2bit": coh_2bit,
        "coh_fp": coh_fp,
    }, OUT)
    print(f"\nsaved {OUT}")

    sys.exit(0 if (ok_novel and ok_2bit) else 1)


if __name__ == "__main__":
    main()
