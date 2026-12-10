#!/usr/bin/env python3
"""Trains Pip's speech model with BPE tokenization.

Architecture: a small decoder-only transformer, conditioned on the 10-drive vector.
BPE means the model predicts *words and word-fragments*, not raw characters, which is what
stops it producing "fenelco" for "feel".

    tokens(seq) ──► embedding ──┐
                                ├─► transformer blocks ──► lm head ──► next token
    drives(10) ──► projection ──┘

Size is chosen by --dim/--layers/--heads. The constraint is not RAM (this machine has ~31 GB
free) but the plugin JAR: fp16 weights are 2 bytes per parameter, so 50M params is a ~100 MB
jar. That is already 40x the previous model and far more than this corpus can teach.

Usage:
    python train_speech_bpe.py --target-m 50
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn

import pip_drives as drv

CORPUS = "corpus_ascii.jsonl"
TOKENIZER = "tokenizer.json"
SEQ = 40


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_corpus(path: str, limit: int | None = None):
    texts, drives = [], []
    with open(path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("text") or ""
            vector = row.get("drives")
            if not text or not vector or len(vector) != drv.NUM_DRIVES:
                continue
            texts.append(text)
            drives.append(vector)
            if limit and len(texts) >= limit:
                break
    return texts, np.asarray(drives, dtype=np.float32)


class Batcher:
    """Encodes the corpus once, then serves random sliding windows."""

    def __init__(self, texts, drives, pad_id: int, eos_id: int):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(TOKENIZER)
        self.pad_id = pad_id
        self.eos_id = eos_id
        encoded = self.tokenizer.encode_batch(texts)
        self.ids = []
        for enc in encoded:
            seq = enc.ids[: SEQ - 1] + [eos_id]
            seq = seq + [pad_id] * (SEQ - len(seq))
            self.ids.append(seq)
        self.ids = np.asarray(self.ids, dtype=np.int64)
        self.drives = drives
        self.device_tensors = None

    def batch(self, indices):
        # Tensors are pre-staged on the GPU in `to()`; indexing there avoids the per-step host
        # to device copies that kept the CPU at 98% while the GPU idled.
        if self.device_tensors is not None:
            ids, drives = self.device_tensors
            idx = torch.as_tensor(indices, device=ids.device)
            return ids[idx, :-1], ids[idx, 1:], drives[idx]
        x = self.ids[indices, :-1]
        y = self.ids[indices, 1:]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(self.drives[indices])

    def to(self, device):
        """Uploads the whole corpus once. 26k x 40 int64 is about 8 MB."""
        self.device_tensors = (torch.from_numpy(self.ids).to(device),
                               torch.from_numpy(self.drives).to(device))
        return self


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        y = self.norm1(x)
        attn, _ = self.attn(y, y, y, attn_mask=mask, need_weights=False)
        x = x + self.drop(attn)
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class PipLM(nn.Module):
    def __init__(self, vocab, dim, layers, heads, drive_dim):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(SEQ, dim)
        self.drive = nn.Sequential(nn.Linear(drive_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok.weight      # weight tying halves the parameter count
        self.register_buffer("mask", torch.triu(torch.full((SEQ, SEQ), float("-inf")), 1))

    def forward(self, tokens, drives):
        # Positions must live on the same device as the input. Building the arange on CPU worked
        # only because the whole model used to be CPU-only; on CUDA it fails inside the embedding
        # lookup with "found at least two devices".
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.tok(tokens) + self.pos(positions)
        x = x + self.drive(drives).unsqueeze(1)
        # The causal mask is sliced to the *actual* sequence length. Using a preallocated
        # (SEQ-1) buffer works in training (always full length) but breaks ONNX export, which
        # traces the graph at SEQ and then receives a 31x31 mask against 32x32 attention.
        length = tokens.shape[1]
        mask = self.mask[:length, :length]
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.norm(x))


def count(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-m", type=float, default=50.0,
                    help="approximate parameter budget in millions")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--accumulate", type=int, default=6,
                    help="gradient accumulation steps for small VRAM")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    torch.manual_seed(7)

    # Use the GPU when one is available. A Quadro T1000 is small but it is 20-40x faster than
    # this CPU for transformer work, and the difference decides whether a run takes twenty
    # minutes or two hours. The CPU thread count is still set for the fallback path.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"device: {torch.cuda.get_device_name(0)}")
    else:
        torch.set_num_threads(12)
        print("device: cpu (12 threads)")

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(TOKENIZER)
    vocab = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id("<pad>")
    eos_id = tokenizer.token_to_id("<eos>")

    texts, drives = load_corpus(CORPUS, args.limit)
    print(f"corpus: {len(texts):,} lines, tokenizer vocab {vocab}")
    data = Batcher(texts, drives, pad_id, eos_id)
    data.to(device)

    # Pick dimensions that land near the requested budget.
    best = None
    for dim in (640, 704, 768, 832):
        for layers in (6, 8, 10):
            probe = PipLM(vocab, dim, layers, max(4, dim // 64), drv.NUM_DRIVES)
            size = count(probe)
            if best is None or abs(size - args.target_m * 1e6) < abs(best[0] - args.target_m * 1e6):
                best = (size, dim, layers)
    _, dim, layers = best
    heads = max(4, dim // 64)

    model = PipLM(vocab, dim, layers, heads, drv.NUM_DRIVES).to(device)
    params = count(model)
    print(f"model: dim={dim} layers={layers} heads={heads}")
    print(f"parameters: {params:,} (~{params * 2 / 1e6:.0f} MB fp16)")

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, len(texts) // args.batch)
    total_steps = steps_per_epoch * args.epochs
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)

    started = time.time()
    for epoch in range(args.epochs):
        order = np.random.permutation(len(texts))
        running = 0.0
        count_steps = 0
        for step in range(steps_per_epoch):
            idx = order[step * args.batch:(step + 1) * args.batch]
            if len(idx) < 2:
                continue
            x, y, d = data.batch(idx)
            x, y, d = x.to(device), y.to(device), d.to(device)
            optimiser.zero_grad()
            logits = model(x, d)
            loss = loss_fn(logits.reshape(-1, vocab), y.reshape(-1))
            (loss / args.accumulate).backward()
            if (step + 1) % args.accumulate == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                optimiser.zero_grad(set_to_none=True)
            # The LR schedule advances once per *effective* batch, matching optimiser.step().
            # Calling it per micro-batch ran the schedule 6x too fast and made the run finish its
            # cosine decay long before the weights had converged.
            if (step + 1) % args.accumulate == 0:
                schedule.step()
            running += float(loss.detach())
            count_steps += 1
        mean = running / max(1, count_steps)
        elapsed = time.time() - started
        ppl = math.exp(min(20.0, mean))
        print(f"  epoch {epoch + 1}/{args.epochs}  loss={mean:.4f}  perplexity={ppl:.1f}  "
              f"{elapsed / 60:.1f} min", flush=True)

    torch.save({"model": model.state_dict(),
                "config": {"vocab": vocab, "dim": dim, "layers": layers, "heads": heads,
                           "drive_dim": drv.NUM_DRIVES, "seq": SEQ}},
               "speech_bpe.pt")
    print(f"\nsaved speech_bpe.pt ({params:,} parameters)")

    # ---- sample -----------------------------------------------------------------------
    print("\nsamples:")
    model.eval()
    inv = {i: t for t, i in tokenizer.get_vocab().items()}
    with torch.no_grad():
        for _ in range(8):
            d = torch.from_numpy(np.clip(np.random.normal(0.5, 0.25, drv.NUM_DRIVES),
                                         0, 1).astype(np.float32)[None, :]).to(device)
            seq = torch.tensor([[eos_id]], device=device)
            for _ in range(40):
                logits = model(seq[:, -SEQ + 1:], d)[:, -1, :] / 0.8
                probs = torch.softmax(logits, dim=-1)
                nxt = int(torch.multinomial(probs, 1)[0])
                if nxt == eos_id or nxt == pad_id:
                    break
                seq = torch.cat([seq, torch.tensor([[nxt]], device=device)], dim=1)
            text = tokenizer.decode(seq[0].tolist()[1:])
            print("   ", repr(text.strip()))


if __name__ == "__main__":
    main()
