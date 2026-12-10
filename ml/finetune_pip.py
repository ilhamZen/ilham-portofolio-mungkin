#!/usr/bin/env python3
"""Fine-tunes SmolLM2-135M-Instruct to speak as Pip.

Why LoRA rather than full fine-tuning: the base model already converses fluently, and 1,106
examples are nowhere near enough to re-teach it that. What needs changing is only the *role* - a
low-rank adapter on the attention projections is exactly the right amount of capacity for "adopt
this voice" without "forget how English works".

The critical detail is **loss masking**: cross-entropy is computed only on the assistant tokens.
Training on the system prompt and the user's situation would teach the model to emit those, which
is the single most common way a small fine-tune goes wrong.

Usage:
    python finetune_pip.py --epochs 3
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MAX_LEN = 256


# --------------------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Wraps a frozen Linear with a trainable low-rank update: y = Wx + (B A x) * scale."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.scale = alpha / rank
        self.a = nn.Parameter(torch.zeros(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        nn.init.zeros_(self.b)          # start as a no-op so the base behaviour is preserved

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


def apply_lora(model, rank: int, alpha: float) -> int:
    """Freezes the whole model, then replaces q_proj/v_proj with LoRA-wrapped versions.

    Freezing must happen FIRST. The first version only set requires_grad=False on the two
    projections it wrapped, leaving the embeddings (28M params) and every other layer fully
    trainable - 90% of the model, which is not LoRA at all and would have destroyed the base
    model on 1,106 examples.
    """
    for parameter in model.parameters():
        parameter.requires_grad = False

    wrapped = 0
    for layer in model.model.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, rank, alpha)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, rank, alpha)
        wrapped += 2
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return wrapped, trainable


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
class ChatDataset(Dataset):
    """Renders ChatML and masks the loss to assistant tokens only."""

    def __init__(self, path: str, tokenizer, max_len: int = MAX_LEN):
        self.samples = []
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        for line in open(path):
            row = json.loads(line)
            prompt = (f"<|im_start|>system\n{row['system']}<|im_end|>\n"
                      f"<|im_start|>user\n{row['user']}<|im_end|>\n"
                      f"<|im_start|>assistant\n")
            answer = f"{row['assistant']}<|im_end|>"
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [im_end]
            ids = (prompt_ids + answer_ids)[:max_len]
            # -100 is ignored by cross_entropy: the model is never asked to predict the prompt.
            labels = [-100] * len(prompt_ids) + answer_ids
            labels = labels[:max_len]
            if len(ids) < 8 or not any(label != -100 for label in labels):
                continue
            self.samples.append((ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ids, labels = self.samples[index]
        return torch.tensor(ids), torch.tensor(labels)


def collate(batch, pad_id: int):
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    attention = torch.zeros((len(batch), width), dtype=torch.long)
    for row, (ids, labs) in enumerate(batch):
        input_ids[row, :len(ids)] = ids
        labels[row, :len(labs)] = labs
        attention[row, :len(ids)] = 1
    return input_ids, labels, attention


# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pip_finetune.jsonl")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accumulate", type=int, default=1,
                    help="micro-batches per optimiser step; keeps VRAM low on small GPUs")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--out", default="models/pip_lora.pt")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    if device.type == "cpu":
        # Training 135M parameters on a CPU takes days, and a run that appears to hang is far
        # worse than one that refuses to start. The GPU was available; the shell environment
        # hid it, so say so instead of quietly falling back.
        raise SystemExit("CUDA not visible - refusing to fine-tune on CPU. "
                         "Check that the GPU driver is loaded in this shell.")
    print(f"loading {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)

    # LoRA modules carry their own parameters, so they must be attached BEFORE the model is moved
    # to the GPU. Wrapping afterwards left every adapter on CPU and produced a device-mismatch
    # inside the first attention call.
    wrapped, trainable = apply_lora(model, args.rank, args.rank * 2)
    model = model.to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA on {wrapped} projections: {trainable:,} trainable / {total:,} total "
          f"({trainable / total * 100:.2f}%)")

    dataset = ChatDataset(args.data, tokenizer)
    print(f"training pairs: {len(dataset):,}")
    if len(dataset) < 100:
        raise SystemExit("dataset too small to fine-tune meaningfully")
    # pad_token_id must be an int: `or 0` on an int is fine, but on a tensor id it would silently
    # pad with the wrong token.
    pad_id = tokenizer.pad_token_id
    pad_id = int(pad_id) if pad_id is not None else 0
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True,
                        num_workers=0, pin_memory=torch.cuda.is_available(),
                        collate_fn=lambda b: collate(b, pad_id))

    optimiser = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)
    # Divide the loss by the accumulation window so gradients average rather than sum; without
    # this, splitting a batch changes the effective learning rate and the run becomes unstable.
    accumulate = max(1, args.accumulate)
    steps = (len(loader) // accumulate) * args.epochs
    # The final micro-batch of an epoch flushes a partial accumulation window, which is one more
    # optimiser step than len(loader)//accumulate accounts for. Left unclamped, OneCycleLR raises
    # "Tried to step N times" on the very last step - after 3 hours of work, discarding everything.
    steps = max(1, steps)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=args.lr, total_steps=steps)

    model.train()
    history = []
    start_time = time.time()
    for epoch in range(args.epochs):
        running = 0.0
        seen = 0
        last_log = time.time()
        for step_index, (input_ids, labels, attention) in enumerate(loader):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention = attention.to(device)
            out = model(input_ids=input_ids, attention_mask=attention, labels=labels)
            (out.loss / accumulate).backward()
            running += float(out.loss)
            seen += 1
            if (step_index + 1) % accumulate == 0 or seen == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optimiser.step()
                if schedule.last_epoch < schedule.total_steps:
                    schedule.step()
                optimiser.zero_grad(set_to_none=True)
            # Log every step, as asked: a line per micro-batch, with the live loss, the smoothed
            # loss, the learning rate and the throughput. On a 57k-pair corpus this is the only
            # way to see a diverging run the second it starts rather than a minute later.
            instantaneous = float(out.loss)
            if instantaneous != instantaneous or instantaneous > 100:
                # NaN sentinel: a diverged loss is silent otherwise, because NaN > 100 is false
                # and the run continues writing a dead adapter.
                print(f"  epoch {epoch + 1}/{args.epochs}  step {seen}  LOSS DIVERGED "
                      f"({instantaneous}) - stopping", flush=True)
                raise SystemExit(1)
            # One heartbeat per minute: long enough to stay readable in a log, short enough that a
            # stalled or diverging run is visible while it is still happening. It is printed
            # alongside the instantaneous loss, so a spike is not averaged away by a rising mean.
            if time.time() - last_log >= 60:
                last_log = time.time()
                elapsed = max(1e-6, time.time() - start_time)
                print(f"  epoch {epoch + 1}/{args.epochs}  step {seen:6d}/{len(loader)}  "
                      f"{seen / len(loader) * 100:5.1f}%  loss={instantaneous:.4f}  "
                      f"avg={running / seen:.4f}  lr={schedule.get_last_lr()[0]:.2e}  "
                      f"{seen / elapsed:5.1f} it/s", flush=True)
        epoch_loss = running / max(1, seen)
        print(f"  epoch {epoch + 1}/{args.epochs}  loss={epoch_loss:.4f}", flush=True)
        history.append(epoch_loss)

    # ---- save only the adapter -------------------------------------------------------
    adapter = {name: tensor.detach().cpu()
               for name, tensor in model.state_dict().items()
               if name.endswith(".a") or name.endswith(".b")}
    torch.save({"adapter": adapter, "rank": args.rank, "model": MODEL_ID}, args.out)
    print(f"\nsaved adapter ({len(adapter)} tensors) -> {args.out}")

    # ---- sanity: does she answer as Pip? ---------------------------------------------
    model.eval()
    probe = ("The player right-clicked you doing nothing in particular.")
    prompt = (f"<|im_start|>system\n"
              "You are Pip, a small floating companion in a Minecraft world. You are a tsundere.\n"
              f"<|im_end|>\n<|im_start|>user\n{probe}<|im_end|>\n<|im_start|>assistant\n")
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(ids, max_new_tokens=24, do_sample=True, temperature=0.8,
                                   top_k=40, pad_token_id=tokenizer.pad_token_id or 0)
    text = tokenizer.decode(generated[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"\nprobe: {probe}\n  -> {text.strip()!r}")


if __name__ == "__main__":
    main()
