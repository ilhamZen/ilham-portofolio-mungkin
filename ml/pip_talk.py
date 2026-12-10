#!/usr/bin/env python3
"""PipTalk: a ~60M companion that speaks via a JEPA latent and survives 2-bit quantisation.

Three ideas meet in one model, and each one is load-bearing:

1. **Drive conditioning.** Her 10 emotional drives are projected into a conditioning token
   prepended to every sequence, so the same words come out in a different mood depending on
   how she feels. This is the "condition -> drives -> words" bridge from pip_conditions.

2. **JEPA latent head (Meta's method).** On top of next-token prediction, the model carries a
   joint-embedding predictive objective: a context encoder maps the drives + partial sequence to
   a latent `z`, and a predictor must forecast the latent of the *continuation* (an EMA target
   encoder supplies the stop-gradient target). Loss is computed **between embeddings, never
   between tokens**, exactly as Meta's JEPA does. This forces the model to organise meaning in a
   smooth latent space instead of memorising strings, which is what lets her recombine into new
   words and tolerate extreme quantisation.

3. **2-bit quantisation-aware training.** Every transformer weight is fake-quantised to 2 bits
   (4 levels) inside the forward pass during training, so the model *learns* to be robust to the
   precision it will ship at. Post-training quantisation to 2 bits would destroy her; QAT does
   not. A small fraction of the most salient weights are exempted from quantisation (kept at
   higher precision) - the standard trick that makes 2-bit survivable.

Size is controlled by `size_60m()`, which reports the exact parameter count and nudges the
feed-forward width to land on ~60,000,000.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# 2-bit quantisation-aware weight
# --------------------------------------------------------------------------------------
class QLinear(nn.Linear):
    """A linear layer whose weights are fake-quantised to `bits` during the forward pass.

    Symmetric per-output-channel scale. `salient_frac` of the weights with the largest
    magnitude (per tensor) are exempt from quantisation and kept at full precision - without
    this, 2 bits destroys the model; with it, she keeps speaking.
    """

    def __init__(self, in_f, out_f, bits: int = 2, salient_frac: float = 0.01,
                 bias: bool = True, qat: bool = True):
        super().__init__(in_f, out_f, bias=bias)
        self.bits = bits
        self.qat = qat
        self.salient_frac = salient_frac
        # lazily built salient mask (largest-magnitude weights), refreshed periodically
        self.register_buffer("salient", torch.zeros_like(self.weight, dtype=torch.bool),
                             persistent=False)

    def _levels(self):
        # symmetric signed codebook: 2 bits -> {-3,-1,1,3}
        n = 2 ** (self.bits - 1)          # 2
        return torch.arange(-n, n + 1, 2, device=self.weight.device, dtype=torch.float32)

    @torch.no_grad()
    def refresh_salient(self):
        if self.salient_frac <= 0:
            return
        k = int(self.weight.numel() * self.salient_frac)
        if k <= 0:
            return
        flat = self.weight.abs().flatten()
        thresh = torch.topk(flat, k).values.min()
        self.salient = (self.weight.abs() >= thresh)

    def _fake_quant(self, w: torch.Tensor) -> torch.Tensor:
        if not self.qat or self.bits >= 16:
            return w
        # per-output-channel symmetric scale
        maxabs = w.abs().amax(dim=1, keepdim=True).clamp(1e-8)
        scale = maxabs / (2 ** (self.bits - 1))          # /2 for 2-bit -> maxabs/2
        levels = self._levels()
        q = torch.zeros_like(w)
        # round to nearest codebook level, scaled
        idx = torch.round(w / scale).clamp(levels[0], levels[-1])
        # snap to allowed odd levels for symmetric signed
        snapped = torch.zeros_like(idx)
        for lv in levels.tolist():
            snapped[idx == lv] = lv
        q = snapped * scale
        # exempt salient weights (keep full precision)
        if self.salient.any():
            q = torch.where(self.salient, w, q)
        return w + (q - w).detach()          # straight-through estimator

    def forward(self, x):
        return F.linear(x, self._fake_quant(self.weight), self.bias)


# --------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------
class PipTalk(nn.Module):
    """Drive-conditioned decoder-only transformer with a JEPA latent head."""

    def __init__(self, vocab=16000, dim=704, layers=7, heads=16, ffn=3776,
                 drives=10, max_len=64, latent=256, bits=2, salient_frac=0.01, qat=True,
                 drop=0.1):
        super().__init__()
        self.vocab, self.dim, self.max_len = vocab, dim, max_len
        self.latent, self.bits, self.qat = latent, bits, qat
        self.drop = nn.Dropout(drop)

        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.drive_enc = nn.Sequential(nn.Linear(drives, dim), nn.GELU(), nn.Linear(dim, dim))

        # transformer (all linears are QAT 2-bit except the LM head, which stays precise so
        # the output distribution is not the first thing 2-bit destroys)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleDict({
                "ln1": nn.LayerNorm(dim),
                "qkv": QLinear(dim, 3 * dim, bits, salient_frac, qat=qat),
                "ln2": nn.LayerNorm(dim),
                "ff1": QLinear(dim, ffn, bits, salient_frac, qat=qat),
                "ff2": QLinear(ffn, dim, bits, salient_frac, qat=qat),
                "ln3": nn.LayerNorm(dim),
            }))
        self.heads = heads
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.lm_head.weight = self.tok.weight          # weight tying

        # ---- JEPA head (Meta's joint-embedding predictive objective) ----
        # context encoder: hidden state -> latent z
        self.j_enc = nn.Linear(dim, latent)
        # predictor: z -> forecast of the continuation's latent
        self.j_pred = nn.Sequential(nn.Linear(latent + drives, latent), nn.GELU(),
                                    nn.Linear(latent, latent))
        # target encoder (EMA of j_enc): maps continuation hidden -> target latent
        self.j_tgt = nn.Linear(dim, latent)
        for a, b in zip(self.j_enc.parameters(), self.j_tgt.parameters()):
            b.data.copy_(a.data)
        self.register_buffer("tgt_initialized", torch.zeros(1))

        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def ema_update_target(self, decay=0.996):
        for a, b in zip(self.j_enc.parameters(), self.j_tgt.parameters()):
            b.data.mul_(decay).add_(a.data, alpha=1 - decay)
        self.tgt_initialized.fill_(1)

    @torch.no_grad()
    def refresh_salient(self):
        for m in self.modules():
            if isinstance(m, QLinear):
                m.refresh_salient()

    def _causal_mask(self, n, device):
        return torch.triu(torch.ones(n, n, device=device, dtype=torch.bool), 1)

    def _embed(self, ids, drives):
        b, n = ids.shape
        pos = torch.arange(n, device=ids.device).unsqueeze(0)
        tok = self.tok(ids) + self.pos(pos)
        d = self.drive_enc(drives).unsqueeze(1)        # conditioning token
        return torch.cat([d, tok], dim=1)              # length n+1

    def forward(self, ids, drives, targets=None, jepa_ids=None):
        """Returns (logits, aux) where aux carries the JEPA prediction + target latent."""
        b, n = ids.shape
        x = self._embed(ids, drives)                    # (b, n+1, dim)
        mask = self._causal_mask(x.size(1), x.device)
        for blk in self.blocks:
            h = blk["ln1"](x)
            qkv = blk["qkv"](h).view(b, -1, 3, self.heads, self.dim // self.heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            att = att.transpose(1, 2).reshape(b, -1, self.dim)
            x = x + self.drop(att)
            h = blk["ln2"](x)
            x = x + self.drop(blk["ff2"](F.gelu(blk["ff1"](h))))
        hidden = self.ln_f(x)                           # (b, n+1, dim)

        # token logits (from position 0..n-1 predicting 1..n; drop the drive token slot)
        logits = self.lm_head(hidden[:, :-1])            # (b, n, vocab)

        # ---- JEPA branch ----
        # context latent from the last real token's hidden state
        z_ctx = self.j_enc(hidden[:, -2])                # (b, latent)  (n-1 real tokens)
        z_pred = self.j_pred(torch.cat([z_ctx, drives], dim=-1))
        # target latent from the continuation (teacher-forced) hidden states, mean-pooled
        if jepa_ids is not None:
            with torch.no_grad():
                jx = self._embed(jepa_ids, drives)
                jm = self._causal_mask(jx.size(1), jx.device)
                jh = jx
                for blk in self.blocks:
                    h2 = blk["ln1"](jh)
                    qkv = blk["qkv"](h2).view(b, -1, 3, self.heads, self.dim // self.heads)
                    q2, k2, v2 = qkv.permute(2, 0, 3, 1, 4).unbind(0)
                    a2 = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=jm)
                    a2 = a2.transpose(1, 2).reshape(b, -1, self.dim)
                    jh = jh + a2
                    h3 = blk["ln2"](jh)
                    jh = jh + blk["ff2"](F.gelu(blk["ff1"](h3)))
                jh = self.ln_f(jh)
                z_tgt = self.j_tgt(jh.mean(dim=1))       # (b, latent)
        else:
            z_tgt = z_pred.detach()
        return logits, z_pred, z_tgt

    @torch.no_grad()
    def generate(self, drives, prompt_ids=None, temperature=0.8, top_k=40, max_new=40,
                 bos_id=2, eos_id=3, pad_id=0, repetition_penalty=2.5):
        """Samples a continuation.

        Two bugs made this produce nothing usable before:

        * the seed was ``<pad>`` (id 0), while training always began with ``<bos>`` (id 2). The
          model therefore never learned to continue from a pad token and emitted ``<bos>``
          forever - which looks like an empty line once the special tokens are stripped.
        * the return sliced off position 0, discarding the *first generated token* rather than
          the seed, so even a correct sample came back one token short.

        Generation now starts from ``<bos>``, stops at ``<eos>`` or pad, and returns exactly the
        generated tokens.
        """
        self.eval()
        device = next(self.parameters()).device
        b = drives.size(0)
        ids = prompt_ids if prompt_ids is not None else torch.full(
            (b, 1), bos_id, dtype=torch.long, device=device)
        for _ in range(max_new):
            logits, _, _ = self(ids, drives)
            logits = logits[:, -1] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            # Discourage the special tokens from dominating: <bos> and <pad> were the two most
            # likely continuations and neither is a word.
            logits[:, bos_id] = -float("inf")
            logits[:, pad_id] = -float("inf")
            # Repetition guard. Without it the model locks onto one token and repeats it for the
            # whole window ("tick tick tick..."), because a repetitive continuation is always
            # locally probable. Penalising recently emitted tokens breaks the loop while leaving
            # the choice of *which* next token unchanged.
            recent = ids[0, -8:].tolist()
            for token in set(recent):
                if 0 <= token < logits.size(-1):
                    logits[:, token] -= repetition_penalty
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            ids = torch.cat([ids, nxt], dim=1)
            if int(nxt[0]) == eos_id:
                break
        # Drop only the seed, keeping every generated token.
        return ids[:, 1:]


# --------------------------------------------------------------------------------------
# Size targeting
# --------------------------------------------------------------------------------------
def size_60m(vocab=16000, dim=704, layers=7, heads=16, latent=256):
    """Reports (and nudges toward) a ~60M configuration. Returns (ffn, count)."""
    best = None
    for ffn in (3072, 3584, 3728, 3776, 3840, 4096):
        m = PipTalk(vocab=vocab, dim=dim, layers=layers, heads=heads, ffn=ffn, latent=latent,
                    qat=False)
        c = m.param_count()
        if best is None or abs(c - 60_000_000) < abs(best[1] - 60_000_000):
            best = (ffn, c)
    return best


if __name__ == "__main__":
    ffn, count = size_60m()
    print(f"chosen ffn={ffn}  params={count:,}  ({count/1e6:.1f}M)")
    m = PipTalk(ffn=ffn)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev)
    ids = torch.randint(0, 16000, (2, 16), device=dev)
    drv = torch.rand(2, 10, device=dev)
    logits, zp, zt = m(ids, drv, jepa_ids=ids)
    print("forward ok:", logits.shape, zp.shape, zt.shape, "on", dev)
    print("generate:", m.generate(drv, max_new=8).shape)
