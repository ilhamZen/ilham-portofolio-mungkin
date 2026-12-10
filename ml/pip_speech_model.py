#!/usr/bin/env python3
"""Pip's own voice, offline: a drive-conditioned speech policy.

Why this shape
--------------
Two earlier attempts failed for the same reason. A character model could spell but not plan,
and a word model trained on randomly glued clauses learned the glue. Both drifted mid-sentence
("You again cave that said still me quiet a sad") because the corpus itself had no reliable
next token after an opener.

The corpus is now built from grammar-safe frames (see pip_corpus.py). That makes a different
model the right one: instead of predicting one token at a time and hoping the sentence holds
together, the network chooses **what to say** and the schema decides **how to say it**.

    drives(10) -> frame head      -> which sentence she means   (144 frames)
               -> slot heads      -> the nouns/adjectives in it (17 banks)
               -> opener/tail head-> whether to add a beat      (per register)

Everything sampled from those heads is assembled from a validated template, so every line is a
sentence by construction. The network still decides the mood, the frame, the words in the slots
and the rhythm; it is not a lookup table. Unknown drive states produce new combinations.

The ONNX graph returns one flat logit vector; offsets are in the metadata. Python and Java use
the same schema, the same offsets and the same sampling rule.

Usage
    python pip_corpus.py --count 90000 --out corpus_big.jsonl
    python pip_speech_model.py --data corpus_big.jsonl --epochs 20
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HIDDEN = 128
SLOT_HIDDEN = 64
LABEL_SMOOTH = 0.03
WEIGHTS_FILE = "pip_speech_weights.npz"
META_FILE = "pip_speech_meta.json"
SCHEMA_FILE = "pip_speech_schema.json"


from pip_corpus import _sentence as sentence
  # noqa: E402  (single source of truth)


# --------------------------------------------------------------------------------------
# A two-layer dense head
# --------------------------------------------------------------------------------------
def gelu(z):
    return 0.5 * z * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))


def gelu_grad(z):
    t = np.tanh(0.7978845608 * (z + 0.044715 * z ** 3))
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t ** 2) * 0.7978845608 * (1.0 + 3 * 0.044715 * z ** 2)


class Head:
    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int):
        rng = np.random.default_rng(seed)
        self.p = {
            "W1": (rng.standard_normal((n_in, n_hidden)) * math.sqrt(2.0 / n_in)).astype(np.float32),
            "b1": np.zeros(n_hidden, dtype=np.float32),
            "W2": (rng.standard_normal((n_hidden, n_out)) * math.sqrt(1.0 / n_hidden)).astype(np.float32),
            "b2": np.zeros(n_out, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step = 0

    def forward(self, X):
        z1 = X @ self.p["W1"] + self.p["b1"]
        a1 = gelu(z1)
        z2 = a1 @ self.p["W2"] + self.p["b2"]
        return z2, (X, z1, a1)

    def backward(self, dlogits, cache, lr):
        X, z1, a1 = cache
        g = {}
        g["W2"] = a1.T @ dlogits
        g["b2"] = dlogits.sum(0)
        dz1 = (dlogits @ self.p["W2"].T) * gelu_grad(z1)
        g["W1"] = X.T @ dz1
        g["b1"] = dz1.sum(0)
        norm = math.sqrt(sum(float((v ** 2).sum()) for v in g.values()))
        if norm > 8.0:
            for k in g:
                g[k] *= 8.0 / (norm + 1e-12)
        self.step += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.step)
            vh = self.v[k] / (1 - 0.999 ** self.step)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def probs(self, x):
        logits, _ = self.forward(np.asarray(x, dtype=np.float32).reshape(1, -1))
        z = logits[0] - logits[0].max()
        p = np.exp(z)
        return p / p.sum()

    def save(self, prefix: str) -> dict:
        return {f"{prefix}.{k}": v for k, v in self.p.items()}


def fit(head: Head, X, y, epochs=20, batch=256, lr=3e-3, seed=1, val_split=0.1):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_val = max(1, int(len(X) * val_split))
    val, train_idx = order[:n_val], order[n_val:]
    classes = head.p["b2"].shape[0]
    best = (-1.0, None)
    for epoch in range(epochs):
        lr_e = lr * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs)))
        perm = rng.permutation(len(train_idx))
        for start in range(0, len(perm) - batch + 1, batch):
            sel = train_idx[perm[start:start + batch]]
            logits, cache = head.forward(X[sel])
            z = logits - logits.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            target = np.full_like(p, LABEL_SMOOTH / classes)
            target[np.arange(len(y[sel])), y[sel]] += 1.0 - LABEL_SMOOTH
            head.backward(((p - target) / len(sel)).astype(np.float32), cache, lr_e)
        hits = 0
        for i in range(0, len(val), 4096):
            lg, _ = head.forward(X[val[i:i + 4096]])
            hits += int((lg.argmax(1) == y[val[i:i + 4096]]).sum())
        acc = hits / max(1, len(val))
        if acc > best[0]:
            best = (acc, {k: v.copy() for k, v in head.p.items()})
    if best[1]:
        head.p = best[1]
    return best[0]


# --------------------------------------------------------------------------------------
# Corpus / schema
# --------------------------------------------------------------------------------------
def load_schema(path=SCHEMA_FILE) -> dict:
    with open(path) as f:
        return json.load(f)


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if len(row.get("drives", [])) != 10 or "frame" not in row:
                continue
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# Sampling / realisation
# --------------------------------------------------------------------------------------
def _sample(logits, temperature=1.0, top_k=0, rng=None, banned=()):
    rng = rng or np.random.default_rng()
    z = np.asarray(logits, dtype=np.float64) / max(1e-3, temperature)
    if banned:
        z[list(banned)] = -1e9
    if top_k and 0 < top_k < len(z):
        keep = np.argpartition(z, -top_k)[-top_k:]
        z = np.where(z >= z[keep].min(), z, -1e9)
    z = z - z.max()
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(len(p), p=p))


def realize(schema: dict, frame_id: int, slot_values: dict, opener: int, tail: int) -> str:
    frame = schema["frames"][frame_id]
    register = frame["register"]
    parts = []
    if opener > 0:
        parts.append(sentence(schema["openers"][register][opener - 1]))
    parts.append(sentence(frame["template"].format(**slot_values)))
    if tail > 0:
        parts.append(sentence(schema["tails"][register][tail - 1]))
    return " ".join(parts)


class SpeechPolicy:
    def __init__(self, schema: dict, seed: int = 1):
        self.schema = schema
        self.registers = schema["registers"]
        self.frames = schema["frames"]
        self.banks = schema["slots"]
        self.heads: dict[str, Head] = {}
        self.heads["frame"] = Head(10, HIDDEN, len(self.frames), seed)
        for i, name in enumerate(self.banks):
            self.heads[f"slot:{name}"] = Head(10, SLOT_HIDDEN, len(self.banks[name]), seed + 10 + i)
        for i, register in enumerate(self.registers):
            self.heads[f"opener:{register}"] = Head(
                10, SLOT_HIDDEN, len(schema["openers"][register]) + 1, seed + 100 + i)
            self.heads[f"tail:{register}"] = Head(
                10, SLOT_HIDDEN, len(schema["tails"][register]) + 1, seed + 200 + i)

    def param_count(self) -> int:
        return int(sum(v.size for h in self.heads.values() for v in h.p.values()))

    def train(self, rows, epochs=20):
        X = np.asarray([r["drives"] for r in rows], dtype=np.float32)
        y_frame = np.asarray([r["frame"] for r in rows], dtype=np.int64)
        acc = fit(self.heads["frame"], X, y_frame, epochs=epochs, seed=11)
        print(f"  frame head    {len(self.frames):3d} ways  acc={acc * 100:5.2f}%")
        for i, name in enumerate(self.banks):
            idx = [j for j, r in enumerate(rows) if name in r.get("slots", {})]
            if len(idx) < 2:
                continue
            y = np.asarray([self.banks[name].index(rows[j]["slots"][name]) for j in idx], dtype=np.int64)
            acc = fit(self.heads[f"slot:{name}"], X[idx], y, epochs=epochs, seed=20 + i)
            print(f"  slot {name:12s} {len(self.banks[name]):3d} ways  acc={acc * 100:5.2f}%  n={len(idx):,}")
        for i, register in enumerate(self.registers):
            idx = [j for j, r in enumerate(rows) if r["register"] == register]
            if len(idx) < 2:
                continue
            y_op = np.asarray([rows[j]["opener"] + 1 for j in idx], dtype=np.int64)
            y_tail = np.asarray([rows[j]["tail"] + 1 for j in idx], dtype=np.int64)
            ao = fit(self.heads[f"opener:{register}"], X[idx], y_op, epochs=epochs, seed=40 + i)
            at = fit(self.heads[f"tail:{register}"], X[idx], y_tail, epochs=epochs, seed=60 + i)
            print(f"  {register:8s} opener {ao * 100:5.2f}%  tail {at * 100:5.2f}%")

    def speak(self, drives, temperature=0.9, top_k=48, rng=None,
              opener_prob=0.45, tail_prob=0.30) -> tuple[str, int, dict]:
        rng = rng or np.random.default_rng()
        drives = np.asarray(drives, dtype=np.float32).reshape(1, -1)
        frame_p = self.heads["frame"].probs(drives)
        frame_id = _sample(np.log(frame_p + 1e-12), temperature, top_k, rng)
        frame = self.frames[frame_id]
        register = frame["register"]
        template = frame["template"]

        values = {}
        for name in self.banks:
            if "{" + name + "}" in template:
                p = self.heads[f"slot:{name}"].probs(drives)
                values[name] = self.banks[name][_sample(np.log(p + 1e-12), 1.0, 0, rng)]

        opener = 0
        if rng.random() < opener_prob:
            p = self.heads[f"opener:{register}"].probs(drives)
            opener = _sample(np.log(p + 1e-12), 1.0, 0, rng)
            if opener == 0:
                opener = 0
        tail = 0
        if rng.random() < tail_prob:
            p = self.heads[f"tail:{register}"].probs(drives)
            tail = _sample(np.log(p + 1e-12), 1.0, 0, rng)
            if tail == 0:
                tail = 0

        text = realize(self.schema, frame_id, values, opener, tail)
        return text, frame_id, {"register": register, "opener": opener, "tail": tail, "slots": values}

    # ---- persistence ------------------------------------------------------------------
    def save(self, path=WEIGHTS_FILE):
        arrays = {}
        for name, head in self.heads.items():
            arrays.update(head.save(name))
        np.savez(path, **arrays)

    def load(self, path=WEIGHTS_FILE):
        blob = np.load(path)
        for name, head in self.heads.items():
            for k in head.p:
                head.p[k] = blob[f"{name}.{k}"].astype(np.float32)
        return self


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def eval_drives(rows, n, rng):
    holdout = rows[-max(80, len(rows) // 8):]
    out = []
    for _ in range(n):
        a = np.asarray(holdout[int(rng.integers(len(holdout)))]["drives"], dtype=np.float32)
        b = np.asarray(holdout[int(rng.integers(len(holdout)))]["drives"], dtype=np.float32)
        mix = float(rng.uniform(0.15, 0.85))
        out.append(np.clip(a * mix + b * (1 - mix) + rng.normal(0, 0.05, 10), 0, 1).astype(np.float32))
    return out


def evaluate(policy: SpeechPolicy, rows, n=400, seed=2024):
    rng = np.random.default_rng(seed)
    drives = eval_drives(rows, n, rng)
    corpus = {r["text"] for r in rows}
    lines, registers = [], []
    for d in drives:
        text, _, info = policy.speak(d, rng=rng)
        if text:
            lines.append(text)
            registers.append(info["register"])

    unique = len(set(lines))
    novel = sum(1 for line in lines if line not in corpus)
    from collections import Counter
    reg_counts = Counter(registers)
    print(f"\n  generated {len(lines)} lines from unseen drive states")
    print(f"  distinct                  : {unique}/{len(lines)}")
    print(f"  not a corpus line         : {novel}/{len(lines)} ({novel / max(1, len(lines)):.1%})")
    print("  mood mix:", dict(reg_counts.most_common()))
    print("  samples:")
    for text in lines[:14]:
        print(f"    {text!r}")

    # Two opposite temperaments must not say the same things.
    resentful = np.zeros(10, dtype=np.float32)
    resentful[[0, 1, 4, 5]] = [0.05, 0.15, 0.10, 0.10]
    resentful[[3, 7]] = [0.95, 0.90]
    devoted = np.zeros(10, dtype=np.float32)
    devoted[[0, 1, 5]] = [0.95, 0.90, 0.80]
    devoted[[3, 7]] = [0.05, 0.10]
    rng2 = np.random.default_rng(seed + 1)
    a = [policy.speak(resentful, rng=rng2)[0] for _ in range(6)]
    b = [policy.speak(devoted, rng=rng2)[0] for _ in range(6)]
    overlap = len(set(a) & set(b))
    print("\n  mood check:")
    print("    resentful :", " | ".join(a[:4]))
    print("    devoted   :", " | ".join(b[:4]))
    print(f"    identical lines across moods: {overlap}/6")

    ok = (unique / max(1, len(lines)) >= 0.5 and overlap < 3)
    print(f"\n  VERDICT: {'SHE SPEAKS' if ok else 'NOT YET'} "
          f"(distinct >=50%: {unique / max(1, len(lines)) >= 0.5}, "
          f"mood changes her: {overlap < 3})")
    return ok, {"generated": len(lines), "distinct_ratio": unique / max(1, len(lines)),
                "novel": novel, "mood_overlap": overlap,
                "registers": dict(reg_counts)}


# --------------------------------------------------------------------------------------
# ONNX: one flat logit vector, one entry per head (offsets in metadata)
# --------------------------------------------------------------------------------------
def export_onnx(policy: SpeechPolicy, path: str) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, inits, parts = [], [], []
    for idx, (name, head) in enumerate(policy.heads.items()):
        tag = f"h{idx}"
        # GELU must be exported as the SAME tanh approximation the numpy trainer uses.
        # The first export used erf(x) instead of erf(x/sqrt(2)); the two models agreed on
        # only ~92% of argmaxes, which is a silent train/serve skew.
        nodes += [
            helper.make_node("MatMul", ["drives", f"{tag}_W1"], [f"{tag}_z1"]),
            helper.make_node("Add", [f"{tag}_z1", f"{tag}_b1"], [f"{tag}_z1b"]),
            helper.make_node("Pow", [f"{tag}_z1b", "three"], [f"{tag}_p3"]),
            helper.make_node("Mul", [f"{tag}_p3", "c044715"], [f"{tag}_sc"]),
            helper.make_node("Add", [f"{tag}_z1b", f"{tag}_sc"], [f"{tag}_inner"]),
            helper.make_node("Mul", [f"{tag}_inner", "c7978"], [f"{tag}_scaled"]),
            helper.make_node("Tanh", [f"{tag}_scaled"], [f"{tag}_th"]),
            helper.make_node("Add", [f"{tag}_th", "one"], [f"{tag}_th1"]),
            helper.make_node("Mul", [f"{tag}_z1b", f"{tag}_th1"], [f"{tag}_g"]),
            helper.make_node("Mul", [f"{tag}_g", "half"], [f"{tag}_a1"]),
            helper.make_node("MatMul", [f"{tag}_a1", f"{tag}_W2"], [f"{tag}_z2"]),
            helper.make_node("Add", [f"{tag}_z2", f"{tag}_b2"], [f"{tag}_out"]),
        ]
        inits += [
            numpy_helper.from_array(head.p["W1"], f"{tag}_W1"),
            numpy_helper.from_array(head.p["b1"], f"{tag}_b1"),
            numpy_helper.from_array(head.p["W2"], f"{tag}_W2"),
            numpy_helper.from_array(head.p["b2"], f"{tag}_b2"),
        ]
        parts.append(f"{tag}_out")
    nodes.append(helper.make_node("Concat", parts, ["logits"], axis=1))
    inits += [
        numpy_helper.from_array(np.array([1.0], dtype=np.float32), "one"),
        numpy_helper.from_array(np.array([0.5], dtype=np.float32), "half"),
        numpy_helper.from_array(np.array([3.0], dtype=np.float32), "three"),
        numpy_helper.from_array(np.array([0.044715], dtype=np.float32), "c044715"),
        numpy_helper.from_array(np.array([0.7978845608], dtype=np.float32), "c7978"),
    ]

    head_layout, offset = [], 0
    for name, head in policy.heads.items():
        size = head.p["b2"].shape[0]
        head_layout.append({"name": name, "offset": offset, "size": int(size)})
        offset += int(size)

    graph = helper.make_graph(
        nodes, "pip_speech_policy",
        [helper.make_tensor_value_info("drives", TensorProto.FLOAT, [1, 10])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, offset])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    model.doc_string = "Pip's drive-conditioned speech policy (offline, encrypted in the jar)"
    model.metadata_props.add(key="schema", value=json.dumps(policy.schema, separators=(",", ":")))
    model.metadata_props.add(key="heads", value=json.dumps(head_layout, separators=(",", ":")))
    model.metadata_props.add(key="version", value="2")
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print(f"  exported {path} ({os.path.getsize(path) / 1024:.1f} KB, {offset} logits)")


def quantize_onnx(src: str, dst: str) -> None:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(model_input=src, model_output=dst, weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul"], per_channel=False, reduce_range=False)
    onnx.checker.check_model(onnx.load(dst))
    print(f"  quantised {dst} ({os.path.getsize(dst) / 1024:.1f} KB)")


def verify_onnx(policy: SpeechPolicy, path: str, n=200, seed=9) -> float:
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    # The session's flat output order must match the metadata layout.
    meta = dict(sess.get_modelmeta().custom_metadata_map)
    layout = json.loads(meta["heads"])
    rng = np.random.default_rng(seed)
    agree = total = 0
    for _ in range(n):
        d = rng.uniform(0, 1, 10).astype(np.float32)
        flat = sess.run(None, {"drives": d[None, :]})[0][0]
        for entry in layout:
            logits = flat[entry["offset"]:entry["offset"] + entry["size"]]
            ref, _ = policy.heads[entry["name"]].forward(d[None, :])
            agree += int(int(np.argmax(logits)) == int(np.argmax(ref[0])))
            total += 1
    rate = agree / max(1, total)
    print(f"  ONNX vs numpy head agreement: {rate * 100:.2f}%")
    return rate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="corpus_big.jsonl")
    ap.add_argument("--schema", default=SCHEMA_FILE)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="pip_speech.onnx")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    schema = load_schema(args.schema)
    rows = load_rows(args.data)
    print(f"  corpus: {len(rows):,} lines, {len(schema['frames'])} frames, "
          f"{len(schema['slots'])} slot banks")

    policy = SpeechPolicy(schema, seed=args.seed)
    print(f"  policy: {policy.param_count():,} parameters")

    if args.eval_only:
        policy.load()
        ok, metrics = evaluate(policy, rows)
        print("  metrics:", json.dumps(metrics, indent=2))
        return

    policy.train(rows, epochs=args.epochs)
    policy.save()
    ok, metrics = evaluate(policy, rows)

    export_onnx(policy, args.out)
    # The fp32 graph is the one shipped in the jar: it reproduces the trainer exactly.
    # The int8 copy is produced for size comparisons but is not used at runtime.
    rate = verify_onnx(policy, args.out)
    quantize_onnx(args.out, args.out.replace(".onnx", "_int8.onnx"))
    int8_rate = verify_onnx(policy, args.out.replace(".onnx", "_int8.onnx"))

    with open(META_FILE, "w") as f:
        json.dump({"version": 2, "params": policy.param_count(),
                   "frames": len(schema["frames"]), "slots": len(schema["slots"]),
                   "drives": 10, "onnx_agreement": rate,
                   "onnx_agreement_int8": int8_rate, "shipped": args.out,
                   "eval": metrics}, f, indent=2)

    if not ok:
        print("BELOW TARGET - iterate.", file=sys.stderr)
        sys.exit(1)
    print("Target met: she speaks in her own voice.")


if __name__ == "__main__":
    main()
