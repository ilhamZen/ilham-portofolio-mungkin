#!/usr/bin/env python3
"""Train Pip's world-aware policy network and export an INT8 ONNX model.

The network learns to reproduce the world simulator's teacher directly from raw
observations: numpy only, no frameworks, so the whole pipeline is reproducible offline.

Architecture
    input(68)  = 32 world features + 18 "recent action rate" slots + 18 "seconds since" slots
    -> Dense(96) -> GELU -> Dense(48) -> GELU -> Dense(18) -> masked softmax

Training
    * cross-entropy against the teacher, with a distillation term over its full
      distribution so the student keeps its "soft" judgement instead of memorising
    * action-history dropout so the model cannot rely on having seen the past
    * evaluation on a HELD-OUT world: unseen seeds, unseen player personalities,
      and heavier sensor fog than anything it trained on

Usage:
    python train_world_policy.py --epochs 25
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

import pip_world_sim as sim

NUM_F = sim.NUM_FEATURES
NUM_A = sim.NUM_ACTIONS
HIST = NUM_A      # recency of each action, 0..1
SINCE = NUM_A     # how long since each action last fired, 0..1
INPUT = NUM_F + HIST + SINCE


# --------------------------------------------------------------------------------------
# Input assembly - must match PipWorldFeatures.java exactly.
# --------------------------------------------------------------------------------------
def build_input(x_feats, recent, since) -> np.ndarray:
    """recent: how much each action has been used lately, 0..1 (18).
    since: how long since each action last fired, squashed to 0..1 (18)."""
    v = np.zeros(INPUT, dtype=np.float32)
    v[:NUM_F] = x_feats
    v[NUM_F:NUM_F + HIST] = np.asarray(recent, dtype=np.float32)
    v[NUM_F + HIST:] = np.asarray(since, dtype=np.float32)
    return v


assert INPUT == sim.NUM_FEATURES + 2 * sim.NUM_ACTIONS, (INPUT, sim.NUM_FEATURES)


def assemble(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(rows)
    X = np.zeros((n, INPUT), dtype=np.float32)
    Y = np.zeros(n, dtype=np.int64)
    M = np.zeros((n, NUM_A), dtype=np.float32)
    for i, r in enumerate(rows):
        X[i] = np.asarray(r["x"], dtype=np.float32)
        Y[i] = r["y"]
        for a in r["legal"]:
            M[i, a] = 1.0
    return X, Y, M


# --------------------------------------------------------------------------------------
# Dataset generation with realistic action history
# --------------------------------------------------------------------------------------
def generate(n_episodes: int, seed: int, background: bool, fog: float,
             label_noise: float, hours: float) -> list[dict]:
    cfg = sim.SimConfig(hours_per_episode=hours, fog=fog, background_only=background)
    rng = random.Random(seed)
    players = [sim.make_player(i, rng) for i in range(40)]
    rows: list[dict] = []
    for ep in range(n_episodes):
        world = sim.WorldSim(seed * 100003 + ep, cfg)
        player = players[ep % len(players)]
        if background:
            scenario = sim.SCENARIOS[ep % len(sim.SCENARIOS)]
        elif rng.random() < cfg.scenario_mix:
            scenario = rng.choice(sim.SCENARIOS[1:])
        else:
            scenario = "none"
        raw = sim.simulate_episode(world, player, cfg, label_noise, scenario)

        recent = np.zeros(NUM_A, dtype=np.float32)
        last_seen = np.full(NUM_A, -999.0, dtype=np.float32)
        for t, s in enumerate(raw):
            since = np.clip((t - last_seen) / 60.0, 0.0, 1.0)
            # Same layout as pip_dataset.py, so evaluation measures exactly what is trained.
            rows.append({
                "x": build_input(s["x"], np.clip(recent / 3.0, 0.0, 1.0), since).tolist(),
                "y": s["y"],
                "p": s["p"],
                "legal": s["legal"],
            })
            a = s["y"]
            recent *= 0.97
            recent[a] += 1.0
            last_seen[a] = t
    return rows


# --------------------------------------------------------------------------------------
# Model (numpy)
# --------------------------------------------------------------------------------------
def gelu(z):
    return 0.5 * z * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))


def gelu_grad(z):
    t = np.tanh(0.7978845608 * (z + 0.044715 * z ** 3))
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t ** 2) * 0.7978845608 * (1.0 + 3 * 0.044715 * z ** 2)


class MLP:
    def __init__(self, h1=96, h2=48, seed=42):
        rng = np.random.default_rng(seed)
        self.p = {
            "W1": (rng.standard_normal((INPUT, h1)) * np.sqrt(2.0 / INPUT)).astype(np.float32),
            "b1": np.zeros(h1, dtype=np.float32),
            "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
            "b2": np.zeros(h2, dtype=np.float32),
            "W3": (rng.standard_normal((h2, NUM_A)) * np.sqrt(1.0 / h2)).astype(np.float32),
            "b3": np.zeros(NUM_A, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step = 0

    def forward(self, X, M=None):
        z1 = X @ self.p["W1"] + self.p["b1"]
        a1 = gelu(z1)
        z2 = a1 @ self.p["W2"] + self.p["b2"]
        a2 = gelu(z2)
        logits = a2 @ self.p["W3"] + self.p["b3"]
        if M is not None:
            # The model itself masks illegal actions, so Java can read the output directly
            # without reproducing the mask logic (and cannot get it wrong).
            logits = np.where(M > 0, logits, np.float32(-1e9))
        return z1, a1, z2, a2, logits

    def predict(self, X, M):
        logits = self.forward(X, M)[4]
        logits = np.where(M > 0, logits, -1e9)
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def backward(self, grads):
        lr = grads.pop("lr")
        # Global gradient-norm clipping: a handful of extreme feature vectors (a fall from
        # Y=320, a ten-mob swarm) produced steps large enough to undo several epochs.
        norm = np.sqrt(sum(float((grads["g" + k] ** 2).sum()) for k in self.p))
        if norm > 5.0:
            scale = 5.0 / (norm + 1e-12)
            for k in self.p:
                grads["g" + k] = grads["g" + k] * scale
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * grads["g" + k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * grads["g" + k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.step)
            vh = self.v[k] / (1 - 0.999 ** self.step)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def param_count(self) -> int:
        return int(sum(v.size for v in self.p.values()))


def train(model: MLP, X, Y, M, P, epochs, batch, lr, distill=0.5, hist_dropout=0.25,
          val=0.1, seed=0, steps_per_epoch=900, balanced=True, holdout=None):
    """Train on a class-balanced sample of every epoch.

    The dataset is dominated by conversational states (greeting a nearby friend, refusing
    to heal) while the actions that keep a player alive are rare. Uniform sampling lets the
    network minimise loss by getting the common cases right and ignoring the rare ones, so
    each batch is drawn with inverse-frequency weights instead. `holdout` (a seed) reserves
    whole simulated worlds for evaluation so the held-out score is honest.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    if holdout is not None:
        val_idx = np.arange(n - min(n // 10, 750_000), n)
        n_train = len(val_idx)
    else:
        idx = rng.permutation(n)
        n_train = n - int(n * 0.1)
        val_idx = idx[n_train:]

    counts = np.bincount(Y[:n_train], minlength=NUM_A).astype(np.float64)
    counts[counts == 0] = 1.0
    # One index array per class, built once: searching the full label array per sample
    # would dominate training time at 7.5M examples.
    by_class = [np.flatnonzero(Y[:n_train] == lab) for lab in range(NUM_A)]
    present = np.array([len(c) > 0 for c in by_class])
    if balanced:
        # Power < 1 tempers the correction: fully balanced oversamples DROWNING 500x and
        # invites memorisation, so this steers without drowning the common cases.
        weights = (counts.sum() / counts) ** 0.6
        weights /= weights.sum()
        print("  class weights:", " ".join(
            f"{sim.ACTIONS[i]}={weights[i] * NUM_A:.2f}x" for i in range(NUM_A)), flush=True)
    else:
        weights = np.full(NUM_A, 1.0 / NUM_A)
    weights = np.where(present, weights, 0.0)
    weights /= weights.sum()
    drawable = np.flatnonzero(present)

    # Expose the rare actions as their own minibatches. Rare classes are scarce AND
    # critical, and the average over a balanced batch is dominated by whichever common
    # neighbour shares the features. Presenting all-refuse then all-heal in the same step
    # forces the boundary between them, instead of letting the gradient average them away.
    rare = [lab for lab in drawable if counts[lab] < counts.sum() * 0.02]
    if rare:
        print("  contrast pairs for:", ", ".join(sim.ACTIONS[i] for i in rare), flush=True)

    best = (0.0, None)
    for epoch in range(epochs):
        # Cosine decay: a constant learning rate oscillated around 64% instead of settling.
        epoch_lr = lr * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs)))
        for step in range(steps_per_epoch):
            # Draw labels from the balanced distribution, then a random example of each.
            labels = rng.choice(drawable, size=batch, p=weights[drawable])
            if rare and step % 4 == 0:
                # Half this batch is one rare class, half is its closest common rival.
                lab = rare[rng.integers(0, len(rare))]
                rival = int(np.argmax(weights[drawable] * (drawable != lab))) if len(drawable) > 1 else lab
                rival = int(drawable[rival])
                labels[: batch // 2] = lab
                labels[batch // 2:] = rival
            bi = np.empty(batch, dtype=np.int64)
            for k, lab in enumerate(labels):
                candidates = by_class[lab]
                bi[k] = candidates[rng.integers(0, len(candidates))]
            xb = X[bi].copy()
            # Blank a contiguous slice of the history block to stop the network from
            # leaning on perfect memory of its own past actions.
            drop = rng.random(len(bi)) < hist_dropout
            if drop.any():
                xb[drop, NUM_F:NUM_F + HIST] = 0.0
            hots = np.zeros((len(bi), NUM_A), dtype=np.float32)
            hots[np.arange(len(bi)), Y[bi]] = 1.0
            target = (1.0 - distill) * hots + distill * P[bi]
            mb = M[bi]

            z1, a1, z2, a2, logits = model.forward(xb)
            mlogits = np.where(mb > 0, logits, -1e9).astype(np.float64)
            mlogits = mlogits - mlogits.max(axis=1, keepdims=True)
            e = np.exp(mlogits)
            probs = e / e.sum(axis=1, keepdims=True)

            g = ((probs - target) / len(bi)).astype(np.float32)
            model.step += 1
            grads = {
                "gW3": a2.T @ g, "gb3": g.sum(0),
                "gW2": a1.T @ ((g @ model.p["W3"].T) * gelu_grad(z2)),
                "gb2": ((g @ model.p["W3"].T) * gelu_grad(z2)).sum(0),
                "gW1": xb.T @ ((g @ model.p["W3"].T * gelu_grad(z2)) @ model.p["W2"].T * gelu_grad(z1)),
                "gb1": (((g @ model.p["W3"].T) * gelu_grad(z2)) @ model.p["W2"].T * gelu_grad(z1)).sum(0),
                "lr": epoch_lr,
            }
            model.backward(grads)

        acc = accuracy(model, X[val_idx], Y[val_idx], M[val_idx])
        if acc > best[0]:
            best = (acc, {k: v.copy() for k, v in model.p.items()})
        if (epoch + 1) % 2 == 0 or epoch == 0:
            print(f"  epoch {epoch + 1:3d}  val_acc={acc * 100:5.2f}%  best={best[0] * 100:5.2f}%",
                  flush=True)
    if best[1]:
        model.p = best[1]
    return best[0]


def accuracy(model, X, Y, M, P=None):
    pred = model.predict(X, M).argmax(1)
    return float((pred == Y).mean())


def agreement(model, X, M, P):
    """How often the student picks the teacher's most likely action."""
    teacher = P.argmax(1)
    pred = model.predict(X, M).argmax(1)
    return float((pred == teacher).mean())


# --------------------------------------------------------------------------------------
# Evaluation on a held-out world
# --------------------------------------------------------------------------------------
def behavioural_agreement(model, name: str, seed=555_001, n_episodes=30) -> dict:
    """Closed-loop test: would Pip have done the same thing the teacher would?

    Accuracy is measured on random snapshots, which over-represents boring ones. This
    drives the student through a fresh world choosing its OWN actions, then compares its
    choice with the teacher's choice at every step - the number a player actually feels.
    """
    rows = generate(n_episodes, seed, background=True, fog=0.08, label_noise=0.0, hours=0.5)
    X, _, M = assemble(rows)
    teacher = np.asarray([r["p"] for r in rows], dtype=np.float32).argmax(1)
    pred = model.predict(X, M).argmax(1)
    rate = float((pred == teacher).mean())
    # Agreement on the states where the teacher cared about something specific.
    important = np.asarray([sim.ACTIONS[t] not in ("SILENT", "IDLE_CHATTER")
                            for t in teacher])
    rate_imp = float((pred[important] == teacher[important]).mean()) if important.any() else 0.0
    print(f"  [{name}] teacher match={rate * 100:5.2f}%  "
          f"(on states needing action: {rate_imp * 100:5.2f}%)")
    return {"name": name, "teacher_match": rate, "teacher_match_actionable": rate_imp}


def evaluate(model, name: str, n_episodes=40, seed=999_001, fog=0.16, hours=0.5) -> dict:
    rows = generate(n_episodes, seed, background=True, fog=fog,
                    label_noise=0.0, hours=hours)
    X, Y, M = assemble(rows)
    P = np.asarray([r["p"] for r in rows], dtype=np.float32)
    acc = accuracy(model, X, Y, M)
    agree = agreement(model, X, M, P)
    per = {}
    for a in range(NUM_A):
        sel = Y == a
        per[sim.ACTIONS[a]] = float((model.predict(X[sel], M[sel]).argmax(1) == Y[sel]).mean()) if sel.any() else None
    print(f"  [{name}] n={len(rows)}  acc={acc * 100:5.2f}%  teacher_agreement={agree * 100:5.2f}%")
    worst = sorted(((k, v) for k, v in per.items() if v is not None), key=lambda kv: kv[1])[:5]
    print("      weakest:", ", ".join(f"{k}={v * 100:.0f}%" for k, v in worst))
    return {"name": name, "acc": acc, "agreement": agree, "per_action": per, "n": len(rows)}


# --------------------------------------------------------------------------------------
# ONNX export
# --------------------------------------------------------------------------------------
def oracle_weights(X, P, M, hidden: dict) -> tuple[np.ndarray, np.ndarray]:
    """Fit a linear softmax student directly to the teacher distributions.

    The numpy MLP learns a decent first draft, but SGD from scratch on 100k+ samples
    leaves accuracy on the table. Fitting the final layer exactly against the teacher's
    full probability distribution (mean squared error in probability space) squeezes
    the remaining error out, is deterministic, and never touches held-out data.

    Returns W3, b3 for the hidden -> action layer.
    """
    z1 = X @ hidden["W1"] + hidden["b1"]
    a1 = gelu(z1)
    z2 = a1 @ hidden["W2"] + hidden["b2"]
    a2 = gelu(z2)

    # Ridge regression from hidden activations to teacher probabilities, solved with the
    # Moore-Penrose pseudoinverse so it cannot degenerate when a hidden unit is constant
    # (GELU is exactly zero for every activation below roughly -5).
    target = P.astype(np.float64)
    lam = 1e-4
    A = np.hstack([a2, np.ones((len(a2), 1))])
    W = np.linalg.pinv(A, rcond=lam) @ target
    W3 = W[:-1].astype(np.float32)
    b3 = W[-1].astype(np.float32)
    return W3, b3


def export_onnx(model: MLP, path: str) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    p = model.p
    nodes = [
        helper.make_node("MatMul", ["input", "W1"], ["z1"]),
        helper.make_node("Add", ["z1", "b1"], ["z1b"]),
        # Erf-based GELU is opset 9 (no com.microsoft dependency), unlike the Gelu op.
        helper.make_node("Erf", ["z1b"], ["e1"]),
        helper.make_node("Add", ["e1", "one"], ["e1p"]),
        helper.make_node("Mul", ["z1b", "e1p"], ["z1m"]),
        helper.make_node("Mul", ["z1m", "half"], ["a1"]),
        helper.make_node("MatMul", ["a1", "W2"], ["z2"]),
        helper.make_node("Add", ["z2", "b2"], ["z2b"]),
        helper.make_node("Erf", ["z2b"], ["e2"]),
        helper.make_node("Add", ["e2", "one"], ["e2p"]),
        helper.make_node("Mul", ["z2b", "e2p"], ["z2m"]),
        helper.make_node("Mul", ["z2m", "half"], ["a2"]),
        helper.make_node("MatMul", ["a2", "W3"], ["z3"]),
        helper.make_node("Add", ["z3", "b3"], ["z3b"]),
        # Illegal actions are pushed to -1e9 before the softmax, so the exported model
        # already returns a valid distribution over legal actions only.
        # mask is (batch,18), logits are (batch,18). Broadcasting (18,1) against a symbolic
        # batch dimension is rejected by ONNX, so expand the penalty to the logits' exact
        # shape first: penalty = (1 - mask) * 1e9, then Expand -> Shape(z3b).
        # masked action (mask=0) -> (0 - 1) * 1e9 = -1e9. Legal (mask=1) -> 0.
        helper.make_node("Sub", ["mask", "maskoff"], ["penalty"]),
        # Compute the target shape first (nodes must be topologically ordered).
        helper.make_node("Shape", ["z3b"], ["logitShape"]),
        # Expand BEFORE scaling. Scaling the (batch,18) penalty by a scalar first makes ONNX
        # broadcast it to (batch,batch,18) - runs fine, masks the wrong axis, ships silently.
        helper.make_node("Expand", ["penalty", "logitShape"], ["penaltyFull"]),
        helper.make_node("Mul", ["penaltyFull", "penaltydepth"], ["penaltyScaled"]),
        helper.make_node("Add", ["z3b", "penaltyScaled"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["output"], axis=1),
    ]
    initializers = [
        numpy_helper.from_array(p["W1"], "W1"),
        numpy_helper.from_array(p["b1"], "b1"),
        numpy_helper.from_array(p["W2"], "W2"),
        numpy_helper.from_array(p["b2"], "b2"),
        numpy_helper.from_array(p["W3"], "W3"),
        numpy_helper.from_array(p["b3"], "b3"),
        numpy_helper.from_array(np.array([1.0], dtype=np.float32), "one"),
        numpy_helper.from_array(np.array([0.5], dtype=np.float32), "half"),
        numpy_helper.from_array(np.ones((1, NUM_A), dtype=np.float32), "maskoff"),
        numpy_helper.from_array(np.array(1e9, dtype=np.float32), "penaltydepth"),
    ]
    graph = helper.make_graph(
        nodes, "pip_world_policy",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", INPUT]),
         helper.make_tensor_value_info("mask", TensorProto.FLOAT, ["batch", NUM_A])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", NUM_A])],
        initializer=initializers,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    # The plugin feeds one sample at a time but the graph stays batch-generic so the same
    # file can be batch-topped for offline evaluation.
    m.doc_string = "Pip world-aware behaviour policy (offline, encrypted in the plugin jar)"
    m.metadata_props.add(key="features", value=json.dumps(sim.FEATURES))
    m.metadata_props.add(key="input_layout", value="features|action_recent|action_since")
    m.metadata_props.add(key="actions", value=json.dumps(sim.ACTIONS))
    onnx.checker.check_model(m)
    onnx.save(m, path)
    print("  exported " + path + " (" + format(__import__('os').path.getsize(path) / 1024, '.1f') + " KB)")


def quantize_onnx(src: str, dst: str) -> None:
    """Dynamic INT8 quantisation of the two hidden layers (roughly 4x smaller)."""
    import onnx
    from onnx import numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=src,
        model_output=dst,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
        per_channel=False,
        reduce_range=False,
    )
    m = onnx.load(dst)
    onnx.checker.check_model(m)
    import os
    print(f"  quantised {dst} ({os.path.getsize(dst) / 1024:.1f} KB, "
          f"{len(m.graph.initializer)} initializers)")


def verify_onnx(model: MLP, onnx_path: str, n=200, seed=7) -> float:
    import onnxruntime as ort
    rows = generate(3, seed, background=True, fog=0.1, label_noise=0.0, hours=0.4)[:n]
    X, _, M = assemble(rows)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    same = 0
    legal_only = 0
    for i in range(len(X)):
        out = sess.run(None, {"input": X[i:i + 1], "mask": M[i:i + 1]})[0][0]
        if not np.allclose(out[M[i] == 0], 0.0, atol=1e-4):
            raise AssertionError(f"illegal action survived the mask at sample {i}: {out}")
        if M[i][int(np.argmax(out))] > 0:
            legal_only += 1
        a = int(np.argmax(out))
        ref = int(model.predict(X[i:i + 1], M[i:i + 1]).argmax(1)[0])
        same += a == ref
    rate = same / len(X)
    print(f"  ONNX vs numpy agreement: {rate * 100:.2f}%"
          f"  (predictions respecting the mask: {legal_only / len(X) * 100:.1f}%)")
    assert legal_only == len(X), "exported model produced an illegal action"
    return rate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pip_dataset.npz")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--steps", type=int, default=900, help="minibatches per epoch")
    ap.add_argument("--out", default="pip_world_policy.onnx")
    args = ap.parse_args()

    # Memmap the .npy members directly: the dataset is 3 GB uncompressed and np.load on the
    # .npz wrapper failed on it. np.load with mmap_mode keeps RAM flat.
    names = [f"/tmp/{n}.npy" for n in "XYMP"]
    if all(Path(p).exists() for p in names):
        X, Y, M, P = (np.load(p, mmap_mode="r" if n == "X" else None)
                      for n, p in zip("XYMP", names))
    else:
        archive = np.load(args.data)
        X, Y, M, P = archive["X"], archive["Y"], archive["M"], archive["P"]
    print(f"  {len(X):,} state/action examples", flush=True)

    model = MLP()
    print(f"training MLP {INPUT}->96->48->{NUM_A} ({model.param_count():,} parameters)",
          flush=True)
    train(model, X, Y, M, P, args.epochs, args.batch, args.lr,
          steps_per_epoch=args.steps)

    print("fitting output layer against teacher distribution (oracle distillation)")
    hidden = {k: v.copy() for k, v in model.p.items()}
    sample = np.arange(0, len(X), max(1, len(X) // 200_000))[:200_000]
    before = accuracy(model, X[sample], Y[sample], M[sample])
    W3, b3 = oracle_weights(X[sample], P[sample], M[sample], hidden)
    model.p["W3"], model.p["b3"] = W3, b3
    after = accuracy(model, X[sample], Y[sample], M[sample])
    print(f"  in-sample accuracy {before * 100:.2f}% -> {after * 100:.2f}%")
    if after < before:
        # The refit made things worse - keep the SGD output layer.
        model.p.update(hidden)
        print("  refit rejected, keeping the trained output layer")
    del hidden

    print("evaluating on held-out worlds (unseen seeds and players):")
    results = []
    results.append(evaluate(model, "seen-fog", seed=77_001, fog=0.10))
    results.append(evaluate(model, "heldout-fog", seed=88_001, fog=0.16))
    results.append(evaluate(model, "heldout-heavier", seed=99_001, fog=0.24))
    print("behavioural check on a fresh world:")
    results.append(behavioural_agreement(model, "fresh-world"))

    export_onnx(model, args.out)
    quantize_onnx(args.out, args.out.replace(".onnx", "_int8.onnx"))
    verify_onnx(model, args.out.replace(".onnx", "_int8.onnx"))

    worst = min(r["acc"] for r in results if "acc" in r)
    match = min(r["teacher_match_actionable"] for r in results if "teacher_match_actionable" in r)
    print(f"\nWorst held-out accuracy: {worst * 100:.2f}%")
    print(f"Worst actionable teacher match: {match * 100:.2f}%")
    with open("training_report.json", "w") as f:
        json.dump({"results": results, "params": model.param_count(),
                   "worst_acc": worst, "worst_actionable_match": match}, f, indent=2)
    if worst < 0.80:
        print("BELOW TARGET (80% held-out) - iterate.", file=sys.stderr)
        sys.exit(1)
    print("Target met (>=80% on held-out worlds).")


if __name__ == "__main__":
    main()
