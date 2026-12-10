#!/usr/bin/env python3
"""Contract tests between the trained model, the training harness and the Java plugin.

A silently mismatched feature order or action order is the worst kind of bug here: nothing
crashes, the model just behaves nonsensically. These checks make that impossible to ship.

Run after training:
    python verify_contract.py --model pip_world_policy_int8.onnx --enc ../src/main/resources/models/pip_world_policy.enc
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

import pip_world_sim as sim

ROOT = Path(__file__).resolve().parent
JAVA = ROOT.parent / "src" / "main" / "java" / "dev" / "noblecompanion"


def fail(message: str) -> None:
    print(f"  FAIL  {message}")
    raise SystemExit(1)


def java_enum_actions() -> list[str]:
    source = (JAVA / "ai" / "PipAction.java").read_text()
    body = source[source.index("public enum PipAction {") + len("public enum PipAction {"):]
    body = body[: body.index(";")]
    names = re.findall(r"^\s*([A-Z][A-Z_]+)\s*\(", body, re.MULTILINE)
    return names


def java_features() -> list[str]:
    """Reads the order of `double[] return new double[]{...}` out of WorldSensor.java and
    maps each entry back to the field it reads."""
    source = (JAVA / "ai" / "WorldSensor.java").read_text()
    start = source.index("public double[] features()")
    block = source[start: source.index("};", start)]
    entries = []
    for line in block.splitlines():
        line = line.strip().rstrip(",")
        if not line or line.startswith(("return", "public", "double[]", "};")):
            continue
        line = line.split("//")[0].strip().rstrip(",")
        if line:
            entries.append(line)
    return entries


def check_actions() -> None:
    java = java_enum_actions()
    if java != sim.ACTIONS:
        fail(f"action order mismatch\n    python: {sim.ACTIONS}\n    java:   {java}")
    print(f"  ok    actions match ({len(java)} actions)")


# For each training feature, the Java expression that must produce it. This is the
# authoritative cross-language contract: index N of the vector the plugin sends is index N
# of the vector the model was trained on, with the same scaling.
FEATURE_CONTRACT = {
    "health": "health",
    "health_trend": "healthTrend",
    "stamina": "stamina",
    "stamina_trend": "staminaTrend",
    "hunger": "hunger",
    "plague_stage": "plagueStage / 3.0D",
    "hostiles": "Math.min(1.0D, hostiles / 10.0D)",
    "hostiles_targeting": "Math.min(1.0D, hostilesTargeting / 5.0D)",
    "friend_nearby": "friendNearby ? 1.0D : 0.0D",
    "light_level": "light",
    "y_level": "clamp01((yLevel + 64) / 384.0D)",
    "is_day": "day ? 1.0D : 0.0D",
    "underground": "underground ? 1.0D : 0.0D",
    "air": "air",
    "fall_distance": "fallDistance",
    "on_ground": "onGround ? 1.0D : 0.0D",
    "sprinting": "sprinting ? 1.0D : 0.0D",
    "sneaking": "sneaking ? 1.0D : 0.0D",
    "holding_food": "holdingFood ? 1.0D : 0.0D",
    "transaction_rate": "transactionRate",
    "drops_nearby": "Math.min(1.0D, dropsNearby / 8.0D)",
    "idle_seconds": "idleSeconds",
    "trust": "trust / 100.0D",
    "affection": "affection / 100.0D",
    "respect": "respect / 100.0D",
    "active_hours": "Math.min(1.0D, activeHours / 200.0D)",
    "days_since_friend": "Math.min(1.0D, daysSinceFriend / 7.0D)",
    "milestone_tier": "milestone() / 5.0D",
    "voice_muted": "plagueStage >= 2 ? 1.0D : 0.0D",
    # `has_job` is filled in by PipWorldFeatures, not the sensor.
    "has_job": "0.0D",
    "combat_fitness": "combatFitness()",
    "survival_pressure": "survivalPressure()",
    "trust_vs_danger": "trustVsDanger()",
    "want_to_help": "wantToHelp()",
}


def check_feature_count() -> None:
    entries = java_features()
    if len(entries) != sim.NUM_FEATURES:
        fail(f"WorldSensor emits {len(entries)} features, training used {sim.NUM_FEATURES}")
    expected = [FEATURE_CONTRACT[name] for name in sim.FEATURES]
    for i, (want, got) in enumerate(zip(expected, entries)):
        if want.replace(" ", "") != got.replace(" ", ""):
            fail(f"feature {i} ({sim.FEATURES[i]}): training expects `{want}`, "
                 f"WorldSensor emits `{got}`")
    print(f"  ok    world sensor emits {len(entries)} features in the trained order")


def check_model(model_path: str) -> None:
    import onnx
    import onnxruntime as ort

    meta = {p.key: p.value for p in onnx.load(model_path).metadata_props}
    labels = json.loads(meta["actions"])
    if labels != sim.ACTIONS:
        fail(f"embedded labels differ from the simulator: {labels}")
    features = json.loads(meta["features"])
    if features != sim.FEATURES:
        fail("embedded feature list differs from the simulator")
    print(f"  ok    model metadata matches ({len(features)} features, {len(labels)} actions)")

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inputs = {i.name: i.shape for i in session.get_inputs()}
    outputs = {o.name: o.shape for o in session.get_outputs()}
    if set(inputs) != {"input", "mask"}:
        fail(f"unexpected model inputs: {inputs}")
    if not outputs.get("output"):
        fail(f"unexpected model outputs: {outputs}")
    print(f"  ok    model signature {inputs} -> {outputs}")

    # Behavioural contract: masking must be enforced inside the graph.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, sim.NUM_FEATURES + 2 * sim.NUM_ACTIONS)).astype(np.float32)
    for _ in range(50):
        mask = (rng.random((4, sim.NUM_ACTIONS)) < 0.4).astype(np.float32)
        mask[:, 17] = 1.0                     # SILENT is always legal
        out = session.run(None, {"input": x, "mask": mask})[0]
        illegal = np.abs(out[mask == 0])
        if illegal.size and illegal.max() > 1e-4:
            fail(f"illegal action survived the mask (max {illegal.max():.6f})")
        if not np.allclose(out.sum(axis=1), 1.0, atol=1e-3):
            fail("output is not a probability distribution")
    print("  ok    action mask enforced in 50 randomised checks")


def check_encrypted(enc_path: str, model_path: str, passphrase: str) -> None:
    import encrypt_world_model as enc

    blob = Path(enc_path).read_bytes()
    plain = enc.decrypt(blob, passphrase.encode())
    if plain != Path(model_path).read_bytes():
        fail("decrypted bundle does not equal the ONNX file")
    print(f"  ok    encrypted bundle decrypts to the exact model ({len(blob) / 1024:.1f} KB)")

    tampered = bytearray(blob)
    tampered[64] ^= 0xFF
    try:
        enc.decrypt(bytes(tampered), passphrase.encode())
    except Exception:
        print("  ok    tampered bundle is rejected (GCM tag)")
    else:
        fail("tampered bundle was accepted")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pip_world_policy_int8.onnx")
    ap.add_argument("--enc", default=str(ROOT.parent / "src/main/resources/models/pip_world_policy.enc"))
    ap.add_argument("--passphrase", default="NobleCompanion_Pip_Brain_v1_2026")
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()

    print("contract checks")
    check_actions()
    check_feature_count()
    if not args.skip_model:
        check_model(args.model)
        if Path(args.enc).exists():
            check_encrypted(args.enc, args.model, args.passphrase)
        else:
            print("  skip  no encrypted bundle yet")
    print("\nall contracts hold")


if __name__ == "__main__":
    main()
