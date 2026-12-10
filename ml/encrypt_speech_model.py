#!/usr/bin/env python3
"""Encrypt Pip's speech policy and its grammar schema into one jar resource.

The world model is a single ONNX file. The speech policy needs two things at runtime: the
network (the logits) and the schema (frames, slot banks, openers, tails). Shipping the schema
as loose JSON would leave half the design readable in the jar and could drift from the model.
Both are therefore bundled into one plaintext before encryption:

    uint32 onnx_length | onnx bytes | uint32 schema_length | utf-8 schema text

Schema text is line-oriented so the Java side needs no JSON dependency:

    REG|warm
    FRAME|warm|You're back. I waited on the roof.
    SLOT|place|cave\\triver\\tridge
    OPEN|warm|Hmph.\\tOh.\\tMm.
    TAIL|warm|...Anyway.\\tI mean it.
    HEAD|frame|0|144
    HEAD|slot:place|144|12

Security model is identical to encrypt_world_model.py: AES-256-GCM, PBKDF2-HMAC-SHA256
(200k iterations), random salt and IV per build, the four magic bytes authenticated as AAD.
It stops casual extraction and model swapping; it cannot hide a key from the machine the
plugin runs on, and the README says so.

Usage:
    python encrypt_speech_model.py --model pip_speech.onnx \
        --out ../src/main/resources/models/pip_speech.enc
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct

import onnx
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PASSPHRASE = b"NobleCompanion_Pip_Brain_v1_2026"
SALT_LEN = 16
IV_LEN = 12
HEADER = b"NCSP"      # NobleCompanion Speech Policy
VERSION = 1
ITERATIONS = 200_000


def derive_key(passphrase: bytes, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", passphrase, salt, ITERATIONS, dklen=32)


def encrypt(plaintext: bytes, passphrase: bytes) -> bytes:
    salt = os.urandom(SALT_LEN)
    iv = os.urandom(IV_LEN)
    key = derive_key(passphrase, salt)
    ciphertext = AESGCM(key).encrypt(iv, plaintext, HEADER)
    return HEADER + struct.pack(">BB", VERSION, 1) + salt + iv + ciphertext


def decrypt(blob: bytes, passphrase: bytes) -> bytes:
    if not blob.startswith(HEADER):
        raise ValueError("not a NobleCompanion speech model")
    version = blob[4]
    if version != VERSION:
        raise ValueError(f"unsupported speech model version {version}")
    salt = blob[6:6 + SALT_LEN]
    iv = blob[6 + SALT_LEN:6 + SALT_LEN + IV_LEN]
    body = blob[6 + SALT_LEN + IV_LEN:]
    return AESGCM(derive_key(passphrase, salt)).decrypt(iv, body, HEADER)


def build_schema_text(model_path: str) -> bytes:
    model = onnx.load(model_path)
    meta = {p.key: p.value for p in model.metadata_props}
    if "schema" not in meta or "heads" not in meta:
        raise SystemExit("model is missing the schema/heads metadata; re-export it")
    schema = json.loads(meta["schema"])
    heads = json.loads(meta["heads"])

    lines: list[str] = []
    for register in schema["registers"]:
        lines.append(f"REG|{register}")
    for frame in schema["frames"]:
        lines.append(f"FRAME|{frame['register']}|{frame['template']}")
    for name, bank in schema["slots"].items():
        lines.append("SLOT|" + name + "|" + "\t".join(bank))
    for register in schema["registers"]:
        lines.append("OPEN|" + register + "|" + "\t".join(schema["openers"][register]))
        lines.append("TAIL|" + register + "|" + "\t".join(schema["tails"][register]))
    for head in heads:
        lines.append(f"HEAD|{head['name']}|{head['offset']}|{head['size']}")
    text = "\n".join(lines)
    # Values never contain a pipe or a newline; fail loudly if a future corpus does.
    every_value = [frame["template"] for frame in schema["frames"]]
    every_value += [value for bank in schema["slots"].values() for value in bank]
    every_value += [value for bank in schema["openers"].values() for value in bank]
    every_value += [value for bank in schema["tails"].values() for value in bank]
    if any("|" in value or "\n" in value for value in every_value):
        raise SystemExit("a schema value contains '|' or a newline, which the format cannot carry")
    return text.encode("utf-8")


def pack(onnx_bytes: bytes, schema_bytes: bytes) -> bytes:
    return (struct.pack(">I", len(onnx_bytes)) + onnx_bytes
            + struct.pack(">I", len(schema_bytes)) + schema_bytes)


def unpack(plaintext: bytes) -> tuple[bytes, bytes]:
    onnx_len = struct.unpack(">I", plaintext[:4])[0]
    onnx_bytes = plaintext[4:4 + onnx_len]
    off = 4 + onnx_len
    schema_len = struct.unpack(">I", plaintext[off:off + 4])[0]
    schema_bytes = plaintext[off + 4:off + 4 + schema_len]
    if len(schema_bytes) != schema_len:
        raise ValueError("speech bundle is truncated")
    return onnx_bytes, schema_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pip_speech.onnx")
    ap.add_argument("--out", default="../src/main/resources/models/pip_speech.enc")
    ap.add_argument("--passphrase", default=PASSPHRASE.decode())
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        onnx_bytes = f.read()
    schema_bytes = build_schema_text(args.model)
    plaintext = pack(onnx_bytes, schema_bytes)

    passphrase = args.passphrase.encode()
    blob = encrypt(plaintext, passphrase)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(blob)

    assert decrypt(blob, passphrase) == plaintext, "round-trip mismatch"
    assert unpack(decrypt(blob, passphrase)) == (onnx_bytes, schema_bytes)
    tampered = bytearray(blob)
    tampered[-1] ^= 0x01
    try:
        decrypt(bytes(tampered), passphrase)
        raise SystemExit("FAILED: tampered ciphertext was accepted")
    except Exception:
        pass

    sha = hashlib.sha256(onnx_bytes).hexdigest()
    print(f"model    {args.model}  {len(onnx_bytes) / 1024:.1f} KB  sha256={sha[:16]}...")
    print(f"schema   {len(schema_bytes) / 1024:.1f} KB  ({schema_bytes.count(b'FRAME|')} frames)")
    print(f"bundle   {args.out}  {len(blob) / 1024:.1f} KB  "
          f"(header {HEADER.decode()} v{VERSION}, PBKDF2 {ITERATIONS} iters)")
    print("round-trip OK, unpack OK, tamper detection OK")


if __name__ == "__main__":
    main()
