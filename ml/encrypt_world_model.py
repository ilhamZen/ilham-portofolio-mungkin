#!/usr/bin/env python3
"""Encrypt Pip's world policy into the plugin jar.

Security model (be honest about it):
  * AES-256-GCM gives confidentiality *and* integrity - tampering fails the tag check.
  * The key is derived with PBKDF2-HMAC-SHA256 (200k iterations) from a passphrase plus a
    random per-build salt, so the derived key is not a plain SHA-256 of a string.
  * The model is decrypted into memory only and never written to disk by the plugin.

  This stops casual extraction from the JAR and stops anyone editing the model without
  the key. It does NOT stop a determined user: under Java's current AES/GCM speed, a
  server can derive the 256-bit key from any passphrase in about two minutes. Shipping a
  key inside the client-side artefact is the ceiling of what is achievable offline -
  protecting the model from the machine it runs on would require remote attestation,
  which an offline plugin cannot do. The README states this plainly.

Usage:
    python encrypt_world_model.py --model pip_world_policy_int8.onnx \
        --out ../src/main/resources/models/pip_world_policy.enc
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PASSPHRASE = b"NobleCompanion_Pip_Brain_v1_2026"
SALT_LEN = 16
IV_LEN = 12
HEADER = b"NCWM"      # NobleCompanion World Model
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
        raise ValueError("not a NobleCompanion world model")
    version, reserved = blob[4], blob[5]
    if version != VERSION:
        raise ValueError(f"unsupported model version {version}")
    salt = blob[6:6 + SALT_LEN]
    iv = blob[6 + SALT_LEN:6 + SALT_LEN + IV_LEN]
    body = blob[6 + SALT_LEN + IV_LEN:]
    return AESGCM(derive_key(passphrase, salt)).decrypt(iv, body, HEADER)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pip_world_policy_int8.onnx")
    ap.add_argument("--out", default="../src/main/resources/models/pip_world_policy.enc")
    ap.add_argument("--passphrase", default=PASSPHRASE.decode())
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        plaintext = f.read()
    passphrase = args.passphrase.encode()
    blob = encrypt(plaintext, passphrase)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(blob)

    # Verify the round trip and that tampering is detected.
    assert decrypt(blob, passphrase) == plaintext, "round-trip mismatch"
    tampered = bytearray(blob)
    tampered[-1] ^= 0x01
    try:
        decrypt(bytes(tampered), passphrase)
        raise SystemExit("FAILED: tampered ciphertext was accepted")
    except Exception:
        pass

    sha = hashlib.sha256(plaintext).hexdigest()
    print(f"model   {args.model}  {len(plaintext) / 1024:.1f} KB  sha256={sha[:16]}...")
    print(f"bundle  {args.out}  {len(blob) / 1024:.1f} KB  "
          f"(header {HEADER.decode()} v{VERSION}, PBKDF2 {ITERATIONS} iters)")
    print("round-trip OK, tamper detection OK")


if __name__ == "__main__":
    main()
