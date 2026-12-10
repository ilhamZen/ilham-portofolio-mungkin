#!/usr/bin/env python3
"""The one alphabet shared by every module in Pip's speech pipeline.

This exists as its own module because two independently-written alphabets (77 and 75 symbols)
crashed the first joint training run with an out-of-bounds index - and would have silently
corrupted training if the sizes had happened to match. Alphabet drift is now impossible:
pip_jepa, pip_decoder and the corpus builder all import from here.
"""

ALPHABET = ("\0" + "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789 .,!?'-\"\u2026:;()*")

VOCAB = len(ALPHABET)
CHAR_TO_ID = {ch: i for i, ch in enumerate(ALPHABET)}
ID_TO_CHAR = {i: ch for ch, i in CHAR_TO_ID.items()}
