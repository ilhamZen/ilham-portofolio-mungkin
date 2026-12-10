#!/usr/bin/env python3
"""Builds the final training mix so lore survives training alongside personality.

The first attempt concatenated 55,176 situational rows with 2,220 knowledge rows: 4% lore. The
model answered every lore question in character and every fact wrong, which is exactly what a
4% minority does to a small fine-tune - the gradient is dominated by "react to a situation", so
the safest behaviour is to react and never recall.

The fix is not to add more facts, it is to change the balance:

    knowledge rows   x REPEAT   (each fact seen many times)
    situational rows / KEEP     (downsampled, never duplicated)

and to keep the mix at roughly half lore. The situational rows are diverse by construction
(11k distinct lines), so downsampling loses variance rather than coverage.

Usage:
    python build_final_mix.py --out pip_finetune_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--situational", default="pip_finetune_v5_clean.jsonl")
    ap.add_argument("--knowledge", default="pip_knowledge_qa.jsonl")
    ap.add_argument("--out", default="pip_finetune_train.jsonl")
    ap.add_argument("--knowledge-repeat", type=int, default=8)
    ap.add_argument("--keep-situational", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=77)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    situational = [json.loads(line) for line in open(args.situational)]
    knowledge = [json.loads(line) for line in open(args.knowledge)]

    sample = rng.sample(situational, int(len(situational) * args.keep_situational))
    rows = sample + knowledge * args.knowledge_repeat
    rng.shuffle(rows)

    with open(args.out, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    lore_share = (len(knowledge) * args.knowledge_repeat) / len(rows)
    print(f"situational : {len(sample):,} (of {len(situational):,})")
    print(f"knowledge   : {len(knowledge):,} x {args.knowledge_repeat} = "
          f"{len(knowledge) * args.knowledge_repeat:,}")
    print(f"total       : {len(rows):,}  ({lore_share * 100:.0f}% lore)")
    print(f"distinct replies: {len({row['assistant'] for row in rows}):,}")


if __name__ == "__main__":
    main()
