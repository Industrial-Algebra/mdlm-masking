#!/usr/bin/env python3
"""make_c4_subset.py -- regenerate the paper's C4 training subset, deterministically.

Selection rule (the rule behind the ablation's ``examples/datasets/c4-en-1m.jsonl``):
  stream ``allenai/c4``, config ``en``, split ``train`` IN ORDER; for each record
      text = row["text"].strip();  drop it if blank or shorter than --min-chars;
      write ``json.dumps({"text": text}) + "\\n"``
  stop once --n records have been STREAMED (default 1_000_000). The output therefore
  holds slightly fewer than n lines -- the pinned file has 999,504.

Pinned file of record (the matched-ablation training set; 2.2 GB, not redistributed):

  records  999,504
  sha256   a8c917f3507c6240a70ee63aeff9928391ade0f97b89f1f38245199ea297626c

Reproduction status (2026-12-03): this script was written AFTER the fact -- the
original job was ad hoc and never committed. The rule above was inferred from the
pinned file, then VERIFIED by full regeneration with the default arguments:
999,504 lines, sha256 a8c917f3...7626c, byte-identical to the pinned file
(`cmp`, all 2.21 GB). The Hub dataset is versioned; a future Hub revision could
change the byte stream -- the sha256 above remains the identity of record.

Usage:
  python scripts/make_c4_subset.py --n 1000000 --out examples/datasets/c4-en-1m.jsonl
  python scripts/make_c4_subset.py --n 50000 --out /tmp/c4-prefix.jsonl   # quick check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="allenai/c4")
    ap.add_argument("--config", default="en")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=1_000_000, help="records to STREAM (not lines written)")
    ap.add_argument("--min-chars", type=int, default=50)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--progress", type=int, default=100_000, help="print every k records streamed (0 = quiet)")
    args = ap.parse_args()

    from datasets import load_dataset  # deferred: keeps --help instant

    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    written = dropped = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds.take(args.n)):
            text = row["text"].strip()
            if not text or len(text) < args.min_chars:
                dropped += 1
            else:
                line = json.dumps({"text": text}) + "\n"
                f.write(line)
                h.update(line.encode("utf-8"))
                written += 1
            if args.progress and (i + 1) % args.progress == 0:
                print(f"  streamed {i + 1:,}  wrote {written:,}  ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)

    print(f"streamed {min(i + 1 if args.n else 0, args.n):,} records -> wrote {written:,} lines, dropped {dropped:,}")
    print(f"sha256(lines) {h.hexdigest()}  -> {args.out} ({args.out.stat().st_size / 1e9:.2f} GB)")
    print("pinned file of record: 999,504 lines  sha256 a8c917f3507c6240a70ee63aeff9928391ade0f97b89f1f38245199ea297626c")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
