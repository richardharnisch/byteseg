"""Fixed, seeded subsample of TEST documents (~300k tokens) for slow systems.

Rule (fixed, documented, deterministic):
  1. Consider the documents of data/sepp/<lang>/test in their canonical
     order (docs.json = numeric file id order).
  2. Shuffle their indices with random.Random(2021).shuffle (seed 2021,
     the shared task year, to avoid accidentally reusing seed 42 which the
     organizers used for the train/test construction).
  3. Walk that shuffled order and take documents until the cumulative
     token count first reaches >= 300,000 tokens. Include that last
     document that crosses the threshold.
  4. Save the selected document ids in canonical (sorted) order.

The output JSON is written to data/sepp/<lang>/test_subsample_300k.json and
contains the seed, the rule, the file list, and the token count. The
subsample serves development on slow hardware; headline numbers are
computed on full test sets with the official scorer (which cannot score
subsets: it requires one prediction file per official test file).

Usage:
  <venv>/python -I subsample.py --data-root data/sepp [--langs en de fr it]
"""

import argparse
import json
import random
from pathlib import Path

SEED = 2021
TARGET = 300_000
SUFFIX = "test_subsample_300k.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--langs", nargs="+", default=["en", "de", "fr", "it"])
    args = ap.parse_args()

    for lang in args.langs:
        split_dir = Path(args.data_root) / lang / "test"
        docs = json.loads((split_dir / "docs.json").read_text(encoding="utf-8"))
        names = [name for name, _n in docs]
        ntok = [n for _name, n in docs]
        idx = list(range(len(docs)))
        random.Random(SEED).shuffle(idx)
        chosen = []
        total = 0
        for i in idx:
            chosen.append(i)
            total += ntok[i]
            if total >= TARGET:
                break
        chosen.sort()
        payload = {
            "seed": SEED,
            "target_tokens": TARGET,
            "rule": (
                "shuffle canonical document order with random.Random(2021).shuffle; "
                "take documents in shuffled order until cumulative tokens >= "
                "300000 (inclusive); store selected ids in canonical order"
            ),
            "split": "test",
            "language": lang,
            "files": [names[i] for i in chosen],
            "n_documents": len(chosen),
            "n_tokens": total,
        }
        out = Path(args.data_root) / lang / SUFFIX
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"{lang}: {len(chosen)} docs, {total} tokens -> {out}")


if __name__ == "__main__":
    main()
