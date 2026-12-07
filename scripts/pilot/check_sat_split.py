#!/usr/bin/env python
"""Verify that the eval_pilot.py SaT path equals plain SaT.split() exactly.

Reproduces the protocol used in results/pilot/eval/*.json: predict_proba
with split()'s default parameters (stride=64, block_size=512, batch_size=32),
default threshold (0.25 for sat-3l-sm, 0.025 for sat-3l per
SaT._split.get_default_threshold), indices_to_sentences, then the
split_on_input_newlines=True step - and compares the sentence list with
SaT.split(text) (the plain library call).

Prints one explicit OK/error line per (model, set); exit code != 0 on any
mismatch. Run with output redirected to results/pilot/split_check.log.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")
sys.path.insert(0, str(ROOT / "src"))

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)

from wtpsplit import SaT  # noqa: E402
from wtpsplit.utils import indices_to_sentences  # noqa: E402

OUT = ROOT / "results" / "pilot"
SAT_KWARGS = {"stride": 64, "block_size": 512, "batch_size": 32}
THRESHOLDS = {"sat-3l-sm": 0.25, "sat-3l": 0.025}
SETS = ["French-GSD__nopunct_all_lower", "Turkish-IMST__clean"]


def load_text(key: str) -> str:
    cuts = json.loads((OUT / "test_cuts.json").read_text(encoding="utf-8"))
    rec = cuts[key]
    tb, var, cut = rec["treebank"], rec["variant"], rec["cut"]
    text = (ROOT / "data" / "v219" / tb / "test" / var
            / "text.txt").read_text(encoding="utf-8")
    return text[:cut] if cut is not None else text


def main() -> None:
    ok = True
    for model in ("sat-3l-sm", "sat-3l"):
        sat = SaT(model)
        thr = THRESHOLDS[model]
        for key in SETS:
            text = load_text(key)
            probs = sat.predict_proba(text, **SAT_KWARGS)
            arr = (probs if isinstance(probs, np.ndarray)
                   else np.asarray(list(probs)[0]))
            idx = np.where(arr > thr)[0]
            sents = indices_to_sentences(text, idx)
            new_sents = []          # split_on_input_newlines=True step
            for i, s in enumerate(sents):
                if i < len(sents) - 1 and s.endswith("\n"):
                    s = s[:-1]
                new_sents.extend(s.split("\n"))
            ref = list(sat.split(text))  # plain library call
            same_n = len(ref) == len(new_sents)
            same_all = same_n and all(a == b for a, b in zip(ref, new_sents))
            print(f"{model} {key}: chars {len(text)} threshold {thr} "
                  f"split() {len(ref)} segments, derived {len(new_sents)}, "
                  f"EQUAL: {same_all}", flush=True)
            ok = ok and same_all
        del sat
    print(f"split-consistency check: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
