#!/usr/bin/env python
"""Full-model reference through OUR stride-256 pipeline (own head).

The orchestrator's protocol decision (2026-11-25): the probe ladder runs at
stride 256; the pilot's full SaT numbers are stride 64.  Instead of ASSUMING
the stride change is harmless, this script MEASURES it: sat-3l-sm's OWN
classifier head (from its checkpoint) is applied to the CACHED stride-256
averaged hidden states (results/probes/features/sat-3l-sm/<tb>__test__<var>
.npz - exactly the tensors the probe head consumes), giving the per-candidate
probabilities the full model would produce inside our chunk pipeline.

Prediction convention mirrors the pilot's sat-3l-sm run: threshold 0.25 with
the model's native STRICT `>` comparison (np.where(probs > thr); the
candidate-restricted analogue is prob > 0.25 per candidate), plus free
paragraph ends, counts via metrics2 in both modes, and AP.

This isolates the head: probe(sat-3l-sm) vs this reference differ ONLY in
the head (trained vs shipped); this reference vs the pilot's sat-3l-sm
records differ only in chunk stride (256 vs 64) plus candidate restriction.

Output: results/probes/eval/fullref_sat-3l-sm__<variant>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")

sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit import metrics2, probes  # noqa: E402

DATA = ROOT / "data" / "v219"
OUT = ROOT / "results" / "probes"
PILOT = ROOT / "results" / "pilot"
# wtpsplit 2.2.2 SaT._split.get_default_threshold: "sm" models -> 0.25
SAT3L_SM_THRESHOLD = 0.25


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True,
                        choices=["clean", "nopunct_all_lower"])
    parser.add_argument("--encoder-dir", default="segment-any-text/sat-3l-sm")
    args = parser.parse_args()
    var = args.variant

    import torch
    import wtpsplit.models  # noqa: F401  (registers the SubwordXLM classes)
    from transformers import AutoModelForTokenClassification

    torch.set_num_threads(3)
    model = AutoModelForTokenClassification.from_pretrained(
        args.encoder_dir)
    model.eval()
    W = model.classifier.weight.detach().numpy().astype(np.float32)
    b = model.classifier.bias.detach().numpy().astype(np.float32)
    assert W.shape[0] == 1, f"expected num_labels 1, got {W.shape}"
    del model

    cuts = json.loads((PILOT / "test_cuts.json").read_text(encoding="utf-8"))
    keys = sorted(k for k in cuts if k.endswith(f"__{var}"))
    out_path = OUT / "eval" / f"fullref_sat-3l-sm__{var}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    if out_path.exists():
        records = json.loads(out_path.read_text(encoding="utf-8"))["records"]
        print(f"resuming: {len(records)} records")

    for key in keys:
        if key in records:
            print(f"skip {key} (done)")
            continue
        tb = cuts[key]["treebank"]
        cut = cuts[key]["cut"]
        text, gold, para, units = probes.load_set(DATA, tb, "test", var, cut)
        fpath = (OUT / "features" / "sat-3l-sm"
                 / f"{tb}__test__{var}.npz")
        cand, X, y, fmeta = probes.load_features(fpath)
        assert fmeta.get("cut") == cut and fmeta["chars"] == len(text)
        assert fmeta.get("stride") == probes.STRIDE, \
            f"feature cache stride {fmeta.get('stride')} != {probes.STRIDE}"
        probs_ = probes.probe_scores(_NativeHead(W, b), X)
        pred = {int(p) for p, q in zip(cand, probs_) if q > SAT3L_SM_THRESHOLD}
        pred = pred | set(para)
        rec = {
            "treebank": tb, "variant": var, "cut": cut,
            "chars": len(text), "gold_n": len(gold), "para_n": len(para),
            "units_n": len(units), "pred_n": len(pred),
            "ap": probes.average_precision(y, probs_),
            "n_cand": len(cand),
            "head": {"C": None, "threshold": SAT3L_SM_THRESHOLD,
                     "native": "sat-3l-sm own classifier (checkpoint)"},
            "cand": [int(c) for c in cand],
            "probs": [round(float(q), 6) for q in probs_],
            "counts": probes.per_set_counts(pred, gold, para, units,
                                            metrics2),
        }
        records[key] = rec
        out_path.write_text(
            json.dumps({"meta": {"system": "fullref_sat-3l-sm",
                                 "variant": var,
                                 "threshold": SAT3L_SM_THRESHOLD,
                                 "stride": probes.STRIDE},
                        "records": records}, indent=1), encoding="utf-8")
        print(f"{key}: nonpara F1 "
              f"{rec['counts']['nonpara']['f1']:.4f} AP {rec['ap']:.4f}",
              flush=True)
    print(f"done: {len(records)} records -> {out_path}")


class _NativeHead:
    """sklearn-pipeline-compatible wrapper of the checkpoint classifier."""

    def __init__(self, W: np.ndarray, b: np.ndarray):
        self.W = W
        self.b = b

    def predict_proba(self, X):
        z = (np.asarray(X, dtype=np.float32) @ self.W.T
             + self.b).astype(np.float64)
        pr = 1.0 / (1.0 + np.exp(-z))[:, 0]
        pr = np.clip(pr, 1e-12, 1 - 1e-12)
        return np.stack([1 - pr, pr], axis=1)


if __name__ == "__main__":
    main()
