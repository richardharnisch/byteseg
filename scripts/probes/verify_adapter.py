#!/usr/bin/env python
"""Verify the probes chunk/readout replica against wtpsplit itself.

For sat-3l and sat-3l-sm, at BOTH chunk strides of this study
- 64  (the pilot/full-model setting)
- 256 (the probe protocol since 2026-11-25, 2x chunk redundancy)
runs SaT.predict_proba (block_size=512, batch_size=32) on the same texts with
(a) the library call and (b) this project's replica: our chunk plan +
uniform averaging on the model LOGITS (probes.chunked_hidden), our char
mapping (probes.char_probs_from_tokens), sigmoid of NEWLINE_INDEX column 0.

Equality with the library only holds stride-matched, hence the two loops.
Also certifies that hidden_states[-1] is the tensor feeding the classifier.
Writes results/probes/verify_wtpsplit.json; exit code 1 on failure.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")

sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit import probes  # noqa: E402
from microsplit.triggers import candidate_positions, paragraph_end_offsets  # noqa: E402

OUT = ROOT / "results" / "probes"
DATA = ROOT / "data" / "v219"
PILOT = ROOT / "results" / "pilot"
STRIDES = (64, 256)


def main() -> None:
    import torch
    import wtpsplit.models  # noqa: F401  (registers the SubwordXLM classes)
    from transformers import AutoModelForTokenClassification
    from wtpsplit import SaT

    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)

    # one roman-script clean text and one corrupted multibyte text, both
    # prefixes of the pilot's EXACT test texts (same cuts)
    texts = {}
    cuts = json.loads((PILOT / "test_cuts.json").read_text("utf-8"))
    for tb, var in (("English-EWT", "clean"),
                    ("Korean-Kaist", "nopunct_all_lower")):
        cut = cuts[f"{tb}__{var}"]["cut"]
        text, _, _, _ = probes.load_set(DATA, tb, "test", var, cut)
        texts[f"{tb}__{var}"] = text[:8_000]

    results = {
        "protocol": ("stride 64 == pilot/full-model setting; stride 256 == "
                     "probe protocol since 2026-11-25"),
        "strides": list(STRIDES),
    }
    all_pass = True
    for model_name in ("sat-3l-sm", "sat-3l"):
        sat_dir = f"segment-any-text/{model_name}"
        model = AutoModelForTokenClassification.from_pretrained(sat_dir)
        model.eval()

        def logits_forward(chunk_ids, chunk_att):
            with torch.inference_mode():
                out = model(input_ids=torch.from_numpy(chunk_ids),
                            attention_mask=torch.from_numpy(chunk_att))
            return out.logits.numpy().astype(np.float32)

        # certify: hidden_states[-1] is the tensor feeding dropout->classifier
        ids0 = [100, 200, 300, 400, 500]
        with torch.inference_mode():
            probe_out = model(
                input_ids=torch.tensor([[0] + ids0 + [2]]),
                attention_mask=torch.ones((1, len(ids0) + 2)),
                output_hidden_states=True)
            manual = model.classifier(probe_out.hidden_states[-1])
        hidden_prehead = float(
            torch.abs(manual - probe_out.logits).max()) < 1e-4
        results[model_name] = {
            "hidden_states_minus1_is_prehead": hidden_prehead}

        sat = SaT(model_name)
        sat.model.eval()
        for stride in STRIDES:
            sat_kwargs = {"stride": stride, "block_size": 512,
                          "batch_size": 32}
            for key, text in texts.items():
                t0 = time.perf_counter()
                ref = sat.predict_proba(text, **sat_kwargs)
                if not isinstance(ref, np.ndarray):
                    ref = np.asarray(list(ref)[0])
                t_ref = time.perf_counter() - t0

                t0 = time.perf_counter()
                ids, starts, ends = probes.tokenize_text(text)
                avg_logits, n_chunks = probes.chunked_hidden(
                    logits_forward, ids, stride=stride)
                t_mine = time.perf_counter() - t0
                mine_raw = probes.char_probs_from_tokens(text, avg_logits,
                                                        starts, ends)
                mine = 1.0 / (1.0 + np.exp(
                    -mine_raw[:, 0].astype(np.float64)))
                mine = np.clip(mine, 0.0, 1.0)

                ref_f = ref.astype(np.float64)
                both_zero = (ref_f < 1e-9) & (mine < 1e-9)
                max_abs_nz = float(
                    np.abs(ref_f[~both_zero] - mine[~both_zero]).max())
                corr = float(np.corrcoef(ref_f, mine)[0, 1])

                para = paragraph_end_offsets(text)
                cand = [p for p in candidate_positions(text)
                        if p not in para]
                tok, cat = probes.readout_indices(cand, starts, ends)
                n_exact = int((cat == probes.CAT_EXACT).sum())
                n_gap = int((cat >= probes.CAT_GAP_PREV).sum())
                rec = {
                    "stride": stride,
                    "chars": len(text), "n_tokens": len(ids),
                    "n_chunks": n_chunks,
                    "wall_s_predict_proba": t_ref,
                    "wall_s_replica_logits": t_mine,
                    "max_abs_prob_diff_where_nonzero": max_abs_nz,
                    "corr": corr,
                    "n_cand": len(cand), "n_exact": n_exact,
                    "n_nonexact": int((cat == probes.CAT_NONEXACT).sum()),
                    "n_gap": n_gap,
                    "passed": bool(max_abs_nz < 0.01 and corr > 0.999
                                   and n_gap == 0 and hidden_prehead),
                }
                results[model_name][f"{key}__stride{stride}"] = rec
                all_pass &= rec["passed"]
                print(f"{model_name} stride {stride} {key}: "
                      f"max|dp|={max_abs_nz:.5f} corr={corr:.6f} "
                      f"chunks={n_chunks} pass={rec['passed']}", flush=True)
        del sat, model

    (OUT / "verify_wtpsplit.json").write_text(
        json.dumps(results, indent=1), encoding="utf-8")
    if not all_pass:
        sys.exit("VERIFICATION FAILED")
    print("VERIFICATION PASSED -> results/probes/verify_wtpsplit.json")


if __name__ == "__main__":
    main()
