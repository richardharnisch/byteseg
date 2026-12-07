#!/usr/bin/env python
"""Run tools on treebank raw text (paragraph-per-line, anySeg protocol).

Tools:
- sat: SaT-3l-sm via wtpsplit (teacher / accuracy reference), library defaults.
- sat12: SaT-12l-sm saturation check.
- micro: Microsplit (results/micro_cnn.pt).
- punkt: trained unsupervised on the treebank's train split.
- pysbd: language-specific rules, per paragraph.
- cascade: teacher predictions per 6000-char chunk (for cascade tuning).

Results merge incrementally into --out; keys already done are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.evalx import prf  # noqa: E402
from microsplit.model import MicroSplit  # noqa: E402
from microsplit.triggers import paragraph_end_offsets  # noqa: E402
from microsplit.ud_text import load_built, segments_to_offsets  # noqa: E402

RESULTS = ROOT / "results"
BUILT = ROOT / "data" / "built"
CHUNK = 6000

PYSBD_LANG = {
    "English-EWT": "en", "English-GUM": "en", "English-PUD": "en",
    "French-GSD": "fr", "German-GSD": "de", "Italian-ISDT": "it",
    "Polish-PDB": "pl", "Russian-PUD": "ru", "Russian-SynTagRus": "ru",
    "Russian-Taiga": "ru", "Spanish-AnCora": "es", "Spanish-GSD": "es",
    "Spanish-PUD": "es", "Turkish-IMST": "tr",
}

CASCADE_TBS = set()


def chunks_of(text: str, size: int = CHUNK):
    return [(s, min(s + size, len(text))) for s in range(0, len(text), size)]


def run_punkt(train_text: str, test_text: str):
    from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktTrainer

    t0 = time.time()
    trainer = PunktTrainer()
    trainer.train(train_text, finalize=True, verbose=False)
    tok = PunktSentenceTokenizer(trainer.get_params())
    fit_dt = time.time() - t0
    t0 = time.time()
    sents = tok.tokenize(test_text)
    return sents, time.time() - t0, fit_dt


def run_pysbd(text: str, lang: str):
    import pysbd

    seg = pysbd.Segmenter(language=lang, clean=False, char_span=False)
    t0 = time.time()
    out = []
    for line in text.split("\n\n"):
        out.extend(seg.segment(line))
    return out, time.time() - t0


def micro_system_preds(text: str, ms: MicroSplit, threshold: float):
    cand, probs = ms.predict_proba(text)
    preds = {p for p, q in zip(cand, probs) if q >= threshold}
    preds |= paragraph_end_offsets(text)
    return cand, probs, preds


def tune_th_from_dev():
    """Load the dev-tuned threshold if present (scripts/tune_threshold.py)."""
    p = ROOT / "results/micro_threshold_tuned.json"
    if p.exists():
        return json.loads(p.read_text())["threshold"]
    return 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--treebanks", default="all")
    ap.add_argument("--tools", default="sat,micro,punkt,pysbd")
    ap.add_argument("--cascade-tbs", default="")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--store-detail", action="store_true",
                    help="store predicted offsets + paragraph ends for every tool")
    ap.add_argument("--out", default="results/eval_raw.json")
    args = ap.parse_args()
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    tools = args.tools.split(",")
    splits = args.splits.split(",")
    out_path = Path(args.out)
    report = json.loads(out_path.read_text()) if out_path.exists() else {}
    micro_th = args.threshold if args.threshold is not None else tune_th_from_dev()

    sat = sat12 = micro = None
    if "sat" in tools or "cascade" in tools:
        from wtpsplit import SaT

        sat = SaT("sat-3l-sm")
    if "sat12" in tools:
        from wtpsplit import SaT

        sat12 = SaT("sat-12l-sm")
    if "micro" in tools:
        micro = MicroSplit.load(RESULTS / "micro_cnn.pt", threshold=micro_th)

    for tb_dir in sorted(BUILT.iterdir()):
        tb = tb_dir.name
        if args.treebanks != "all" and tb not in args.treebanks.split(","):
            continue
        for split in splits:
            p = tb_dir / split
            if not p.exists():
                continue
            key = f"{tb}/{split}"
            KEY_OF = {"sat": "sat_3l", "sat12": "sat_12l", "micro": "micro",
                      "punkt": "punkt", "pysbd": "pysbd"}
            need = [t for t in tools if KEY_OF[t] not in report.get(key, {})]
            if not need:
                continue
            b = load_built(p)
            rep = report.get(key, {"chars": len(b.text), "gold": len(b.gold)})
            rep.setdefault("chars", len(b.text))
            rep.setdefault("gold", len(b.gold))
            if args.store_detail:
                rep["para"] = sorted(paragraph_end_offsets(b.text))
            print(f"=== {key}: {rep['chars']:,} chars, {rep['gold']:,} gold (need: {need})", flush=True)

            if "sat" in need and sat is not None:
                t0 = time.time()
                sents = sat.split(b.text)
                offs = segments_to_offsets(b.text, sents)
                dt = time.time() - t0
                m = prf(offs, b.gold)
                m["time_s"] = dt
                rep["sat_3l"] = m
                if args.store_detail:
                    rep["sat_3l"]["offsets"] = sorted(offs)
                print(f"  sat-3l:  F1 {m['f1']:.5f} ({dt:.1f}s)", flush=True)

            if "sat12" in need and sat12 is not None:
                t0 = time.time()
                sents = sat12.split(b.text)
                offs = segments_to_offsets(b.text, sents)
                dt = time.time() - t0
                m = prf(offs, b.gold)
                m["time_s"] = dt
                rep["sat_12l"] = m
                if args.store_detail:
                    rep["sat_12l"]["offsets"] = sorted(offs)
                print(f"  sat-12l: F1 {m['f1']:.5f} ({dt:.1f}s)", flush=True)

            if "micro" in need and micro is not None:
                cand, probs, preds = micro_system_preds(b.text, micro, micro_th)
                m = prf(preds, b.gold)
                t0 = time.time()
                micro_system_preds(b.text, micro, micro_th)
                m["time_s"] = time.time() - t0
                m["threshold"] = micro_th
                margins = []
                for start, end in chunks_of(b.text):
                    qs = [abs(float(q) - micro_th) for c, q in zip(cand, probs)
                          if start <= c < end]
                    margins.append(min(qs) if qs else 1.0)
                rep["micro"] = m
                rep["micro_margins"] = margins
                rep["micro_detail"] = {"cand": cand, "probs": [round(float(q), 4) for q in probs]}
                if args.store_detail:
                    rep["micro"]["offsets"] = sorted(preds)
                print(f"  micro:   F1 {m['f1']:.5f} ({m['time_s']:.1f}s, th={micro_th})", flush=True)

            if "punkt" in need and (tb_dir / "train").exists():
                tr = load_built(tb_dir / "train")
                try:
                    sents, dt, fit_dt = run_punkt(tr.text, b.text)
                    offs = segments_to_offsets(b.text, sents)
                    m = prf(offs, b.gold)
                    m["time_s"] = dt
                    m["fit_s"] = fit_dt
                    rep["punkt"] = m
                    if args.store_detail:
                        rep["punkt"]["offsets"] = sorted(offs)
                    print(f"  punkt:   F1 {m['f1']:.5f} (fit {fit_dt:.0f}s, {dt:.1f}s)", flush=True)
                except ValueError as e:
                    rep["punkt"] = {"error": str(e)[:200]}
                    print(f"  punkt: ERROR {e}", flush=True)

            if "pysbd" in need:
                try:
                    if len(b.text) > 300_000:
                        # pysbd exhibits quadratic behavior on very long
                        # single-paragraph texts (cf. anySeg: "about 90,
                        # quadratic" on 900k chars); excluded and documented.
                        rep["pysbd"] = {"skipped": "text > 300k chars"}
                        print("  pysbd: SKIPPED (text > 300k chars)", flush=True)
                        report[key] = rep
                        out_path.write_text(json.dumps(report, indent=1))
                        continue
                    sents, dt = run_pysbd(b.text, PYSBD_LANG.get(tb, "en"))
                    offs = segments_to_offsets(b.text, sents)
                    m = prf(offs, b.gold)
                    m["time_s"] = dt
                    rep["pysbd"] = m
                    if args.store_detail:
                        rep["pysbd"]["offsets"] = sorted(offs)
                    print(f"  pysbd:   F1 {m['f1']:.5f} ({dt:.1f}s)", flush=True)
                except ValueError as e:
                    rep["pysbd"] = {"error": str(e)[:200]}
                    print(f"  pysbd: ERROR {e}", flush=True)

            report[key] = rep
            out_path.write_text(json.dumps(report, indent=1))
            print(f"saved -> {out_path}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
