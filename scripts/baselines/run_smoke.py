"""Run one baseline adapter over every supported test slice; write JSON.

Usage:
    python run_smoke.py adapter_sat --variant sat-3l-sm
    python run_smoke.py adapter_pysbd            # all variants of the module

Adapter contract (one module per tool, in scripts/baselines/):
    NAME: str
    def variants() -> list[str]
    def supports(variant, lang, treebank) -> bool
    def load(variant, lang, treebank) -> callable(text:str) -> set[int]   # offsets
Timing: `load` (model download/init) is untimed; only the segment call on the
20k-char slice is wall-timed. One variant per process keeps memory bounded.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def run_variant(mod, variant: str, only: str | None = None) -> dict:
    tag = f"{mod.NAME}_{variant}" if variant else mod.NAME
    rows, errors = [], []
    t_total = time.monotonic()
    n_ran = 0
    for tb, lang in common.TREEBANKS.items():
        if only and tb != only:
            continue
        if not mod.supports(variant, lang, tb):
            continue
        text, gold, info = common.load_slice(tb)
        try:
            t0 = time.monotonic()
            fn = mod.load(variant, lang, tb)
            t_load = time.monotonic() - t0
            t0 = time.monotonic()
            pred = fn(text)
            t_seg = time.monotonic() - t0
            m = common.evaluate(text, pred, gold)
            m.update({"treebank": tb, "lang": lang, "t_load_s": round(t_load, 2),
                      "t_seg_s": round(t_seg, 3), "chars": info["chars"],
                      "cut_mode": info["cut_mode"]})
            rows.append(m)
            n_ran += 1
            print(f"  {tb}: F1={m['f1']:.4f} P={m['precision']:.4f} "
                  f"R={m['recall']:.4f} ({t_seg:.2f}s)", flush=True)
        except Exception:
            err = traceback.format_exc(limit=12)
            errors.append({"treebank": tb, "lang": lang, "error": err.strip()})
            print(f"  {tb}: ERROR {(err.strip().splitlines() or ['?'])[-1]}", flush=True)
    t_all = time.monotonic() - t_total
    f1s = [r["f1"] for r in rows]
    out = {
        "tool": mod.NAME, "variant": variant, "n_sets": n_ran,
        "t_total_s": round(t_all, 1),
        "f1_min": min(f1s) if f1s else None,
        "f1_max": max(f1s) if f1s else None,
        "f1_mean": (sum(f1s) / len(f1s)) if f1s else None,
        "map_modes": sorted(set(common.MAP_MODE)),
        "common_errors": dict(common.ERRORS) or None,
        "rows": rows, "errors": errors,
    }
    common.OUT.mkdir(parents=True, exist_ok=True)
    out_path = common.OUT / f"smoke_{tag}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    if not f1s:
        print(f"== {tag}: NO successful sets ({len(errors)} errors) -> {out_path.name}", flush=True)
        return out
    print(f"== {tag}: {n_ran} sets, F1 mean {out['f1_mean']:.4f} "
          f"[{out['f1_min']:.4f}..{out['f1_max']:.4f}], wall {t_all:.1f}s, "
          f"map={out['map_modes']} -> {out_path.name}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--only", default=None, help="single treebank")
    args = ap.parse_args()
    mod = importlib.import_module(args.adapter)
    variants = [args.variant] if args.variant else mod.variants()
    print(f"#### adapter {mod.NAME}, variants: {variants}")
    for v in variants:
        common.ERRORS.clear()
        common.MAP_MODE.clear()
        run_variant(mod, v, args.only)


if __name__ == "__main__":
    main()
