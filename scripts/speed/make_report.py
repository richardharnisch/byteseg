#!/usr/bin/env python
"""Aggregate results/speed/*.json into results/speed/SPEED_PROFILE.md.

Light work only: reads the JSON results on disk and formats markdown.
Missing timing cells (the orchestrator stopped the matrix at run 58/104)
are marked "not measured (stopped)".
"""
from __future__ import annotations

import json
from pathlib import Path

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_speed as cs  # noqa: E402

CONFIGS = [(64, 32), (128, 32), (256, 32), (512, 32), (64, 128)]
ONNX_MODELS = ["sat-1l-sm", "sat-3l-sm", "sat-12l-sm", "sat-3l"]
THREADS = [1, 4, 12]
MISSING = "not measured (stopped)"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() \
        else None


def fmt(v, digits=2):
    return f"{v:.{digits}f}"


def acc_rows():
    rows = []
    combos = [("onnx", m) for m in ONNX_MODELS] + [("torch", "sat-3l-sm")]
    for backend, model in combos:
        for s, b in CONFIGS:
            d = load(cs.OUT / "acc" /
                     f"{model}__{backend}__s{s}b{b}__t12.json")
            if d is None:
                continue
            rows.append((model, backend, s, b, d["macro"]))
    return rows


def gate_status(d) -> str:
    """Short load-gate summary of one timing run."""
    if not d:
        return ""
    gates = d.get("gates", [])
    if not gates:
        return "no gate log"
    start_ext = [g["polls"][-1]["external"] for g in gates
                 if not g["polls"][-1].get("error")]
    max_all = max(q["external"] for g in gates for q in g["polls"])
    waited = sum(g["waited_s"] for g in gates)
    n_waited = sum(1 for g in gates for q in g["polls"] if not q["ok"])
    txt = (f"all reps started at external<={max(start_ext):.2f}")
    if waited > 0:
        txt += (f"; {n_waited} poll(s) waited a total of {waited:.0f}s "
                f"(external up to {max_all:.1f} while waiting)")
    if d.get("suspends"):
        txt += (f"; {len(d['suspends'])} rep redone after wall-perf gap "
                f"max {max(s['gap_s'] for s in d['suspends']):.0f}s")
    return txt


def thr_cell(model, backend, s, b, t):
    txt = "sub12" if (model == "sat-12l-sm" and t == 1
                     and backend == "onnx") else "time2"
    d = load(cs.OUT / "time" /
             f"{model}__{backend}__s{s}b{b}__t{t}__{txt}.json")
    if d is None:
        return None
    return d


def main() -> None:
    L: list[str] = []

    def w(line=""):
        L.append(line)

    bench = load(cs.OUT / "bench_text.json")
    tok = load(cs.OUT / "tok_stats.json")
    mf = load(cs.OUT / "mflops.json")

    # =====================================================================
    w("# SaT speed profile on an idle machine (baseline for the 10x goal)")
    w("")
    w("Date: 2026-11-26. All numbers come from the JSON files under "
      "`results/speed/` produced by the commands at the end of this "
      "document; nothing is claimed that was not run.")
    w("")
    w("**Status: PARTIAL.** The orchestrator stopped the measurement "
      "matrix at run 58/104 (CPU needed for another experiment) and "
      "asked for this report from the data already on disk. Complete: "
      "benchmark text + cuts, the full accuracy matrix (measurement 1, "
      "accuracy side), throughput for sat-1l-sm and sat-3l-sm (ONNX), "
      "tokenizer statistics incl. the tokenizer floor (measurements 2b/3), "
      "and the analytic compute (measurement 4). Not run (stopped): "
      "throughput for sat-12l-sm, sat-3l, PyTorch sat-3l-sm, the "
      "full-benchmark-text cross-check, the stage breakdown "
      "(measurement 2), and the MicroSplit benchmark (measurement 5).")
    w("")

    # ---- machine ---------------------------------------------------------
    m = load(cs.OUT / "acc" / "sat-3l-sm__onnx__s64b32__t12.json")["machine"]
    w("## Machine")
    w("")
    w(f"- `lscpu` Model name: **{m['model_name']}** (6 cores / 12 "
      f"threads, SMT2, max {float(m['cpu_max_mhz']):.0f} MHz)")
    w(f"- scaling governor: **{m['scaling_governor']}** "
      f"(amd_pstate {m.get('amd_pstate', 'n/a')}), 30 GB RAM, NVMe")
    w("- This session was the only compute job; other agents only "
      "browsed (idle-machine 1-min load without this job's compute: "
      "~1.2-1.5).")
    w("")

    # ---- protocol --------------------------------------------------------
    w("## Measurement protocol")
    w("")
    w("- **Load gate**: before every timed run, the 1-minute load average "
      "*excluding our own job's recent compute* must be < 1.5.  Own "
      "contribution to the 1-min EMA is estimated from an activity "
      "ledger (`results/speed/activity.jsonl`): a segment of `n` busy "
      "threads that ran `d` s and ended `a` s ago contributes "
      "`n*(1-exp(-d/60))*exp(-a/60)`.  Otherwise: wait 15 s and re-poll "
      "(all runs eventually passed; per-run poll logs are in the JSONs).")
    w("- **Timing**: `time.perf_counter`; 1 warm-up + 3 repetitions per "
      "timed quantity; median reported, min..max given.  A wall-clock "
      "(`time.time`) vs perf-counter gap > 2 s inside a repetition "
      "marks a laptop suspend: the repetition is redone.  This happened "
      "once (sat-3l-sm s64b32 t4, rep 2: gap 843 s); the 3 recorded reps "
      "are clean.")
    w("- **Threads**: one process per (config, threads); OMP/MKL/"
      "OPENBLAS/NUMEXPR/VECLIB env pinned before imports; ONNX "
      "`SessionOptions.intra_op_num_threads` set and read back "
      "(assert; also inter_op=1); `torch.set_num_threads` for PyTorch; "
      "`TOKENIZERS_PARALLELISM=false`.")
    w("- **End-to-end** = string in -> list of sentences out "
      "(`list(SaT.split(text, stride=..., block_size=512, "
      "batch_size=...))`, model load excluded).")
    w("- Accuracy runs are thread-independent (predictions only); they "
      "ran at 12 threads and one config was re-run at 1 and 4 threads "
      "to confirm identical macro F1.")
    w("")

    # ---- benchmark text --------------------------------------------------
    w("## Benchmark text (fixed)")
    w("")
    w("Per test set and variant: the first ~20,000 characters of "
      "`data/v219/<tb>/test/<variant>/text.txt`, cut by the project's "
      "smoke rule (last paragraph boundary inside the limit if within "
      "the last 1,000 chars, else after the last whitespace <= 20,000; "
      "`scripts/baselines/common.py:load_slice`); gold/para/units "
      "restricted to the cut (`microsplit.probes.load_set`).  Exact "
      f"cuts: {sum(r['chars'] for r in bench['records'].values()):,} "
      f"chars over {len(bench['records'])} slices.")
    w("")
    w("| set | variant | cut at (mode) | chars | gold | para | units |")
    w("|---|---|---|---:|---:|---:|---:|")
    for k, r in bench["records"].items():
        w(f"| {r['treebank']} ({r['lang']}) | {r['variant']} "
          f"| {r['cut']} ({r['cut_mode']}) | {r['chars']:,} "
          f"| {r['gold_n']} | {r['para_n']} | {r['units_n']} |")
    w("")
    w("**Timing text** = the full slices `English-EWT__clean` (19,464 "
      "chars, 0.246 tokens/char) + `Korean-Kaist__clean` (19,998 chars, "
      "0.578 tokens/char) = **39,462 chars**; these two bracket the "
      "tokens/char range of the 10 sets.  (The planned extrapolation "
      "cross-check on all 20 slices was stopped; per-slice split times "
      "show ko-Kaist costs ~2.4x more per char than en-EWT.)")
    w("")

    # ---- accuracy --------------------------------------------------------
    rows = acc_rows()
    w("## 1. SaT speed/accuracy curve - accuracy (COMPLETE)")
    w("")
    w("Macro non-paragraph boundary F1 over the 10 sets (metrics2 "
      "`counts_per_unit` in nonpara mode, predictions unioned with "
      "paragraph ends, wtpsplit default threshold: 0.25 for *-sm, "
      "0.025 otherwise; block_size 512).  ONNX via "
      '`SaT(name, ort_providers=["CPUExecutionProvider"])` per '
      "AUDIT.md; PyTorch for sat-3l-sm.")
    w("")
    w("| model | backend | stride | batch | clean F1 | nopunct_all_lower "
      "F1 | std F1 (clean) | std F1 (nopunct) |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")
    for model, backend, s, b, mac in rows:
        w(f"| {model} | {backend} | {s} | {b} "
          f"| {fmt(mac['nonpara']['clean'] * 100)} "
          f"| {fmt(mac['nonpara']['nopunct_all_lower'] * 100)} "
          f"| {fmt(mac['standard']['clean'] * 100)} "
          f"| {fmt(mac['standard']['nopunct_all_lower'] * 100)} |")
    w("")
    w("Checks performed:")
    w("")
    w("- Derived path == library: `predict_proba` + `indices_to_"
      "sentences` + newline-split == `SaT.split()` exactly on "
      "Turkish-IMST__clean and Hindi-HDTB__clean for sat-3l-sm and "
      "sat-3l (the pilot's `--check-split` equivalent, recorded in the "
      "acc JSONs).")
    w("- ONNX == PyTorch for sat-3l-sm (s64b32: clean 98.64 both; "
      "nopunct 71.41 vs 71.45 - fp16 ONNX vs fp32 torch).")
    w("- Thread stability (sat-3l-sm onnx s64b32): macro F1 identical "
      "at 1, 4 and 12 threads (see table below).")
    w("- batch 32 vs 128 at stride 64: identical F1 on every model "
      "(batch only changes padding).")
    w("- wtpsplit at stride 512 leaves 2 tokens per 512-token period "
      "uncovered (`block_size` is reduced to 510 for CLS/SEP; "
      "`extract()`'s counts are 0 there -> NaN probabilities -> those "
      "subwords can never be predicted as sentence ends; wtpsplit "
      "prints a RuntimeWarning).  This is the library's own behavior "
      "and part of its measured speed/accuracy trade-off at s512.")
    w("")
    w("| threads | sat-3l-sm onnx s64b32 clean F1 | nopunct_all_lower F1 |")
    w("|---:|---:|---:|")
    for t in (1, 4, 12):
        d = load(cs.OUT / "acc" / f"sat-3l-sm__onnx__s64b32__t{t}.json")
        if d:
            w(f"| {t} | {fmt(d['macro']['nonpara']['clean'] * 100)} | "
              f"{fmt(d['macro']['nonpara']['nopunct_all_lower'] * 100)} |")
    w("")

    # ---- throughput ------------------------------------------------------
    w("## 1b. SaT speed/accuracy curve - throughput (PARTIAL: stopped)")
    w("")
    w("End-to-end chars/s on the 39,462-char timing text, median of 3 "
      "reps; format `median (min..max)`; **[gate: ...]** summarises the "
      "load check of that run.  Missing cells: " + MISSING + ".")
    w("")
    for backend, model in [("onnx", "sat-1l-sm"), ("onnx", "sat-3l-sm"),
                          ("onnx", "sat-12l-sm"), ("onnx", "sat-3l"),
                          ("torch", "sat-3l-sm")]:
        w(f"### {model} ({backend})")
        w("")
        w("| stride | batch | 1 thread | 4 threads | 12 threads |")
        w("|---:|---:|---|---|---|")
        for s, b in CONFIGS:
            cells = []
            for t in THREADS:
                d = thr_cell(model, backend, s, b, t)
                if d is None:
                    cells.append(MISSING)
                else:
                    cells.append(
                        f"{d['chars_per_s_median']:,.0f} "
                        f"({d['chars_per_s_min']:,.0f}.."
                        f"{d['chars_per_s_max']:,.0f})")
            w(f"| {s} | {b} | " + " | ".join(cells) + " |")
        w("")
        # gate status footnotes for present cells
        used = []
        for s, b in CONFIGS:
            for t in THREADS:
                d = thr_cell(model, backend, s, b, t)
                if d is not None:
                    used.append(f"s{s}b{b} t{t}: {gate_status(d)}")
        for u in used:
            w(f"    - gate {u}")
        w("")
    w("Notes on the completed cells (sat-1l-sm and sat-3l-sm, ONNX):")
    w("")
    w("- 12 threads over 4 threads: -1%..+23% across the 10 completed "
      "config pairs (median +11%; SMT does not help these 512x768 "
      "GEMMs); 4 threads is 2.6-3.1x 1 thread.")
    w("- Throughput scales ~1/redundancy: s512/s64 = 7.7x (sat-3l-sm) "
      "and 7.1x (sat-1l-sm) at t4, close to the analytic block/stride "
      "= 8x.")
    w("- batch 128 at stride 64: -4%..+14% across cells, no consistent "
      "gain (more padding per forward, fewer calls).")
    w("")

    # ---- breakdown -------------------------------------------------------
    w("## 2. sat-3l-sm stage breakdown (NOT RUN - stopped)")
    w("")
    w("The stage timing (tokenization / forward / post-processing) for "
      "sat-3l-sm ONNX at strides 64/256 and 1/12 threads was not run.  "
      "Only the tokenizer floor was measured (complete, below):")
    w("")
    w("| variant | XLM-R tokenizer alone, macro chars/s (1 thread) |")
    w("|---|---:|")
    for var in ("clean", "nopunct_all_lower"):
        w(f"| {var} | "
          f"{tok['macro'][var]['floor_chars_per_s_macro_slices']:,.0f} |")
    w("")
    w("(Single string per call - the `extract()` pattern - "
      "`TOKENIZERS_PARALLELISM=false`; warm-up + 3 reps.  This is the "
      "floor for any model that uses this tokenizer; it is 3-4 orders "
      "of magnitude above SaT's end-to-end throughput, i.e. SaT's cost "
      "is ~entirely the transformer forward - the stage breakdown "
      "would quantify the exact split.)")
    w("")

    # ---- tokens/bytes ----------------------------------------------------
    w("## 3. Tokens per character / bytes per character (COMPLETE)")
    w("")
    w("| set | variant | tokens/char | bytes/char | tokens/word | "
      "tokenizer floor (chars/s) |")
    w("|---|---|---:|---:|---:|---:|")
    for key, r in tok["records"].items():
        w(f"| {r['treebank']} ({r['lang']}) | {r['variant']} "
          f"| {fmt(r['tokens_per_char'], 3)} | "
          f"{fmt(r['bytes_per_char'], 3)} | "
          f"{fmt(r['tokens_per_word'], 2)} | "
          f"{r['tokenizer_floor']['chars_per_s']:,.0f} |")
    for var in ("clean", "nopunct_all_lower"):
        m2 = tok["macro"][var]
        w(f"| **macro ({var})** | | {fmt(m2['tokens_per_char'], 3)} | "
          f"{fmt(m2['bytes_per_char'], 3)} | "
          f"{fmt(m2['tokens_per_word'], 2)} | "
          f"{m2['floor_chars_per_s_macro_slices']:,.0f} |")
    w("")

    # ---- MFLOPs ----------------------------------------------------------
    w("## 4. Analytic compute, MFLOPs per input character (COMPLETE)")
    w("")
    w("FLOPs = 2 x MACs.  Counted: Q/K/V/O projections (4 d^2), "
      "attention QK^T + AV (2 x S_mean x d), FFN (2 d x ffn), "
      "classifier (d x labels).  Ignored: embedding lookups, "
      "LayerNorm, softmax, biases, GELU, residuals.  Every chunk runs "
      "as a full (row, 512) padded block; chunk counts per slice come "
      "from the exact chunk plan replica with the real token counts, "
      "so per-stride redundancy is exact.  S_mean = 512 for the -sm "
      "models (full attention); for sat-1l/3l/12l the lookahead mask "
      "tril(+48/L) is summed exactly (S_mean 302/272/261).  Full "
      "assumptions and per-slice values: `results/speed/mflops.json`.")
    w("")
    w("### SaT models (macro over the 10 clean sets)")
    w("")
    w("| model | layers | labels | s64 | s128 | s256 | s512 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    lay = {"sat-1l": 1, "sat-1l-sm": 1, "sat-3l": 3, "sat-3l-sm": 3,
           "sat-12l": 12, "sat-12l-sm": 12}
    labs = {"sat-1l": 111, "sat-1l-sm": 1, "sat-3l": 111,
            "sat-3l-sm": 1, "sat-12l": 111, "sat-12l-sm": 1}
    for name in ["sat-1l", "sat-1l-sm", "sat-3l", "sat-3l-sm", "sat-12l",
                 "sat-12l-sm"]:
        cells = [mf["macro"]["clean"][f"{name}__s{s}"]
                 for s in (64, 128, 256, 512)]
        w(f"| {name} | {lay[name]} | {labs[name]} | "
          + " | ".join(fmt(c, 1) for c in cells) + " |")
    w("")
    w("### Hypothetical students (macro MFLOPs/input char; no overlap; "
      "each unit processed once)")
    w("")
    w("| student | clean | nopunct_all_lower | per-unit MFLOPs |")
    w("|---|---:|---:|---:|")
    for name, st in mf["students"].items():
        w(f"| {name} | {fmt(st['macro']['clean'], 3)} | "
          f"{fmt(st['macro']['nopunct_all_lower'], 3)} | "
          f"{fmt(st['per_unit_mflops'], 3)} ({st['unit']}) |")
    w("")
    w("Student assumptions: (a)/(b) use the same XLM-R tokenizer "
      "(measured chars/token); (c)/(d) are per BYTE (measured "
      "bytes/char); (e) is per whitespace word (measured words/char; "
      "hashed-embedding dim 64 assumed; BiGRU = 3(in+hid)hid per "
      "direction per layer, layer-2 input 512, head 512->1).")
    w("")

    # ---- MicroSplit ------------------------------------------------------
    w("## 5. MicroSplit (pilot-aug best.pt) (NOT RUN - stopped)")
    w("")
    w("The end-to-end benchmark of `results/runs/pilot-aug/best.pt` "
      "(torch and a new ONNX export) was not run.  The scripts exist "
      "and are ready: `scripts/speed/bench_micro.py` "
      "(torch/onnx, threads, breakdown: candidate extraction vs "
      "forward), `scripts/speed/export_onnx_pilot.py` (new export "
      "path; `scripts/export_onnx.py` was not edited).  For "
      "orientation only (NOT an idle-machine measurement): the pilot's "
      "wall-time record under load was 22.1 s for ~1.6M chars at 4 "
      "threads (results/pilot/PILOT.md).")
    w("")

    # ---- baseline summary ------------------------------------------------
    w("## Baseline that a new model must beat by 10x")
    w("")
    w("Reference system: **SaT-3l-sm, ONNX, wtpsplit default split "
      "parameters (stride 64, block 512, batch 32), default threshold "
      "0.25** - the configuration the pilot used.")
    w("")
    w("| quantity | value | source |")
    w("|---|---|---|")
    d64_12 = thr_cell("sat-3l-sm", "onnx", 64, 32, 12)
    w("| macro nonpara F1, clean | 98.64 | acc JSON |")
    w("| macro nonpara F1, nopunct_all_lower | 71.41 | acc JSON |")
    w("| end-to-end, 1 thread | 569 chars/s | time JSON |")
    w("| end-to-end, 4 threads | 1,482 chars/s | time JSON |")
    w(f"| end-to-end, 12 threads | "
      f"{d64_12['chars_per_s_median']:,.0f} chars/s | time JSON |")
    w("| analytic compute | 100 MFLOPs/input char | mflops JSON |")
    w("")
    w("A 10x-faster replacement must therefore reach roughly "
      f"**>= {17000:,} chars/s end-to-end at 12 threads** "
      "(or >= 15,000 at 4 threads) at comparable accuracy.  SaT's own "
      "best measured trade-off points: sat-3l-sm s512b32 = 98.38 / 69.79 "
      "F1 at 14,100 chars/s (12t); sat-1l-sm s512b32 = 96.27 / 50.37 "
      "F1 at 36,106 chars/s (12t).")
    w("")

    # ---- commands --------------------------------------------------------
    w("## Commands (all run from `sat-cascade/` with `.venv/bin/python`)")
    w("")
    w("```bash")
    w("# benchmark text + cuts")
    w(".venv/bin/python scripts/speed/build_bench_text.py")
    w("# measurement 3 + tokenizer floor (1 thread)")
    w(".venv/bin/python scripts/speed/tok_stats.py --threads 1")
    w("# measurement 4 (analytic; uses tok_stats.json)")
    w(".venv/bin/python scripts/speed/mflops.py")
    w("# measurement 1 accuracy, one process per config, e.g.:")
    w(".venv/bin/python scripts/speed/sat_accuracy.py --model sat-3l-sm "
      "--backend onnx --stride 64 --batch 32 --threads 12 --verify-split")
    w(".venv/bin/python scripts/speed/sat_accuracy.py --model sat-12l-sm "
      "--backend onnx --stride 256 --batch 32 --threads 12")
    w(".venv/bin/python scripts/speed/sat_accuracy.py --model sat-3l-sm "
      "--backend torch --stride 64 --batch 32 --threads 12")
    w(".venv/bin/python scripts/speed/sat_accuracy.py --model sat-3l-sm "
      "--backend onnx --stride 64 --batch 32 --threads 1   # stability")
    w("# measurement 1 throughput, one process per (config, threads):")
    w(".venv/bin/python scripts/speed/sat_timing.py --model sat-3l-sm "
      "--backend onnx --stride 64 --batch 32 --threads 4 --text-set "
      "time2")
    w("# the full matrix (sequential driver, resumable; stopped at "
      "58/104):")
    w("nohup .venv/bin/python scripts/speed/run_matrix.py > "
      "results/speed/logs/matrix_driver.log 2>&1 &")
    w("# this report:")
    w(".venv/bin/python scripts/speed/make_report.py")
    w("```")
    w("")
    w("Stopped-not-run scripts (ready, see docstrings): "
      "`scripts/speed/sat_breakdown.py` (measurement 2), "
      "`scripts/speed/export_onnx_pilot.py` + "
      "`scripts/speed/bench_micro.py` (measurement 5).")
    w("")

    # ---- raw data --------------------------------------------------------
    w("## Raw data (JSON)")
    w("")
    w("- `results/speed/bench_text.json` - cuts, modes, counts")
    w("- `results/speed/acc/*.json` - 30 accuracy runs (25 planned + "
      "thread-stability; one stray s512b32 t4)")
    w("- `results/speed/time/*.json` - 30 timing runs, each with per-rep "
      "times, per-slice split, gate poll logs, suspend events")
    w("- `results/speed/tok_stats.json`, `results/speed/mflops.json`")
    w("- `results/speed/activity.jsonl` - own-activity ledger for the "
      "load gate")
    w("- `results/speed/logs/` - driver + per-run stdout")
    w("")

    # ---- limitations -----------------------------------------------------
    w("## Limitations")
    w("")
    w("- Timing text is 2 slices (39,462 chars), not all 20; the planned "
      "bench20 cross-check was stopped.  Per-slice splits inside the "
      "JSONs let the en/ko cost asymmetry be accounted for.")
    w("- sat-12l-sm, sat-3l (ONNX) and PyTorch sat-3l-sm throughput "
      "cells, the sat-12l-sm 1-thread subset run, the stage breakdown "
      "and the MicroSplit benchmark are missing entirely (stopped).")
    w("- 12-thread runs on a 6-core SMT CPU gain little over 4 threads; "
      "governor is `powersave` (laptop, unplugged behavior not "
      "controlled).")
    w("- One accuracy model download stall (sat-1l-sm s64b128, "
      "~50 min) happened because of a concurrent HF download; the "
      "accuracy itself was healthy (total compute 1.1 min) and is "
      "unaffected.")
    w("- Accuracy runs recorded single-pass wall times at 12 threads "
      "under no gate; treat them as informal only.")
    w("")

    out = cs.OUT / "SPEED_PROFILE.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(L)} lines)")

    # research notes copy
    rn = (cs.ROOT / "research_notes" /
          "Tenfold faster sentence segmentation" /
          "measured_speed_profile.md")
    rn.parent.mkdir(parents=True, exist_ok=True)
    rn.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"copied to {rn}")


if __name__ == "__main__":
    main()
