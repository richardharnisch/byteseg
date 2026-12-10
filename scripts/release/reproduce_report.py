#!/usr/bin/env python
"""Reporting and plumbing of scripts/release/reproduce.sh (Q38): the
one-command reproduction of the paper's main table and speed table from
a RELEASED model directory.

Subcommands (reproduce.sh calls them; the functions are importable for
tests):

  preflight    pure validation, no side effects: checks the release
               directory (model.onnx + student.json; the sha256 map, when
               student.json carries one, must match model.onnx), refuses
               an --out inside results/final or inside the real test tree
               (data/sateval/evalsets), refuses --split dev on the real
               test tree, checks the evalsets root and the thread list,
               then prints the canonical run parameters as KEY=VALUE
               lines (shlex.quoted; reproduce.sh evals them).

  make-alias   --split test only: build <out>/evalsets as a directory of
               per-file symlinks to the evalsets root.  run_eval treats
               an evalsets root at/inside data/sateval/evalsets as the
               REAL test tree and would log to the ONE real log
               (results/final/TEST_LOG.jsonl); evaluating through the
               alias (same files, same sha256, a path outside the real
               tree) keeps the reproduction's own test-access log under
               <out> and never appends to the real one.

  report       steps 2-5 of the reproduction: looks the packaged model's
               sha256 up among the committed exports, compares the
               reproduced cells with the committed cells of the same
               student (per-cell F1 difference, cells identical to 4
               decimals, macro difference), renders the main-table rows
               of the compare.py run against the committed SaT
               reference, renders the speed-table rows from the timing
               JSONs against the committed optimized SaT records of
               results/speed2/timing_d31 (with both records' machine
               fields side by side), writes <out>/REPRODUCTION.md and
               exits 0 only if every step ran.

Variant naming: the test split evaluates clean+corrupted (the adopted
corrupted build since D19); the dev split evaluates clean+sacrene -- the
name the committed dev cells use for the same build (the devsets tree
has no "corrupted" alias cells).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATASETS = ("ud", "opus100", "ersatz")
VARIANTS_BY_SPLIT = {"test": ("clean", "corrupted"),
                     "dev": ("clean", "sacrene")}
SAT_REFERENCE = "fastsat:sat-3l-sm:s256:fp32"
MARGIN_CLEAN = -0.5
MARGIN_CORRUPTED = -1.0
REAL_TEST_TREE = ROOT / "data" / "sateval" / "evalsets"

# where the committed exports and the committed cells of each split live.
# Each pattern pairs with how the export's NAME is derived from the
# student.json path: "parent" (results/phase2/exports/<name>/student.json)
# or "grandparent" (results/phase1/runs/<name>/export/student.json, where
# <name> is the training run - the name the committed system ids carry).
EXPORT_PATTERNS = {
    "test": (("results/phase2/exports/*/student.json", "parent"),),
    "dev": (("results/phase1/runs/*/export/student.json", "grandparent"),
            ("results/phase1/diag/exports/*/student.json", "parent"),
            ("results/phase2/exports/*/student.json", "parent"),
            ("results/speed2/bytestudents/*/student.json", "parent")),
}
CELLS_ROOTS = {
    "test": ("results/final/test",),
    "dev": ("results/phase1/dev/cells", "results/final/dev"),
}
# the committed optimized SaT speed records (D31; the paper's machine)
D31_DIR = ROOT / "results" / "speed2" / "timing_d31"


def die(msg: str) -> "SystemExit":
    return SystemExit(f"REFUSING: {msg}")


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:                                       # noqa: BLE001
        pass
    return "unknown"


def resolve_langs(langs: str) -> list[str]:
    """--langs as a shell string: 'all' or space-separated ISO codes."""
    parts = langs.split()
    if not parts:
        raise die("--langs is empty")
    if parts == ["all"]:
        from microsplit import final_eval as fe

        return list(fe.MAIN_TABLE_LANGS)
    return parts


def load_release(model_dir: Path) -> dict:
    """The release directory's identity (package_model.py --byte-student-dir
    output): student.json + model.onnx (+ config.json when present).

    Refuses a directory whose student.json does not carry what the
    evaluator needs (arch, receptive_field, threshold) or whose sha256
    map disagrees with the packaged model.onnx."""
    model_dir = Path(model_dir)
    for name, what in (("model.onnx", "the ONNX model"),
                       ("student.json", "the student's record")):
        if not (model_dir / name).is_file():
            raise die(f"{model_dir} has no {name} ({what}); not a released "
                      "model directory (package_model.py --byte-student-dir "
                      "output?)")
    try:
        student = read_json(model_dir / "student.json")
    except json.JSONDecodeError as e:
        raise die(f"{model_dir / 'student.json'}: invalid JSON: {e}")
    for key in ("arch", "receptive_field", "threshold"):
        if key not in student:
            raise die(f"{model_dir / 'student.json'} misses {key!r}, which "
                      "bytestudent:<dir> evaluation requires")
    expect = (student.get("sha256") or {}).get("model.onnx")
    sha = sha256_of_file(model_dir / "model.onnx")
    if expect is not None and expect != sha:
        raise die(f"{model_dir / 'model.onnx'} sha256 {sha[:16]}... != "
                  f"student.json's {expect[:16]}...: the release directory "
                  "is inconsistent; re-run package_model.py")
    config = read_json(model_dir / "config.json") \
        if (model_dir / "config.json").is_file() else None
    return {"dir": model_dir, "student": student, "config": config,
            "sha256": sha,
            "name": str(student.get("name", model_dir.name)),
            "threshold": float(student["threshold"]),
            "threshold_source": str(student.get("threshold_source", "")),
            "threshold_selection": student.get("threshold_selection"),
            "threshold_exported": student.get("threshold_exported"),
            "variant": str(student.get("variant", "")),
            "receptive_field": int(student["receptive_field"]),
            "arch": student["arch"]}


# ---------------------------------------------------------------------------
# step 2: the committed export and cells of the same student
# ---------------------------------------------------------------------------

def find_matching_exports(repo: Path, split: str, model_sha: str) -> list[dict]:
    """Committed export directories whose student.json records the packaged
    model's sha256 (any .onnx entry of the map, so an int8 release matches
    its export's model.int8.onnx).  The name is the export directory (or
    the training run for the phase1 runs/<name>/export layout) - the name
    the committed system ids carry."""
    repo = Path(repo)
    out = []
    for pattern, name_mode in EXPORT_PATTERNS[split]:
        for p in sorted(repo.glob(pattern)):
            try:
                doc = read_json(p)
            except (OSError, json.JSONDecodeError):
                continue
            for fname, sha in (doc.get("sha256") or {}).items():
                if fname.endswith(".onnx") and sha == model_sha:
                    name = (p.parent.name if name_mode == "parent"
                            else p.parents[1].name)
                    out.append({"student_json": p, "dir": p.parent,
                                "name": name, "doc": doc})
                    break
    return out


def cell_model_sha(doc: dict):
    """The sha256 of the model.onnx a cell JSON was evaluated with (the
    bytestudent cells record the export's model.onnx under model_files)."""
    for fname, rec in (doc.get("model_files") or {}).items():
        if fname.endswith("model.onnx") and isinstance(rec, dict):
            return rec.get("sha256")
    return None


def find_committed_systems(repo: Path, split: str, model_sha: str,
                           export_names: list[str]) -> dict[str, dict]:
    """{system_id: {"root": cells root, "n_cells": total, "path": sid dir}}
    for the committed cell trees whose model.onnx sha256 matches.

    The committed system id embeds the export's path ON THE MACHINE THAT
    RAN THE EVALUATION (e.g. the Phase-1 dev cells name
    /home/richard/sat-cascade-src/...), so the cells are located by
    scanning the committed cells roots for cell JSONs whose path contains
    one of the matched export names and whose model sha matches -- the
    sha is the authority, the name only narrows the scan."""
    repo = Path(repo)
    matches: dict[str, dict] = {}
    for rel_root in CELLS_ROOTS[split]:
        root = repo / rel_root
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.json")):
            if "__" not in p.name:        # cells are <dataset>__<variant>.json
                continue
            rel = str(p.relative_to(root))
            if export_names and not any(n in rel for n in export_names):
                continue
            try:
                doc = read_json(p)
            except (OSError, json.JSONDecodeError):
                continue
            if cell_model_sha(doc) != model_sha:
                continue
            sid = str(doc.get("system_id", ""))
            if not sid:
                continue
            if sid not in matches:
                sid_dir = p.parent.parent
                n = sum(1 for q in sid_dir.rglob("*.json")
                        if "__" in q.name)
                matches[sid] = {"root": str(root), "path": str(sid_dir),
                                "n_cells": n,
                                "threshold": doc.get("threshold")}
    return matches


def choose_committed_system(release: dict,
                            systems: dict[str, dict]) -> tuple[str, bool]:
    """(system id, threshold-matched?) of the committed cell tree to
    compare with: the one evaluated at the RELEASE's threshold (a model
    can exist in several exports, e.g. a D35 re-thresholded copy, and
    only same-threshold cells compare like for like), the largest such
    tree; any tree when none matches (reported as a warning)."""
    same_thr = {s: v for s, v in systems.items()
                if v.get("threshold") == release["threshold"]}
    pool = same_thr or systems
    return max(pool, key=lambda s: pool[s]["n_cells"]), bool(same_thr)


def read_grid_cells(cells_root: Path, system_id: str, langs: list[str],
                    datasets, variants) -> dict[tuple, dict]:
    """{(lang, dataset, variant): cell doc} for the cells present in the
    grid (a missing file is simply absent from the result)."""
    out = {}
    base = Path(cells_root) / system_id
    for lang in langs:
        for ds in datasets:
            for var in variants:
                p = base / lang / f"{ds}__{var}.json"
                if p.is_file():
                    out[(lang, ds, var)] = read_json(p)
    return out


def macro_f1(cell_f1s: dict, langs, datasets) -> float:
    """SaT's aggregation: per-language mean over the datasets present,
    macro over languages."""
    per_lang = []
    for lang in langs:
        vals = [cell_f1s[(lang, ds)] for ds in datasets
                if (lang, ds) in cell_f1s]
        if vals:
            per_lang.append(sum(vals) / len(vals))
    return sum(per_lang) / len(per_lang) if per_lang else float("nan")


def compare_committed(repro: dict, committed: dict, langs, datasets,
                     variants) -> dict:
    """Per-cell and macro comparison of the reproduced cells with the
    committed cells of the same student.

    'Identical to 4 decimals' means round(f1, 4) == round(f1, 4) of the
    committed cell (F1s are 0-1); differences are reported in F1 POINTS
    (x100), like compare.py."""
    rows = []
    by_variant: dict[str, dict] = {}
    for key in sorted(repro):
        lang, ds, var = key
        r = float(repro[key]["f1"])
        c = committed.get(key)
        if c is None:
            rows.append({"lang": lang, "dataset": ds, "variant": var,
                         "reproduced_f1": r, "committed_f1": None,
                         "diff_points": None,
                         "identical_4dp": False,
                         "evalset_sha_match": None})
            continue
        cf = float(c["f1"])
        diff = (r - cf) * 100.0
        sha_match = (repro[key].get("evalset_sha256")
                     == c.get("evalset_sha256"))
        rows.append({"lang": lang, "dataset": ds, "variant": var,
                     "reproduced_f1": r, "committed_f1": cf,
                     "diff_points": diff,
                     "identical_4dp": round(r, 4) == round(cf, 4),
                     "evalset_sha_match": sha_match})
        pair = by_variant.setdefault(var, {"repro": {}, "comm": {}})
        if sha_match:                    # never pair different builds
            pair["repro"][(lang, ds)] = r
            pair["comm"][(lang, ds)] = cf
    compared = [r for r in rows if r["committed_f1"] is not None]
    n_identical = sum(1 for r in compared if r["identical_4dp"])
    diffs = [abs(r["diff_points"]) for r in compared]
    macros = {}
    for var, pair in by_variant.items():
        m_r = macro_f1(pair["repro"], langs, datasets)
        m_c = macro_f1(pair["comm"], langs, datasets)
        macros[var] = {"reproduced": m_r, "committed": m_c,
                       "diff_points": (m_r - m_c) * 100.0}
    return {"rows": rows,
            "n_reproduced": len(repro),
            "n_committed_in_grid": len(committed),
            "n_compared": len(compared),
            "n_identical_4dp": n_identical,
            "n_sha_mismatch": sum(1 for r in compared
                                  if r["evalset_sha_match"] is False),
            "max_abs_diff_points": max(diffs) if diffs else 0.0,
            "macro_by_variant": macros,
            "committed_only": sorted(set(committed) - set(repro))}


# ---------------------------------------------------------------------------
# step 3: the main-table rows of the compare.py run
# ---------------------------------------------------------------------------

def render_main_rows(compare_doc: dict) -> list[str]:
    """The clean and corrupted (dev: sacrene) rows of the main table:
    student macro, SaT macro, difference with 95% CI, verdict."""
    lines = ["| variant | student macro F1 | SaT macro F1 | "
             "difference (points) | 95% CI (points) | verdict |",
             "|---|---:|---:|---:|---|---|"]
    for var, res in compare_doc.get("variants", {}).items():
        lines.append(
            f"| {var} | {res['macro_a'] * 100:.2f} "
            f"| {res['macro_b'] * 100:.2f} "
            f"| {res['point'] * 100:+.2f} "
            f"| [{res['ci_low'] * 100:+.2f}, {res['ci_high'] * 100:+.2f}] "
            f"| **{res['verdict']}** |")
    return lines


# ---------------------------------------------------------------------------
# step 4: the speed-table rows
# ---------------------------------------------------------------------------

def best_sat_record(d31_dir: Path, threads: int) -> dict | None:
    """The committed optimized SaT record (fastsat sat-3l-sm s256 int8pc)
    of results/speed2/timing_d31 for a thread count: the non-sweep,
    non-latency record with the highest median chars/s (the sweep files
    bracket the best batch; the chosen-batch record is the paper's)."""
    best = None
    for p in sorted(Path(d31_dir).glob(
            f"fastsat__sat-3l-sm__s256*int8pc__t{threads}.json")):
        if p.name.startswith("sweep__") or "__latency" in p.stem:
            continue
        doc = read_json(p)
        cps = doc.get("chars_per_s_median")
        if cps is None:
            continue
        if best is None or cps > best["chars_per_s"]:
            best = {"id": doc.get("id", p.stem), "chars_per_s": float(cps),
                    "machine": doc.get("machine"), "file": str(p)}
    return best


def speed_section(out: Path, threads_list: list[int], model_name: str,
                  d31_dir: Path) -> tuple[list[str], bool]:
    """The speed-table rows (student chars/s at each thread count and the
    speed-up over the committed optimized SaT records at the same thread
    counts), plus the machine warning.  -> (markdown lines, complete)."""
    out = Path(out)
    complete = True
    lines = ["| threads | student chars/s | student record | "
             "SaT chars/s (timing_d31) | SaT record | speed-up |",
             "|---:|---:|---|---:|---|---:|"]
    stu_machine, sat_machine = None, None
    for t in threads_list:
        p = out / "timing" / f"bytestudent__{model_name}__fp32__t{t}.json"
        sat = best_sat_record(d31_dir, t)
        stu = read_json(p) if p.is_file() else None
        cps = (stu or {}).get("chars_per_s_median")
        if stu is not None:
            stu_machine = stu_machine or stu.get("machine")
        if sat is not None:
            sat_machine = sat_machine or sat["machine"]
        if cps and sat:
            lines.append(
                f"| {t} | {cps:,.0f} | {stu.get('id', p.stem)} "
                f"| {sat['chars_per_s']:,.0f} | {sat['id']} "
                f"| {cps / sat['chars_per_s']:.1f}x |")
            continue
        complete = False
        sat_cell = (f"{sat['chars_per_s']:,.0f}" if sat else "-")
        sat_id = (sat["id"] if sat else "-")
        why = ("no student timing record" if stu is None
               else "no chars/s in the student timing record" if not cps
               else "no committed SaT record in timing_d31")
        lines.append(f"| {t} | MISSING | {p.name} | {sat_cell} | {sat_id} "
                     f"| - | ({why})")
    lines += ["", "Machines (the student was timed in this run, SaT on "
              "the paper's machine):", "",
              f"- student timing (this run): `{json.dumps(stu_machine)}`",
              f"- SaT reference (committed timing_d31): "
              f"`{json.dumps(sat_machine)}`", ""]
    if stu_machine and stu_machine == sat_machine:
        lines.append("The two records report the same CPU model and core "
                     "count, so the speed-up compares like with like (the "
                     "same model of machine; not necessarily the same unit "
                     "or the same thermal state).")
    else:
        lines.append(
            "WARNING: the SaT records come from the paper's machine "
            f"({(sat_machine or {}).get('model_name', 'unknown')}); the "
            "speed-up against them is only meaningful when this run's "
            "machine matches it, and the machine fields above differ (or "
            "one is missing).")
    return lines, complete


# ---------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------

def _inside(path: Path, tree: Path) -> bool:
    path = Path(path).resolve()
    tree = Path(tree).resolve()
    return path == tree or tree in path.parents


def cmd_preflight(args) -> None:
    model_dir = Path(args.model_dir)
    out = Path(args.out) if args.out else Path(
        os.environ.get("TMPDIR", "/tmp")) / \
        f"reproduce-{model_dir.name if model_dir.exists() else 'model'}"
    split = args.split
    if split not in VARIANTS_BY_SPLIT:
        raise die(f"--split {split!r}: expected test or dev")
    release = load_release(model_dir)          # refuses a broken release
    model_dir = Path(release["dir"])

    out_r = out.resolve()
    if _inside(out_r, ROOT / "results" / "final"):
        raise die(f"--out {out} resolves to {out_r}, inside "
                  f"{(ROOT / 'results' / 'final')}: a reproduction must "
                  "never write into the committed results tree (and "
                  "run_eval's default test log of an out-root there would "
                  "be the ONE real log). Keep --out outside the "
                  "repository, e.g. under $TMPDIR.")
    if _inside(out_r, REAL_TEST_TREE):
        raise die(f"--out {out} resolves to {out_r}, inside the real test "
                  f"tree {REAL_TEST_TREE}: the reproduction's evalsets "
                  "alias and cells must live outside it.")

    evalsets = Path(args.evalsets_root) if args.evalsets_root else \
        (REAL_TEST_TREE if split == "test"
         else ROOT / "data" / "sateval" / "devsets")
    evalsets_r = evalsets.resolve()
    if split == "dev" and _inside(evalsets_r, REAL_TEST_TREE):
        raise die(f"--split dev with --evalsets-root inside the real test "
                  f"tree {REAL_TEST_TREE}: dev must not read the test "
                  "sets (run_eval.py refuses this too).")
    if not evalsets_r.is_dir():
        raise die(f"the evalsets root {evalsets} ({evalsets_r}) does not "
                  "exist; point --evalsets-root at a benchmark build "
                  "(SETUP.md builds data/sateval/evalsets; "
                  "data/sateval/devsets for the dev split)")
    langs = resolve_langs(args.langs)
    threads = [int(x) for x in args.threads_list.split()]
    if not threads or any(t < 1 for t in threads):
        raise die(f"--threads-list {args.threads_list!r}: positive "
                 "integers expected")
    variants = VARIANTS_BY_SPLIT[split]
    kv = {
        "MODEL_DIR": str(model_dir),
        "MODEL_NAME": model_dir.name,
        "MODEL_SHA": release["sha256"],
        "OUT": str(out_r),
        "SPLIT": split,
        "EVALSETS": str(evalsets_r),
        "VARIANTS": " ".join(variants),
        "DATASETS": " ".join(DATASETS),
        "LANGS": " ".join(langs),
        "LANGS_ARG": args.langs,
        "THREADS_LIST": " ".join(str(t) for t in threads),
        "ALIAS": str(out_r / "evalsets") if split == "test" else "",
        "TEST_LOG": str(out_r / "TEST_LOG.jsonl") if split == "test" else "",
        "SAT_REFERENCE": SAT_REFERENCE,
        "SAT_CELLS_DIR": str(ROOT / "results" / "final" / split
                             / SAT_REFERENCE),
    }
    for k, v in kv.items():
        print(f"{k}={shlex.quote(str(v))}")


def cmd_make_alias(args) -> None:
    root = Path(args.root).resolve()
    alias = Path(args.alias)
    if _inside(alias, REAL_TEST_TREE):
        raise die(f"the alias {alias} would be inside the real test tree")
    if _inside(root, alias) or _inside(alias, root):
        raise die(f"the alias {alias} and the evalsets root {root} "
                  "overlap; the alias must be a fresh directory")
    n = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            if not fname.endswith(".jsonl"):
                continue
            src = Path(dirpath) / fname
            dst = alias / src.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            target = os.path.realpath(src)
            if dst.is_symlink():
                dst.unlink()
            os.symlink(target, dst)
            n += 1
    print(f"alias {alias}: {n} evalset file(s) -> {root}")


# ---------------------------------------------------------------------------
# the report (steps 2-5)
# ---------------------------------------------------------------------------

def run_eval_summary(log: Path):
    """run_eval's last 'cells: X evaluated, Y skipped, Z missing' line."""
    try:
        text = Path(log).read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.findall(r"cells: (\d+) evaluated, (\d+) skipped, "
                   r"(\d+) missing", text)
    if not m:
        return None
    done, skipped, missing = (int(x) for x in m[-1])
    return {"evaluated": done, "skipped": skipped, "missing": missing}


def build_report(args) -> tuple[str, bool]:
    out = Path(args.out)
    split = args.split
    variants = args.variants.split()
    datasets = args.datasets.split()
    langs = resolve_langs(args.langs)
    threads = [int(x) for x in args.threads_list.split()]
    release = load_release(args.model_dir)
    system_id = f"bytestudent:{release['dir']}"

    # ---- step 2: the committed cells of this student --------------------
    exports = find_matching_exports(ROOT, split, release["sha256"])
    committed_section = []
    step2_note = ""
    comparison = None
    committed_systems = {}
    if not exports:
        step2_note = ("no committed export's student.json records this "
                      f"model's sha256 ({release['sha256'][:16]}...); "
                      "compared with NOTHING")
        committed_section.append(step2_note)
    else:
        names = [e["name"] for e in exports]
        committed_systems = find_committed_systems(
            ROOT, split, release["sha256"], names)
        if not committed_systems:
            step2_note = (
                "the sha256 matches " + ", ".join(f"`{e['dir']}`"
                                                  for e in exports) +
                ", but no committed cell tree of that student records this "
                "model.onnx sha256 (the committed cells were evaluated "
                "with another precision of the same export?); compared "
                "with NOTHING")
            committed_section.append(step2_note)
        else:
            # the same model.onnx can exist in several committed exports
            # (e.g. a D35 re-thresholded copy); only the cells evaluated
            # at the RELEASE's threshold compare like for like
            sid, same_thr = choose_committed_system(release,
                                                    committed_systems)
            info = committed_systems[sid]
            if not same_thr:
                committed_section.append(
                    f"WARNING: no committed cell tree of this model was "
                    f"evaluated at the release's threshold "
                    f"{release['threshold']}; comparing with "
                    f"`{sid}` (threshold {info.get('threshold')})")
            committed = read_grid_cells(info["root"], sid, langs,
                                        datasets, variants)
            repro = read_grid_cells(out / "cells", system_id, langs,
                                    datasets, variants)
            comparison = compare_committed(repro, committed, langs,
                                           datasets, variants)
            comparison["system_id"] = sid
            comparison["root"] = info["root"]
            comparison["n_committed_total"] = info["n_cells"]
            committed_section.append(
                f"matched export(s): " +
                ", ".join(f"`{e['dir']}`" for e in exports))
            committed_section.append(
                f"committed cells: system id `{sid}` under "
                f"`{info['root']}` ({info['n_cells']} cell JSONs, "
                f"{len(committed)} in the requested grid)")
            if len(committed_systems) > 1:
                committed_section.append(
                    "other matching cell trees: " +
                    ", ".join(f"`{s}` ({committed_systems[s]['n_cells']})"
                              for s in committed_systems if s != sid))

    # ---- step 3: the compare.py rows -------------------------------------
    compare_doc = None
    compare_path = Path(args.compare_json)
    if compare_path.is_file():
        try:
            compare_doc = read_json(compare_path)
        except json.JSONDecodeError as e:
            compare_section = [f"the compare JSON {compare_path} is "
                               f"invalid: {e}"]
    if args.compare_status == "ok" and compare_doc is not None:
        compare_section = render_main_rows(compare_doc)
        compare_section += ["", f"compared languages: "
                           f"{compare_doc.get('n_compared_langs')}; "
                           f"margins clean {MARGIN_CLEAN:+.1f} / "
                           f"non-clean {MARGIN_CORRUPTED:+.1f} points; "
                           f"paired bootstrap "
                           f"{compare_doc.get('n_resamples')} resamples"]
        claim = compare_doc.get("claim")
        claim_text = (claim if claim
                      else "none (an overall verdict needs both the clean "
                           "and the corrupted variant)")
        compare_section += [f"overall claim: {claim_text}"]
    elif args.compare_status == "not-run":
        compare_section = ["NOT RUN (a prerequisite step failed; see the "
                           "steps table and compare.log)"]
    else:
        tail = ""
        try:
            text = (out / "compare.log").read_text(encoding="utf-8")
            tail = text.strip().splitlines()[-1][:300] if text.strip() \
                else ""
        except OSError:
            pass
        compare_section = [f"compare.py FAILED ({tail})"]

    # ---- step 4: speed -----------------------------------------------------
    if args.speed_status == "skipped":
        speed_lines = ["skipped (--skip-speed): the speed step was not "
                       "run; the speed table was NOT reproduced"]
        speed_complete = True
    else:
        speed_lines, speed_complete = speed_section(
            out, threads, Path(args.model_dir).name,
            Path(args.d31_dir))
        if not speed_complete:
            speed_lines = ["INCOMPLETE (a timing record is missing):",
                           *speed_lines]

    # ---- assemble -----------------------------------------------------------
    rls = run_eval_summary(out / "run_eval.log")
    n_cells = len(read_grid_cells(out / "cells", system_id, langs,
                                  datasets, variants))
    eval_ok = args.eval_status == "ok" and n_cells > 0
    step2_honest = (comparison is not None
                    or any("compared with NOTHING" in line
                           for line in committed_section))
    compare_ok = args.compare_status == "ok" and compare_doc is not None
    speed_ok = (args.speed_status == "skipped"
                or (args.speed_status == "ok" and speed_complete))
    all_ok = eval_ok and step2_honest and compare_ok and speed_ok

    L = []
    a = L.append
    a(f"# Reproduction of `{release['name']}` "
      f"(microsplit byte student, split: {split})")
    a("")
    a(f"- date: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; "
      f"git commit {git_commit()}")
    a(f"- released model: `{release['dir']}` "
      f"(model.onnx sha256 `{release['sha256']}`, "
      f"{(Path(args.model_dir) / 'model.onnx').stat().st_size / 1e6:.1f} MB)")
    prec = (release["config"] or {}).get("precision", "unknown")
    a(f"- threshold {release['threshold']} "
      f"({release['threshold_source']}); precision {prec}; variant "
      f"{release['variant'] or 'unknown'}; receptive field "
      f"{release['receptive_field']} bytes")
    if release["threshold_selection"]:
        a(f"- threshold-selection record (D35): "
          f"`{json.dumps(release['threshold_selection'])}`")
    else:
        a("- threshold-selection record: none in the release student.json")
    a(f"- languages: {args.langs} ({len(langs)} resolved); datasets: "
      f"{' '.join(datasets)}; variants: {' '.join(variants)}")
    a(f"- evalsets root: `{args.evalsets}`"
      + (" (evaluated through the per-file symlink alias "
         f"`{out / 'evalsets'}` so the run logs to its own test-access "
         "log, never the repository's real one)"
         if split == "test" else " (dev split: no test data is read)"))
    a("")
    a("## 1. Evaluation (run_eval.py)")
    a("")
    if args.eval_status == "ok":
        if rls:
            a(f"- cells: {rls['evaluated']} evaluated, {rls['skipped']} "
              f"skipped (existing), {rls['missing']} missing evalsets")
        else:
            a(f"- run summary line not found in {out / 'run_eval.log'}")
        if rls and rls["missing"]:
            a(f"- WARNING: {rls['missing']} evalset(s) missing in the "
              "requested grid (no cell was produced for them)")
    else:
        a(f"- FAILED (see {out / 'run_eval.log'})")
    a(f"- {n_cells} reproduced cell JSON(s) in the requested grid under "
      f"`{out / 'cells'}`")
    if split == "test":
        a(f"- test-access log of THIS run: `{out / 'TEST_LOG.jsonl'}` "
          "(the reproduction never appends to the repository's real "
          "results/final/TEST_LOG.jsonl)")
    else:
        a("- test-access log: none (the dev split reads no test data; "
          "run_eval.py logs only test-split runs)")
    a("")
    a("## 2. Committed cells of the same student")
    a("")
    for line in committed_section:
        a(f"- {line}")
    if comparison is not None:
        a("")
        a(f"- compared cells: {comparison['n_compared']} of "
          f"{comparison['n_reproduced']} reproduced (committed grid holds "
          f"{comparison['n_committed_in_grid']}); "
          f"**{comparison['n_identical_4dp']} identical to 4 decimals**")
        if comparison["n_sha_mismatch"]:
            a(f"- WARNING: {comparison['n_sha_mismatch']} compared "
              "cell(s) were evaluated on a different evalset build "
              "(evalset_sha256 differs)")
        a(f"- max |difference| {comparison['max_abs_diff_points']:.4f} "
          "points")
        for var, m in sorted(comparison["macro_by_variant"].items()):
            a(f"- macro F1 ({var}): reproduced {m['reproduced'] * 100:.2f}"
              f" vs committed {m['committed'] * 100:.2f}; difference "
              f"{m['diff_points']:+.4f} points")
        if comparison["committed_only"]:
            a("- committed cells without a reproduced partner: "
              + ", ".join(f"{l}/{d}__{v}" for l, d, v
                          in comparison["committed_only"]))
        a("")
        a("| lang | dataset | variant | reproduced F1 | committed F1 | "
          "diff (points) | =4dp |")
        a("|---|---|---|---:|---:|---:|---|")
        for r in comparison["rows"]:
            if r["committed_f1"] is None:
                a(f"| {r['lang']} | {r['dataset']} | {r['variant']} "
                  f"| {r['reproduced_f1']:.6f} | - | - | - |")
            else:
                a(f"| {r['lang']} | {r['dataset']} | {r['variant']} "
                  f"| {r['reproduced_f1']:.6f} "
                  f"| {r['committed_f1']:.6f} "
                  f"| {r['diff_points']:+.4f} "
                  f"| {'yes' if r['identical_4dp'] else 'NO'} |")
    a("")
    a("## 3. Main table vs SaT (compare.py)")
    a("")
    a(f"- reference: `{SAT_REFERENCE}` cells of "
      f"`{ROOT / 'results' / 'final' / split}`; claim margins "
      f"{MARGIN_CLEAN:+.1f} (clean) / {MARGIN_CORRUPTED:+.1f} "
      "(corrupted) points")
    a(f"- student system id of this run: `{system_id}`")
    a("")
    for line in compare_section:
        a(line)
    a("")
    a(f"- compare JSON: `{compare_path}`; markdown: "
      f"`{compare_path.with_suffix('.md')}`")
    a("")
    a("## 4. Speed (run_timing.py --preset paper --bytestudent)")
    a("")
    for line in speed_lines:
        a(line)
    a("")
    a("## 5. Steps")
    a("")
    a("| step | status |")
    a("|---|---|")
    a(f"| 1 evaluate the released model (run_eval.py) | "
      f"{'ok' if eval_ok else 'FAILED'} |")
    a(f"| 2 compare with the committed cells of the same student | "
      f"{'ok' if step2_honest else 'FAILED'} |")
    a(f"| 3 main table vs SaT (compare.py) | "
      f"{'ok' if compare_ok else 'FAILED' if args.compare_status != 'not-run' else 'NOT RUN'} |")
    a(f"| 4 speed table (run_timing.py) | "
      f"{'skipped' if args.speed_status == 'skipped' else ('ok' if speed_ok else 'FAILED')} |")
    a("| 5 this report (REPRODUCTION.md) | ok |")
    a("")
    a(f"**RESULT: {'PASS' if all_ok else 'FAIL'}** "
      "(exit 0 only if every step ran)")
    return "\n".join(L) + "\n", all_ok


def cmd_report(args) -> None:
    text, ok = build_report(args)
    out = Path(args.out)
    (out / "REPRODUCTION.md").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"\nwritten {out / 'REPRODUCTION.md'}")
    if not ok:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.
                                 RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preflight", help="validate; print KEY=VALUE params")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--split", default="test")
    p.add_argument("--langs", default="all")
    p.add_argument("--evalsets-root", default="")
    p.add_argument("--threads-list", default="1 4")
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("make-alias",
                       help="per-file symlink alias of the evalsets root")
    p.add_argument("--root", required=True)
    p.add_argument("--alias", required=True)
    p.set_defaults(func=cmd_make_alias)

    p = sub.add_parser("report", help="steps 2-5; write REPRODUCTION.md")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--langs", default="all")
    p.add_argument("--datasets", default=" ".join(DATASETS))
    p.add_argument("--variants", default="")
    p.add_argument("--threads-list", default="1 4")
    p.add_argument("--eval-status", choices=("ok", "failed"), required=True)
    p.add_argument("--compare-status",
                   choices=("ok", "failed", "not-run"), required=True)
    p.add_argument("--speed-status",
                   choices=("ok", "failed", "skipped"), required=True)
    p.add_argument("--evalsets", default="")
    p.add_argument("--compare-json", default="")
    p.add_argument("--d31-dir", default=str(D31_DIR))
    p.set_defaults(func=cmd_report)

    args = ap.parse_args()
    if args.cmd == "report":
        if not args.variants:
            args.variants = " ".join(VARIANTS_BY_SPLIT[args.split])
        if not args.evalsets:
            args.evalsets = str(
                (REAL_TEST_TREE if args.split == "test"
                 else ROOT / "data" / "sateval" / "devsets"))
        if not args.compare_json:
            args.compare_json = str(
                Path(args.out) / "compare" / "student_vs_sat.json")
    args.func(args)


if __name__ == "__main__":
    main()
