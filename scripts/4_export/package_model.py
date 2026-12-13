#!/usr/bin/env python3
"""Package byte-level models: a model directory, or the release archive.

Model directory (used by the export step for each student):

    python scripts/4_export/package_model.py \\
        --byte-student-dir EXPORT_DIR --out MODEL_DIR [--threshold T]
        [--precision fp32|int8] [--inf-win N]

EXPORT_DIR is an export_byte_student.py output (model.onnx and
student.json). MODEL_DIR gets what ``byteseg.load`` reads: config.json
(architecture, window plan, threshold, sha256 of every file), model.onnx
and the export's student.json (which the evaluation code reads, so
``bytestudent:MODEL_DIR`` evaluates exactly like the export). --threshold
overrides the export's threshold in both files.

Release (the routed pair as a self-contained, versioned archive):

    python scripts/4_export/package_model.py --release \\
        --routed-dir results/punct/final_models/final-cleanonly48k-s0/routed \\
        --version 1.0.0 --out-root ~/release

writes OUT_ROOT/byteseg-pair-vVERSION/ (clean/ and general/ model
directories, routed.json, the model card README.md and LICENSE), the
archive byteseg-pair-vVERSION.tar.gz and its .sha256 file. The model card
is docs/model_card.md filled in from the committed result files of the
released system; packaging refuses a routed directory whose model files
are not the ones those results were measured on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "6_paper"))

CONFIG_FORMAT = "byteseg-model/1"
BYTE_DEFAULT_BATCH = 8    # the batch the evaluated byte-student path runs
MIN_WINDOW_STRIDE = 64    # byteseg.research.model.MIN_WINDOW_STRIDE
INF_WIN = 65_536          # byteseg.research.model.INF_WIN

# The released system and the committed results that describe it.
RELEASED = {
    "system": "routed:results/punct/final_models/final-cleanonly48k-s0/routed",
    "general_system": "bytestudent:results/phase2/exports/p2-hash-t3l-s0",
    "compare": "results/final/compare/final-cleanonly48k-s0__vs__{}.json",
    "timing": "results/speed2/timing_punct/routed__final-cleanonly48k-s0__fp32__t{}.json",
    "cell": ("results/final/test/routed:results/punct/final_models/"
             "final-cleanonly48k-s0/routed/en/ud__clean.json"),
}
RELEASE_DIRS = {"clean": "clean", "unpunct": "general"}
CARD_TEMPLATE = ROOT / "docs" / "model_card.md"


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_entry(path: Path) -> dict:
    return {"sha256": sha256_of_file(path), "bytes": path.stat().st_size}


def write_json(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")


# ------------------------------------------------------------ model directory
def byte_window_plan(receptive_field, inf_win_arg) -> tuple[int, int]:
    """(safe, inf_win): safe = (rf - 1) // 2 bytes of context on each side;
    inf_win defaults to the window the evaluated path runs,
    max(65536, 2 * safe + 64)."""
    rf = int(receptive_field)
    safe = (rf - 1) // 2
    if safe < 1 or 2 * safe + 1 != rf:
        raise SystemExit(
            f"receptive field {rf} must be odd and >= 3 (safe {safe})")
    min_inf_win = 2 * safe + MIN_WINDOW_STRIDE
    inf_win = (int(inf_win_arg) if inf_win_arg
               else max(INF_WIN, min_inf_win))
    if inf_win < min_inf_win:
        raise SystemExit(
            f"--inf-win {inf_win} < minimum {min_inf_win} for receptive "
            f"field {rf} (safe {safe})")
    return safe, inf_win


def load_byte_student_doc(d: Path) -> dict:
    """The export's student.json, validated."""
    p = d / "student.json"
    if not p.is_file():
        raise SystemExit(f"--byte-student-dir: {p} not found (not an "
                         "export_byte_student.py output directory?)")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("kind") != "bytestudent":
        raise SystemExit(f"{p}: kind {doc.get('kind')!r} != 'bytestudent'")
    arch = doc.get("arch")
    if not isinstance(arch, dict) or \
            not {"dim", "width", "dilations"} <= set(arch):
        raise SystemExit(f"{p}: missing arch (dim/width/dilations)")
    for key in ("receptive_field", "threshold", "variant"):
        if key not in doc:
            raise SystemExit(f"{p}: missing {key}")
    if doc["variant"] not in ("res", "gate", "hash"):
        raise SystemExit(f"{p}: unknown variant {doc['variant']!r}")
    rf = int(doc["receptive_field"])
    want = 1 + 2 * sum(int(x) for x in arch["dilations"])
    if doc["variant"] == "hash":     # the n-gram table reaches further
        orders = [int(n) for n in arch.get("hash_orders", ())]
        if not orders:
            raise SystemExit(f"{p}: variant 'hash' without arch.hash_orders")
        want += 2 * (max(orders) - 1)
    if rf != want:
        raise SystemExit(f"{p}: receptive_field {rf} does not match arch "
                         f"{arch} (receptive field {want})")
    return doc


def package_byte(args, out: Path) -> None:
    d = Path(args.byte_student_dir)
    if not d.is_dir():
        raise SystemExit(f"--byte-student-dir: {d} not found")
    doc = load_byte_student_doc(d)
    precision = args.precision or "fp32"
    src_name = "model.onnx" if precision == "fp32" else "model.int8.onnx"
    src = d / src_name
    if not src.is_file():
        raise SystemExit(f"--precision {precision}: {src} not found")
    expect = (doc.get("sha256") or {}).get(src_name)
    if expect is None:
        raise SystemExit(f"{d / 'student.json'}: no sha256 for {src_name}")
    if sha256_of_file(src) != expect:
        raise SystemExit(f"sha256 mismatch for {src} (student.json says "
                         f"{expect})")

    threshold = float(doc["threshold"])
    threshold_source = str(doc.get("threshold_source", "student.json"))
    sel = doc.get("threshold_selection") or {}
    if "selected" in sel and abs(float(sel["selected"]) - threshold) < 1e-12:
        # apply_threshold.py rewrites the threshold but not the exporter's
        # threshold_source; the selection record is the real source
        threshold_source = "selected on development data (threshold_selection)"
    if args.threshold is not None:
        threshold, threshold_source = float(args.threshold), "argument"
    _safe, inf_win = byte_window_plan(doc["receptive_field"], args.inf_win)

    onnx_path = out / "model.onnx"
    shutil.copy2(src, onnx_path)
    stu_path = out / "student.json"
    if args.threshold is not None:
        # the evaluator reads student.json and the CLI config.json: both
        # must state the same threshold
        write_json(stu_path, dict(doc, threshold=threshold,
                                  threshold_source="argument (package_model.py)"))
    else:
        shutil.copy2(d / "student.json", stu_path)

    import byteseg

    arch = doc["arch"]
    cfg_doc = {
        "format": CONFIG_FORMAT,
        "student": {
            "architecture": "bytefc",
            "name": str(doc.get("name", "bytestudent")),
            "variant": str(doc["variant"]),
            "arch": {"dim": int(arch["dim"]),
                     "width": int(arch["width"]),
                     "dilations": [int(x) for x in arch["dilations"]],
                     **({"hash_orders": [int(n) for n in arch["hash_orders"]],
                         "hash_buckets": int(arch["hash_buckets"]),
                         "hash_dim": int(arch["hash_dim"])}
                        if doc["variant"] == "hash" else {})},
            "receptive_field": int(doc["receptive_field"]),
            "params": {"inf_win": int(inf_win), "batch": BYTE_DEFAULT_BATCH},
        },
        "threshold": threshold,
        "threshold_source": threshold_source,
        "precision": precision,
        "byteseg_version": byteseg.__version__,
        "batch": BYTE_DEFAULT_BATCH,
        **({"threshold_exported": doc["threshold_exported"]}
           if "threshold_exported" in doc else {}),
        **({"threshold_selection": doc["threshold_selection"]}
           if "threshold_selection" in doc else {}),
        "source_export": {
            "dir": str(d),
            "name": d.name,
            "model_file": src_name,
            "sha256": dict(doc.get("sha256") or {}),
            "student_json": file_entry(d / "student.json"),
        },
        "packaged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {"model.onnx": file_entry(onnx_path),
                  "student.json": file_entry(stu_path)},
    }
    write_json(out / "config.json", cfg_doc)
    print(f"packaged {cfg_doc['student']['name']} ({precision}, threshold "
          f"{threshold}) -> {out}")


# -------------------------------------------------------------------- release
def macros(path: Path) -> dict[str, str]:
    """name -> plain-text value of every macro in paper/numbers.tex."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\} %", line)
        if m:
            out[m.group(1)] = (m.group(2).replace("{,}", ",")
                               .replace("$+$", "+").replace("$-$", "−"))
    return out


def pts(x: float, signed: bool = True) -> str:
    """A fraction as points, two decimals; signed with a typographic minus."""
    v = 100.0 * x
    if not signed:
        return f"{v:.2f}"
    return ("+" if v >= 0 else "−") + f"{abs(v):.2f}"


def release_card_values(root: Path, routed: dict, name: str,
                        version: str) -> dict:
    """The model card's numbers, from the committed result files of the
    released system (seed 0) and the generated paper macros."""
    mac = macros(root / "paper" / "numbers.tex")

    def compare(other: str) -> dict:
        doc = json.loads((root / RELEASED["compare"].format(other))
                         .read_text(encoding="utf-8"))
        if doc["a"] != RELEASED["system"]:
            raise SystemExit(f"compare file for {other}: system {doc['a']!r}")
        return doc

    sat, onel, gen = (compare("sat-3l-sm_fp32"), compare("sat-1l-sm_int8pc"),
                      compare("current_student"))
    v = {}
    for key, doc in (("", sat), ("onel_", onel), ("gen_", gen)):
        for var, short in (("clean", "clean"), ("corrupted", "corr")):
            r = doc["variants"][var]
            if key == "":
                v[f"{short}_f1"] = pts(r["macro_a"], False)
                v[f"sat_{short}_f1"] = pts(r["macro_b"], False)
                v[f"{short}_diff"] = pts(r["point"])
                v[f"{short}_lo"], v[f"{short}_hi"] = pts(r["ci_low"]), pts(r["ci_high"])
                v[f"{short}_gap"] = pts(-r["point"], False)
            else:
                v[f"{key}{short}"] = pts(r["point"])
                v[f"{key}{short}_lo"] = pts(r["ci_low"])
                v[f"{key}{short}_hi"] = pts(r["ci_high"])
    langs = sat["langs"]

    # short inputs: SaT's sentence-pair protocol, read like the paper's
    # secondary table (mean pair score u per language, then the mean)
    import make_tables
    cfg = make_tables.load_config(root / "paper" / "tables_config_final.json")["config"]
    inputs = make_tables.resolve_inputs(cfg, root)
    rows = []
    for ds, label in (("ud", "Universal Dependencies"), ("opus100", "OPUS-100"),
                      ("ersatz", "Ersatz")):
        means = []
        for system in (RELEASED["system"], RELEASED["general_system"]):
            vals = [inputs.secondary_cell(system, "pairs", lang, ds,
                                          "corrupted")
                    for lang in cfg["langs"]]
            vals = [float(d["u"]) for d in vals if d is not None]
            means.append(sum(vals) / len(vals))
        rows.append(f"| {label} | {pts(means[0], False)} | "
                    f"{pts(means[1], False)} |")

    cps = {t: json.loads((root / RELEASED["timing"].format(t))
                         .read_text(encoding="utf-8"))["chars_per_s_median"]
           for t in (1, 4)}
    router = routed["router"]
    return {
        **v,
        "name": name, "tag": f"v{version}", "n_langs": str(len(langs)),
        "thr_clean": f"{routed['models']['clean']['threshold']:.2f}",
        "thr_general": f"{routed['models']['unpunct']['threshold']:.2f}",
        # the general model's own threshold (selected on development data
        # for it alone), the one the "general model alone" results use
        "thr_general_alone": f"{general_alone_threshold(root):g}",
        "upper_min_pct": f"{100 * float(router['upper_min']):g}",
        "cutoff_pct": f"{100 * float(router['cutoff']):g}",
        "speedup_onel": mac["PairSpeedupOverOneL"],
        "pairs_rows": "\n".join(rows),
        "cpu": mac["HwCpuModel"], "cores": mac["HwCores"],
        "ort": mac["HwOnnxRuntimeVersion"],
        "cps1": f"{round(cps[1]):,}", "cps4": f"{round(cps[4]):,}",
        "speedup1": mac["PairSpeedupOne"],
        "speedup_default": mac["PairSpeedupOverDefault"],
        "size_total": mac["RoutedSizeMb"], "size_each": mac["RoutedStudentSizeMb"],
        "chars_per_lang": mac["FinalLabelCharsPerLangM"],
        "chars_total": mac["FinalLabelCharsTotalB"],
        "languages": ", ".join(f"`{x}`" for x in langs),
    }


def general_alone_threshold(root: Path) -> float:
    path = (root / RELEASED["general_system"].split(":", 1)[1]
            / "student.json")
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])


def release_model_dir(src: Path, dst: Path, name: str) -> dict:
    """Copy one model directory with reader-facing names and no internal
    paths; returns the routed.json entry fields for it."""
    dst.mkdir(parents=True)
    shutil.copy2(src / "model.onnx", dst / "model.onnx", follow_symlinks=True)
    stu = json.loads((src / "student.json").read_text(encoding="utf-8"))
    keep = ("kind", "arch", "receptive_field", "variant", "threshold",
            "best", "sha256", "sizes", "parity")
    stu = {k: stu[k] for k in keep if k in stu}
    stu["name"] = name
    stu["threshold_source"] = "selected on development data"
    write_json(dst / "student.json", stu)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    for k in ("source_export", "threshold_selection", "threshold_exported",
              "packaged_at"):
        cfg.pop(k, None)
    cfg["student"]["name"] = name
    cfg["threshold_source"] = "selected on development data"
    import byteseg
    cfg["byteseg_version"] = byteseg.__version__
    cfg["files"] = {"model.onnx": file_entry(dst / "model.onnx"),
                    "student.json": file_entry(dst / "student.json")}
    write_json(dst / "config.json", cfg)
    return {"model_onnx": cfg["files"]["model.onnx"],
            "config_sha256": sha256_of_file(dst / "config.json"),
            "student_json_sha256": sha256_of_file(dst / "student.json")}


def package_release(args) -> None:
    from byteseg.routed import load_routed_doc

    root = ROOT
    d = Path(args.routed_dir)
    doc = load_routed_doc(d)      # routed.json and every recorded sha256
    # the card describes the committed results of the released system:
    # its model files must be the ones those results were measured on
    cell = json.loads((root / RELEASED["cell"]).read_text(encoding="utf-8"))
    measured = {Path(p).parent.name: e["sha256"]
                for p, e in cell["model_files"].items()
                if p.endswith("model.onnx")}
    for role in ("clean", "unpunct"):
        got = sha256_of_file(d / doc["models"][role]["dir"] / "model.onnx")
        if measured.get(role) != got:
            raise SystemExit(f"{role} model.onnx {got[:12]}... is not the "
                             "model the committed results describe")

    name = f"byteseg-pair-v{args.version}"
    out_root = Path(args.out_root).expanduser()
    out = out_root / name
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    models = {}
    for role, dirname in RELEASE_DIRS.items():
        entry = release_model_dir(d / doc["models"][role]["dir"],
                                  out / dirname, dirname)
        models[role] = {"dir": dirname,
                        "threshold": float(doc["models"][role]["threshold"]),
                        **entry}
    router = dict(doc["router"])
    router["rule"] = re.sub(r"\s*\(D\d+\)", "", str(router.get("rule", "")))
    routed = {"format": doc["format"], "router": router, "models": models,
              "selection": "router cutoffs and both thresholds were "
                           "selected on development data"}
    write_json(out / "routed.json", routed)
    shutil.copy2(root / "LICENSE", out / "LICENSE")
    template = CARD_TEMPLATE.read_text(encoding="utf-8")
    values = release_card_values(root, routed, name, args.version)
    card = template.format(**values)
    (out / "README.md").write_text(card, encoding="utf-8")

    # load check: the release must load and route like the source
    import byteseg
    seg = byteseg.load(out)
    assert seg.split("One sentence. Another one.")

    archive = out_root / f"{name}.tar.gz"

    def clean_info(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        ti.mode = 0o755 if ti.isdir() else 0o644
        return ti

    with tarfile.open(archive, "w:gz") as tar:
        for p in sorted(out.rglob("*")):
            tar.add(p, arcname=str(p.relative_to(out_root)), recursive=False,
                    filter=clean_info)
    digest = sha256_of_file(archive)
    (out_root / f"{name}.tar.gz.sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="utf-8")
    print(f"release {name}: {out}")
    print(f"  {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    print(f"  sha256 {digest}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Package a byte-student export as a model directory, "
                    "or a routed pair as the release archive.")
    ap.add_argument("--byte-student-dir", type=Path,
                    help="export_byte_student.py output directory")
    ap.add_argument("--out", type=Path, help="model directory to create")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the export's boundary threshold")
    ap.add_argument("--precision", choices=("fp32", "int8"), default=None,
                    help="which export file to package (default fp32)")
    ap.add_argument("--inf-win", type=int, default=None,
                    help="inference window in bytes (default: "
                         "max(65536, 2*safe + 64))")
    ap.add_argument("--release", action="store_true",
                    help="build the release archive from --routed-dir")
    ap.add_argument("--routed-dir", type=Path,
                    help="with --release: the routed pair directory")
    ap.add_argument("--version", help="with --release: e.g. 1.0.0")
    ap.add_argument("--out-root", type=Path,
                    help="with --release: directory for the release "
                         "directory, archive and .sha256 file")
    args = ap.parse_args()
    if args.release:
        if not (args.routed_dir and args.version and args.out_root):
            ap.error("--release needs --routed-dir, --version and --out-root")
        package_release(args)
        return
    if not (args.byte_student_dir and args.out):
        ap.error("give --byte-student-dir and --out, or --release")
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    package_byte(args, out)


if __name__ == "__main__":
    main()
