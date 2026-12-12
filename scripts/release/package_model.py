#!/usr/bin/env python
"""Package a student segmenter for release: a model directory for
``microsplit.Segmenter.load`` (Q12 installable inference package).

Input is either an existing ONNX export

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15 \\
        .venv/bin/python scripts/release/package_model.py \\
        --onnx results/speed2/students/s1_8L_d192_w128.onnx \\
        --config s1_8L_d192_w128 --out "$TMPDIR/models/s1-fp32"

or a trained checkpoint (run directory with best.pt/best.json/
run_config.json, exported like scripts/student/export_student.py):

    ... package_model.py --run results/student/p1a --out "$TMPDIR/models/s1"
        [--int8]   # dynamic per-channel quantization (QInt8), like
                   # export_student.py / quantize_sat.py

or a BYTE-level student export (scripts/student/export_byte_student.py
output directory; Q34):

    ... package_model.py --byte-student-dir results/student/byte_best \\
        --out "$TMPDIR/models/byte" [--precision int8]
        [--inf-win N]   # inference window in bytes (default: the
                        # evaluated path's, max(65536, 2*safe + 64))
        [--byte-checkpoint best.pt]
                        # the trainer's best.pt the export was made
                        # from: verified against the export and
                        # shipped as pytorch_model.pt (see below)

The output directory holds exactly what Segmenter.load reads:

- model.onnx: the fp32 or int8 student export (one precision per
  directory; --precision, default derived from the --onnx file name);
- config.json: format, student architecture name + parameters, threshold
  (+ its source), tokenizer name + revision, precision, microsplit
  package version, sha256 (+ size) of every file;
- tokenizer.json: facebookAI/xlm-roberta-base at the pinned revision
  (offline use; verified identical ids/offsets to transformers'
  AutoTokenizer - see src/microsplit/segmenter.py).  NOT written for
  byte models (they read raw UTF-8 bytes; no tokenizer exists);
- README.md: model card template, TODO fields for training data,
  results and licence.
- pytorch_model.pt (byte mode ONLY, and only with --byte-checkpoint):
  the trainer's weights as a PyTorch state dict plus the config fields
  and the threshold, for byte_student.load_release_weights (the
  [research] extra, torch); the torch-free inference package ignores
  it - Segmenter.load verifies only model.onnx (and student.json when
  present), so a release without it loads unchanged.

The tokenizer file comes from the Hugging Face cache at the pinned
revision (HF_HUB_OFFLINE=1 by default; override with --tokenizer-json
FILE or by unsetting the variable).  Model directories are large and
belong OUTSIDE the repository (e.g. under $TMPDIR).

Byte mode (--byte-student-dir) packages model.onnx (fp32) or
model.int8.onnx (--precision int8) as the package's model.onnx, writes
the release student.json, verifies both against the sha256 values
student.json records, and writes the byte window plan
(student.receptive_field -> safe = (rf-1)//2, overlap = 2*safe;
student.params.inf_win = the window ByteSegmenter runs, default
max(65536, 2*safe + 64) = microsplit.model.MicroSplit's default, the one
the evaluated OnnxByteStudent path uses).  config.json carries
student.architecture "bytefc", student.variant, student.arch
(dim/width/dilations), the threshold and the source student.json's
sha256 under "files".

The release student.json is the export's own record, carried verbatim
so that `bytestudent:<release dir>` evaluates exactly like
`bytestudent:<export dir>`: arch, receptive_field, threshold and
threshold_source, and - when the export has them (apply_threshold.py,
D35) - the threshold-selection record (threshold_selection /
threshold_exported).  `--threshold` overrides threshold and
threshold_source in the written copy (the evaluator reads student.json,
the CLI reads config.json; the two must agree).  config.json carries
the same threshold-selection record under its own keys plus a
source_export block (the export directory, its sha256 map and its
student.json's sha256) and the packaging time, so the release is
self-describing for scripts/release/reproduce.sh.

--routed-dir DIR packages a ROUTED system (D45, microsplit.routed.
RoutedSegmenter): a directory holding routed.json and two byte-student
model subdirectories (a make_routed.py output).  The release directory
holds both models' REAL files (symlinks dereferenced) under the same
subdirectory names, routed.json and a model card listing both models
and the router; nothing else.  --threshold/--precision/--inf-win/
--byte-checkpoint do not apply to this mode.

--byte-checkpoint best.pt adds the trainer's checkpoint to the byte
mode.  It is verified against the export BEFORE anything is written:
the export's student.json records the checkpoint's sha256
(source_checkpoint, written by export_byte_student.py), so the check
is digest equality; an export without that record is verified by
parity instead - the checkpoint rebuilt with
byte_student.load_checkpoint vs the model.onnx being packaged
(onnxruntime), on a fixed multilingual text of 4208 bytes, at the
export's own parity tolerance (max |sigmoid difference| < 1e-4; with
--precision int8 the parity fallback compares against the int8 file
and may honestly refuse - real exports always carry the sha256 record).
A mismatch refuses with a message.  The verified weights are then
shipped as pytorch_model.pt: the state dict, the ByteStudentConfig
fields as a plain dict and the threshold that matches the release's
student.json (--threshold included) - primitives and tensors only, so
the file loads with torch.load(..., weights_only=True) through
byte_student.load_release_weights(path) -> (model, threshold).
config.json records its sha256 + size under "files" next to the other
files, and the model card gains a "PyTorch weights" section; without
the flag the package is byte-identical to today's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

XLMR_NAME = "facebookAI/xlm-roberta-base"
XLMR_REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
CONFIG_FORMAT = "microsplit-model/1"
DEFAULT_BATCH = 16        # students.StudentS1 default (the measured cfg)
BYTE_DEFAULT_BATCH = 8   # students.StudentS3 / OnnxByteStudent default
# mirrors of microsplit.model's constants (importing microsplit.model
# would pull in torch, which the byte packaging mode does not need)
MIN_WINDOW_STRIDE = 64    # model.MIN_WINDOW_STRIDE
INF_WIN = 65_536          # model.INF_WIN (MicroSplit's inf_win default)
# --byte-checkpoint parity fallback: the export's own tolerance
# (export_byte_student.py: max |sigmoid(ONNX) - sigmoid(torch)| < 1e-4)
BYTE_PARITY_TOL = 1e-4
# the fixed multilingual text the fallback parity runs on: Latin,
# Cyrillic, Greek, CJK, Thai, Khmer, Myanmar, Arabic and Devanagari
# scripts, sentence punctuation in each - 4208 UTF-8 bytes (>= 2000)
BYTE_PARITY_TEXT = (
    "The quick brown fox jumps over the lazy dog. Пел я мёд. "
    "今天天气很好。明天会更冷。これはテストです。それもね。 "
    "ทดสอบภาษาไทยไม่มีช่องว่าง។ កន្ត្តីសម្រាប់ពិភព។ "
    "မြန်မာဘာသာစကား။ El viento sopló fuerte esta mañana. "
    "Ήλιος λάμπει πάνω από την πόλη. مرحبا بالعالم. كيف حالك؟ "
    "क्या आप ठीक हैं? Is this the end? ") * 8


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tokenizer_json_path(args) -> Path:
    if args.tokenizer_json:
        p = Path(args.tokenizer_json)
        if not p.is_file():
            raise SystemExit(f"--tokenizer-json: {p} not found")
        return p
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(args.tokenizer_name, "tokenizer.json",
                                revision=args.tokenizer_revision))


def check_onnx_inputs(onnx_path: Path, expected: tuple[str, ...]) -> None:
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    got = tuple(i.name for i in model.graph.input)
    if got != expected:
        raise SystemExit(
            f"{onnx_path}: ONNX graph inputs {got} != expected {expected} "
            "(not an S1 student export?)")


def model_card(cfg_doc: dict) -> str:
    p = cfg_doc["student"]["params"]
    tok = cfg_doc["tokenizer"]
    return f"""# microsplit student segmenter `{cfg_doc['student']['name']}`

Sentence segmentation model of the `microsplit` inference package
({cfg_doc['microsplit_version']}): a distilled "student" of SaT (Segment
any Text), running entirely on ONNX Runtime.  See the repository README
("Install and use") for usage.

## Model facts

| field | value |
|---|---|
| architecture | S1 deep-narrow subword transformer (sliding-window attention) |
| config name | `{cfg_doc['student']['name']}` |
| layers / d_model / ffn / heads | {p['layers']} / {p['d_model']} / {p['ffn']} / {p['heads']} |
| attention window / chunk (tokens) | {p['window']} / {p['chunk']} |
| vocab | {p['vocab']} (XLM-R) |
| precision | {cfg_doc['precision']} (ONNX, CPUExecutionProvider) |
| threshold | {cfg_doc['threshold']} ({cfg_doc['threshold_source']}) |
| tokenizer | `{tok['name']}` @ `{tok['revision']}` (shipped as `tokenizer.json`) |

## Training data

TODO: dataset(s), size, languages, teacher (SaT variant), decontamination.

## Results

TODO: benchmark results, speed and accuracy vs the teacher.

## Licence

TODO: licence of this model and of the training data.

## Intended use / limitations

TODO: fill in after training (the release candidate exports are
untrained: random-init weights, for packaging and speed tests only).
"""


def byte_model_card(cfg_doc: dict) -> str:
    s = cfg_doc["student"]
    a = s["arch"]
    hash_row = ("" if s["variant"] != "hash" else
                f"\n| hashed byte n-grams (orders / buckets / dim) | "
                f"{a['hash_orders']} / {a['hash_buckets']} / {a['hash_dim']} |")
    rec = cfg_doc.get("threshold_selection") or {}
    selection_rows = (
        f"\n| threshold selection record | {rec.get('rule', 'recorded in student.json / config.json')} |"
        # the sweep's file name only (an absolute path would name the
        # training machine's user), and the selected mean of the record
        f"\n| selection sweep / selected dev macro F1 (mean of clean and "
        f"corrupted) | `{Path(str(rec.get('sweep', 'n/a'))).name}` / "
        f"{100 * float((rec.get('selected_macros') or {}).get('mean', rec.get('mean', 0.0))):.2f} |"
        if rec else
        "\n| threshold selection record | none in the source export |")
    # the PyTorch weights section: only when --byte-checkpoint packaged
    # pytorch_model.pt (a release without it is byte-identical to the
    # card of the committed packager)
    pt = (cfg_doc.get("files", {}) or {}).get("pytorch_model.pt")
    pt_section = "" if pt is None else f"""## PyTorch weights

This release also ships `pytorch_model.pt` ({pt['bytes'] / 1e6:.1f} MB):
the trained weights as a PyTorch state dict with the architecture's
config fields and this package's threshold, and nothing else (no
optimizer or RNG state), so it loads with
`torch.load(..., weights_only=True)`. Loading it needs the
`[research]` extra (torch), NOT part of the torch-free inference
package above; the ONNX model is the inference path:

```python
import torch
from microsplit import byte_student
model, threshold = byte_student.load_release_weights(
    "MODEL_DIR/pytorch_model.pt")
probs = torch.sigmoid(model(torch.from_numpy(rows)))  # rows: (B, L) int64 UTF-8 bytes
```

"""
    return f"""# microsplit byte student segmenter `{s['name']}`

Sentence segmentation model of the `microsplit` inference package
({cfg_doc['microsplit_version']}): a BYTE-LEVEL student of the ByteFC
family (variant `{s['variant']}`), distilled from SaT (Segment any
Text), running entirely on ONNX Runtime. It reads raw UTF-8 bytes: there
is NO tokenizer and no tokenizer.json is shipped or needed. See the
repository README ("Install and use" > "Byte-level models") for usage;
the Python and CLI API are the same as the subword model's.

## Model facts

| field | value |
|---|---|
| architecture | ByteFC byte-level dilated-conv residual stack (`{s['architecture']}`) |
| variant | `{s['variant']}` |
| dim / width / dilations | {a['dim']} / {a['width']} / {a['dilations']} |{hash_row}
| receptive field (bytes) | {s['receptive_field']} |
| inference window / batch | {s['params']['inf_win']} bytes / {s['params']['batch']} windows |
| precision | {cfg_doc['precision']} (ONNX, CPUExecutionProvider) |
| threshold | {cfg_doc['threshold']} ({cfg_doc['threshold_source']}) |{selection_rows}
| tokenizer | none (byte-level: raw UTF-8) |
| source export | `{cfg_doc.get('source_export', {}).get('dir', 'n/a')}` |
| packaged at | {cfg_doc.get('packaged_at', 'n/a')} (package_model.py {cfg_doc['microsplit_version']}) |

{pt_section}## Training data

TODO(lead): dataset(s), size, teacher (SaT variant), decontamination.

## Languages

TODO(lead): languages covered by the training and evaluation data.

## Accuracy

TODO(lead): benchmark accuracy (and speed) vs the teacher and the
subword student.

## Licence

TODO(lead): licence of this model and of the training data.

## Intended use / limitations

TODO(lead): fill in from the final model card (trained weights, measured
accuracy/speed); this packaging template ships no accuracy claim.
"""


ROUTED_CARD_TODO_HEADING = "## Training data / Languages / Accuracy / Licence"


def routed_model_card(doc: dict, model_meta: dict) -> str:
    """The model card of a routed release: the router rule and a table
    listing BOTH models (name, threshold, model.onnx sha256, size)."""
    r = doc["router"]
    models = doc["models"]
    shared = bool(doc.get("shared_model_onnx"))
    rows = []
    for name in ("clean", "unpunct"):
        m = models[name]
        meta = model_meta[name]
        onnx = m.get("model_onnx") or {}
        size = onnx.get("bytes")
        size_note = ("shared with the clean model"
                     if shared and name == "unpunct"
                     else f"{(size or 0) / 1e6:.1f} MB")
        rows.append(
            f"| {name} | `{meta['name']}` (`{meta['variant']}`) | "
            f"`{m['dir']}/` | {m['threshold']} | "
            f"`{(onnx.get('sha256') or 'n/a')[:16]}...` | {size_note} |")
    sel = doc.get("selection") or {}
    import json as _json

    sel_note = ("empty - to be filled by the lead when the router "
                "parameters are chosen on dev data"
                if not sel else _json.dumps(sel, ensure_ascii=False))
    return f"""# microsplit routed byte student segmenter

A ROUTED system of the `microsplit` inference package (D45): TWO
byte-level students of the ByteFC family behind a small text-only
router, with the same Python and CLI API as a single byte model
(`microsplit.RoutedSegmenter`; `microsplit split --model DIR` on this
directory). Each input text is routed by its own punctuation density
(and, when `upper_min` is set, its share of capital letters); the chosen
model does all the inference.

## The router

| field | value |
|---|---|
| kind | `{r['kind']}` |
| cutoff | {r['cutoff']} |
| rule | {r['rule']} |
| sentence-final punctuation | `{r.get('punctuation', '')}` |

## Models

| model | student (variant) | subdirectory | threshold | model.onnx sha256 | size |
|---|---|---|---|---|---|
{chr(10).join(rows)}

## Selection record

{sel_note}

## Usage

```python
from microsplit import RoutedSegmenter
seg = RoutedSegmenter.load("MODEL_DIR", threads=1)
seg.split("Some text. And more.")      # -> list[str]
```

## Training data / Languages / Accuracy / Licence

TODO(lead): see each model subdirectory's README.md; this packaging
template ships no accuracy claim.
"""


def byte_window_plan(receptive_field, inf_win_arg) -> tuple[int, int]:
    """(safe, inf_win) with microsplit.model's margin relations; inf_win
    defaults to MicroSplit's own (max(INF_WIN, min_inf_win)), the window
    the evaluated OnnxByteStudent path runs."""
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
    """The export's student.json, validated (an export_byte_student.py
    output directory)."""
    p = d / "student.json"
    if not p.is_file():
        raise SystemExit(
            f"--byte-student-dir: {p} not found (not an "
            "export_byte_student.py output directory?)")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("kind") != "bytestudent":
        raise SystemExit(
            f"{p}: kind {doc.get('kind')!r} != 'bytestudent' (not a byte "
            "student export?)")
    arch = doc.get("arch")
    if not isinstance(arch, dict) or \
            not {"dim", "width", "dilations"} <= set(arch):
        raise SystemExit(f"{p}: missing arch (dim/width/dilations)")
    for key in ("receptive_field", "threshold", "variant"):
        if key not in doc:
            raise SystemExit(f"{p}: missing {key}")
    if doc["variant"] not in ("res", "gate", "hash"):
        raise SystemExit(f"{p}: unknown variant {doc['variant']!r}")
    dil = [int(x) for x in arch["dilations"]]
    rf = int(doc["receptive_field"])
    want = 1 + 2 * sum(dil)
    if doc["variant"] == "hash":     # n-gram reach, both sides (D34)
        orders = [int(n) for n in arch.get("hash_orders", ())]
        if not orders:
            raise SystemExit(f"{p}: variant 'hash' without arch.hash_orders")
        want += 2 * (max(orders) - 1)
    if rf != want:
        raise SystemExit(
            f"{p}: receptive_field {rf} does not match arch {arch} "
            f"(receptive field {want}); refusing to package")
    return doc


def byte_release_weights(ckpt_arg, doc: dict, threshold: float,
                         onnx_src: Path) -> tuple[dict, str]:
    """--byte-checkpoint: verify the trainer's best.pt against the export
    and build the pytorch_model.pt payload -> (payload, how-verified).

    torch and microsplit.byte_student are imported ONLY on this path (a
    package without --byte-checkpoint stays torch-free).  Verification,
    BEFORE anything is written into --out:

    - the export's student.json records the checkpoint's sha256
      (source_checkpoint, written by export_byte_student.py): digest
      equality decides;
    - an export without that record is verified by parity instead: the
      checkpoint rebuilt with byte_student.load_checkpoint vs the
      model.onnx being packaged (onnxruntime), on the fixed
      multilingual text BYTE_PARITY_TEXT, at the export's own tolerance
      (max |sigmoid difference| < BYTE_PARITY_TOL).  Note --precision
      int8: the fallback then compares against the int8 file and may
      honestly refuse; real exports always carry the sha256 record.

    The payload holds only what rebuilds the model: the state dict, the
    ByteStudentConfig fields as a plain dict and the release threshold
    (matching the release's student.json, --threshold included) -
    primitives and tensors, so it loads with
    torch.load(..., weights_only=True) (byte_student.load_release_weights
    reads exactly that).
    """
    ckpt = Path(ckpt_arg)
    if not ckpt.is_file():
        raise SystemExit(f"--byte-checkpoint: {ckpt} not found")
    from microsplit import byte_student as bs

    model, cfg, _meta = bs.load_checkpoint(ckpt)
    model.eval()
    expect = (doc.get("source_checkpoint") or {}).get("sha256")
    if expect is not None:
        got = sha256_of_file(ckpt)
        if got != expect:
            raise SystemExit(
                f"--byte-checkpoint {ckpt}: sha256 {got} does not match "
                f"the export's source_checkpoint sha256 {expect} "
                f"(student.json): not the checkpoint this export was "
                "made from; refusing to package PyTorch weights")
        how = f"sha256 {expect[:16]}..."
    else:
        import numpy as np
        import torch

        enc = np.frombuffer(BYTE_PARITY_TEXT.encode("utf-8"),
                            dtype=np.uint8)
        rows = np.stack([enc, np.roll(enc, 3)]).astype(np.int64)
        with torch.inference_mode():
            lt = model(torch.from_numpy(rows)).numpy()
        from microsplit.students import _Onnx

        lo = np.asarray(_Onnx(onnx_src, 2).run("bytes", rows))
        if lo.shape != lt.shape:
            raise SystemExit(
                f"--byte-checkpoint {ckpt}: the packaged ONNX's logits "
                f"{tuple(lo.shape)} do not match the checkpoint's "
                f"{tuple(lt.shape)} on the parity text; refusing")
        p_torch = 1.0 / (1.0 + np.exp(-lt.astype(np.float64)))
        p_onnx = 1.0 / (1.0 + np.exp(-lo.astype(np.float64)))
        pdiff = float(np.abs(p_torch - p_onnx).max())
        if pdiff >= BYTE_PARITY_TOL:
            raise SystemExit(
                f"--byte-checkpoint {ckpt}: parity FAILED against "
                f"{onnx_src}: max |P diff| {pdiff:.3e} >= "
                f"{BYTE_PARITY_TOL:g} on {rows.shape[1]} bytes of the "
                "fixed multilingual parity text: not the checkpoint "
                "this export was made from; refusing")
        how = f"parity, max |P diff| {pdiff:.2e} < {BYTE_PARITY_TOL:g}"
    payload = {
        "format": bs.RELEASE_WEIGHTS_FORMAT,
        "config": dict(cfg.to_dict(), threshold=float(threshold)),
        "threshold": float(threshold),
        "state_dict": {k: v.detach().clone()
                       for k, v in model.state_dict().items()},
    }
    return payload, how


def package_byte(args, out: Path) -> None:
    """--byte-student-dir: package a byte student export (see the module
    docstring)."""
    d = Path(args.byte_student_dir)
    if not d.is_dir():
        raise SystemExit(f"--byte-student-dir: {d} not found")
    card_extra = None
    if getattr(args, "card_sections", None) is not None:
        # checked before anything is written
        card_extra = Path(args.card_sections).read_text(encoding="utf-8")
        if "TODO" in card_extra:
            raise SystemExit(f"--card-sections {args.card_sections} still "
                             "contains TODO")
    doc = load_byte_student_doc(d)

    precision = args.precision or "fp32"
    src_name = "model.onnx" if precision == "fp32" else "model.int8.onnx"
    src = d / src_name
    if not src.is_file():
        hint = "" if precision == "fp32" else \
            " (export it with export_byte_student.py --int8)"
        raise SystemExit(
            f"--precision {precision}: {src} not found{hint}")
    expect = (doc.get("sha256") or {}).get(src_name)
    if expect is None:
        raise SystemExit(f"{d / 'student.json'}: no sha256 for {src_name}")
    got = sha256_of_file(src)
    if got != expect:
        raise SystemExit(
            f"sha256 mismatch for {src}: student.json says {expect}, "
            f"got {got}")

    threshold = float(doc["threshold"])
    threshold_source = str(doc.get("threshold_source", "student.json"))
    sel = doc.get("threshold_selection") or {}
    if sel and "selected" in sel and abs(float(sel["selected"]) - threshold) < 1e-12:
        # apply_threshold.py rewrites threshold but leaves the exporter's
        # threshold_source; the selection record is the real source
        threshold_source = "selected on development data (threshold_selection)"
    if args.threshold is not None:
        threshold, threshold_source = float(args.threshold), "argument"

    safe, inf_win = byte_window_plan(doc["receptive_field"], args.inf_win)

    # --byte-checkpoint: verify the trainer's best.pt against the export
    # BEFORE anything is written (a mismatch refuses and leaves --out
    # empty) and build the pytorch_model.pt payload, written below next
    # to the ONNX copy; torch is imported only on this path
    weights = weights_how = None
    if args.byte_checkpoint is not None:
        weights, weights_how = byte_release_weights(
            args.byte_checkpoint, doc, threshold, src)

    t0 = time.perf_counter()
    onnx_path = out / "model.onnx"
    shutil.copy2(src, onnx_path)
    check_onnx_inputs(onnx_path, ("bytes",))
    # the release student.json: the export's own record, carried verbatim
    # (arch, receptive_field, threshold, threshold_source and - when the
    # export has them - the threshold-selection record), so that
    # bytestudent:<release dir> evaluates exactly like the export it came
    # from (final_eval reads student.json, not config.json).  --threshold
    # rewrites threshold/threshold_source in the copy so the evaluator
    # and the CLI package agree on the threshold.
    stu_path = out / "student.json"
    if args.threshold is not None:
        release_doc = dict(doc, threshold=threshold,
                           threshold_source="argument (package_model.py)")
        stu_path.write_text(
            json.dumps(release_doc, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8")
    else:
        shutil.copy2(d / "student.json", stu_path)
    copy_s = time.perf_counter() - t0

    # the PyTorch weights: the verified payload, atomically written
    pt_path = None
    if weights is not None:
        import torch

        pt_path = out / "pytorch_model.pt"
        tmp = pt_path.with_name(pt_path.name + ".tmp")
        torch.save(weights, tmp)
        tmp.replace(pt_path)

    import microsplit

    cfg_doc = {
        "format": CONFIG_FORMAT,
        "student": {
            "architecture": "bytefc",
            "name": str(doc.get("name", "bytestudent")),
            "variant": str(doc["variant"]),
            "arch": {"dim": int(doc["arch"]["dim"]),
                     "width": int(doc["arch"]["width"]),
                     "dilations": [int(x) for x in doc["arch"]["dilations"]],
                     # D34 hash variant: the n-gram table's shape (the
                     # hash itself runs inside model.onnx)
                     **({"hash_orders": [int(n) for n in doc["arch"]["hash_orders"]],
                         "hash_buckets": int(doc["arch"]["hash_buckets"]),
                         "hash_dim": int(doc["arch"]["hash_dim"])}
                        if doc["variant"] == "hash" else {})},
            "receptive_field": int(doc["receptive_field"]),
            "params": {"inf_win": int(inf_win),
                       "batch": BYTE_DEFAULT_BATCH},
        },
        "threshold": threshold,
        "threshold_source": threshold_source,
        "precision": precision,
        "microsplit_version": microsplit.__version__,
        "batch": BYTE_DEFAULT_BATCH,
        # the threshold-selection record (D35) when the export carries it
        # (apply_threshold.py); reproduced here so the release's own
        # document names the threshold's provenance
        **({"threshold_exported": doc["threshold_exported"]}
           if "threshold_exported" in doc else {}),
        **({"threshold_selection": doc["threshold_selection"]}
           if "threshold_selection" in doc else {}),
        "source_export": {
            "dir": str(d),
            "name": d.name,
            "model_file": src_name,
            "sha256": dict(doc.get("sha256") or {}),
            "student_json": {"sha256": sha256_of_file(d / "student.json"),
                            "bytes": (d / "student.json").stat().st_size},
        },
        "packaged_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {
            "model.onnx": {"sha256": sha256_of_file(onnx_path),
                           "bytes": onnx_path.stat().st_size},
            "student.json": {"sha256": sha256_of_file(stu_path),
                             "bytes": stu_path.stat().st_size},
            # --byte-checkpoint: the PyTorch weights' sha256 + size,
            # recorded next to the other files; the torch-free
            # Segmenter.load ignores the entry (never needs the file)
            **({} if pt_path is None else
               {"pytorch_model.pt": {
                   "sha256": sha256_of_file(pt_path),
                   "bytes": pt_path.stat().st_size}}),
        },
    }
    (out / "config.json").write_text(
        json.dumps(cfg_doc, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    card = byte_model_card(cfg_doc)
    if card_extra is not None:
        # the release's own text replaces the template's TODO sections
        # (everything from "## Training data" on); the generated model
        # facts above it stay
        card = card[:card.index("## Training data")] + card_extra.lstrip("\n")
    (out / "README.md").write_text(card,
                                  encoding="utf-8")

    sha16 = cfg_doc["files"]["model.onnx"]["sha256"][:16]
    print(f"packaged byte student {cfg_doc['student']['name']} "
          f"({precision}) -> {out}")
    print(f"  model.onnx  {onnx_path.stat().st_size / 1e6:.1f} MB "
          f"({copy_s:.0f}s)  sha256 {sha16}...")
    print(f"  receptive field {cfg_doc['student']['receptive_field']} "
          f"(safe {safe}), inf_win {inf_win}, batch {BYTE_DEFAULT_BATCH}")
    print(f"  threshold {threshold} ({threshold_source}); "
          f"microsplit {microsplit.__version__}")
    rec = "threshold_selection" in doc
    print(f"  student.json: the export's record carried verbatim "
          f"(sha256 {cfg_doc['files']['student.json']['sha256'][:16]}...); "
          f"threshold-selection record "
          f"{'present (D35)' if rec else 'NOT in the source export'}")
    print(f"  source export {d} "
          f"(model file {src_name}, packaged as model.onnx)")
    if pt_path is not None:
        print(f"  pytorch_model.pt  {pt_path.stat().st_size / 1e6:.1f} MB "
              f"(checkpoint verified by {weights_how}; "
              f"byte_student.load_release_weights)")


def package_routed(args, out: Path) -> None:
    """--routed-dir: package a routed system (see the module
    docstring)."""
    import microsplit
    from microsplit.routed import load_routed_doc

    d = Path(args.routed_dir)
    if not d.is_dir():
        raise SystemExit(f"--routed-dir: {d} not found")
    card_extra = None
    if getattr(args, "card_sections", None) is not None:
        # checked before anything is written
        card_extra = Path(args.card_sections).read_text(encoding="utf-8")
        if "TODO" in card_extra:
            raise SystemExit(f"--card-sections {args.card_sections} still "
                             "contains TODO")
    doc = load_routed_doc(d)     # routed.json + every sha256 verified
    t0 = time.perf_counter()
    model_meta = {}
    for name in ("clean", "unpunct"):
        m = doc["models"][name]
        sub_src = d / str(m["dir"])
        sub_out = out / str(m["dir"])
        sub_out.mkdir(parents=True, exist_ok=True)
        for f in sorted(sub_src.iterdir()):
            if not f.is_file() or f.name.startswith("."):
                continue
            shutil.copy2(f, sub_out / f.name, follow_symlinks=True)
        cfg = json.loads((sub_out / "config.json")
                         .read_text(encoding="utf-8"))
        sj = sub_out / "student.json"
        stu = (json.loads(sj.read_text(encoding="utf-8"))
               if sj.is_file() else {})
        model_meta[name] = {
            "dir": str(m["dir"]),
            "name": str(cfg.get("student", {}).get("name", name)),
            "variant": str(cfg.get("student", {}).get("variant",
                                                     stu.get("variant", ""))),
            "threshold": float(m["threshold"]),
        }
    copy_s = time.perf_counter() - t0
    new_doc = dict(doc)
    new_doc["packaged_from"] = str(d)
    new_doc["packaged_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime())
    new_doc["packaged_by"] = (f"package_model.py "
                              f"{microsplit.__version__}")
    (out / "routed.json").write_text(
        json.dumps(new_doc, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    card = routed_model_card(new_doc, model_meta)
    if card_extra is not None:
        # the release's own text replaces the template's TODO section
        card = card[:card.index(ROUTED_CARD_TODO_HEADING)] + \
            card_extra.lstrip("\n")
    (out / "README.md").write_text(card, encoding="utf-8")
    print(f"packaged routed system -> {out}")
    for name in ("clean", "unpunct"):
        m = new_doc["models"][name]
        onnx = out / m["dir"] / "model.onnx"
        print(f"  {name}: threshold {m['threshold']}, "
              f"{onnx.stat().st_size / 1e6:.1f} MB from {m['dir']}/ "
              f"({copy_s:.0f}s for both)")
    print(f"  router {new_doc['router']['kind']} cutoff "
          f"{new_doc['router']['cutoff']}; microsplit "
          f"{microsplit.__version__}")
    print(f"  model card: {out / 'README.md'} (lists both models)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Package a student ONNX or checkpoint into a "
                    "microsplit model directory (see module docstring)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--onnx", type=Path,
                     help="existing student ONNX export (fp32 or int8)")
    src.add_argument("--run", type=Path,
                     help="training run directory holding best.pt "
                          "(exported here like export_student.py)")
    src.add_argument("--byte-student-dir", type=Path,
                     help="export_byte_student.py output directory "
                          "(model.onnx + student.json; byte-level "
                          "student)")
    src.add_argument("--routed-dir", type=Path,
                     help="a routed system directory (routed.json + two "
                          "byte-student model subdirectories, e.g. a "
                          "make_routed.py output): packaged "
                          "self-contained with both models, routed.json "
                          "and a routed model card")
    ap.add_argument("--config", default=None,
                    help="S1_CONFIGS key (default: --onnx file name stem, "
                         "or run_config.json for --run)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output model directory (create; keep outside "
                         "the repository, e.g. under $TMPDIR)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="boundary threshold (default: best.json for "
                         "--run, else the config default 0.5; for "
                         "--byte-student-dir, else student.json's)")
    ap.add_argument("--precision", choices=("fp32", "int8"), default=None,
                    help="declared precision (default: int8 iff the "
                         "--onnx file name contains 'int8', fp32 for "
                         "--run unless --int8; for --byte-student-dir, "
                         "fp32 unless --precision int8)")
    ap.add_argument("--int8", action="store_true",
                    help="with --run: quantize dynamically (per-channel "
                         "QInt8, like export_student.py) and package the "
                         "int8 model")
    ap.add_argument("--inf-win", type=int, default=None,
                    help="byte mode only: inference window in bytes "
                         "(default: the evaluated path's "
                         "max(65536, 2*safe + 64))")
    ap.add_argument("--card-sections", type=Path, default=None,
                    help="byte mode only: a Markdown file whose text "
                         "replaces the model card's template sections "
                         "(from '## Training data' on: training data, "
                         "languages, accuracy, licence, intended use); "
                         "refused if it still contains TODO")
    ap.add_argument("--byte-checkpoint", type=Path, default=None,
                    help="byte mode only: the trainer's best.pt the "
                         "export was made from; verified against the "
                         "export (the checkpoint sha256 its "
                         "student.json records, else logit parity on a "
                         "fixed multilingual text at the export's "
                         "tolerance) and shipped as pytorch_model.pt "
                         "(state dict + config + threshold; load with "
                         "byte_student.load_release_weights, needs "
                         "torch - the [research] extra)")
    ap.add_argument("--tokenizer-name", default=XLMR_NAME)
    ap.add_argument("--tokenizer-revision", default=XLMR_REVISION)
    ap.add_argument("--tokenizer-json", type=Path, default=None,
                    help="explicit tokenizer.json (default: HF cache at "
                         "the pinned revision, offline)")
    args = ap.parse_args()

    if args.byte_checkpoint is not None and args.byte_student_dir is None:
        raise SystemExit("--byte-checkpoint requires --byte-student-dir "
                         "(byte mode only)")
    if args.routed_dir is not None and (
            args.precision is not None or args.inf_win is not None
            or args.threshold is not None
            or args.byte_checkpoint is not None):
        raise SystemExit("--routed-dir takes no --precision, --inf-win, "
                         "--threshold or --byte-checkpoint (package or "
                         "re-threshold the models first)")

    out = args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)

    if args.routed_dir is not None:
        package_routed(args, out)
        return

    if args.byte_student_dir is not None:
        package_byte(args, out)
        return

    # ---- student config -------------------------------------------------
    from microsplit.students import S1_CONFIGS

    if args.onnx is not None:
        onnx_src = args.onnx
        if not onnx_src.is_file():
            raise SystemExit(f"--onnx: {onnx_src} not found")
        config_name = args.config or onnx_src.name.replace(".int8.onnx", ""
                       ).replace(".onnx", "")
        precision = args.precision or (
            "int8" if "int8" in onnx_src.name else "fp32")
    else:
        run = args.run
        for f in ("best.pt", "best.json", "run_config.json"):
            if not (run / f).is_file():
                raise SystemExit(f"--run: {run / f} not found")
        run_cfg = json.loads(
            (run / "run_config.json").read_text(encoding="utf-8"))
        config_name = args.config or run_cfg["config_name"]
        precision = args.precision or (
            "int8" if args.int8 else "fp32")

    if config_name not in S1_CONFIGS:
        raise SystemExit(f"unknown student config {config_name!r} "
                         f"(S1_CONFIGS: {sorted(S1_CONFIGS)})")
    cfg = S1_CONFIGS[config_name]

    # ---- threshold --------------------------------------------------------
    threshold_source = "config default"
    threshold = cfg.threshold
    if args.threshold is not None:
        threshold, threshold_source = float(args.threshold), "argument"
    elif args.run is not None:
        best_meta = json.loads(
            (args.run / "best.json").read_text(encoding="utf-8"))
        if best_meta.get("threshold") is not None:
            threshold = float(best_meta["threshold"])
            threshold_source = "checkpoint best.json"

    # ---- model.onnx ---------------------------------------------------------
    t0 = time.perf_counter()
    onnx_path = out / "model.onnx"
    if args.onnx is not None:
        shutil.copy2(onnx_src, onnx_path)
    else:
        import torch

        from microsplit.students import (LocalSubwordTransformer,
                                          export_s1_onnx)

        torch.set_num_threads(2)
        ckpt = torch.load(args.run / "best.pt", map_location="cpu",
                          weights_only=False)
        model = LocalSubwordTransformer(cfg)
        model.load_state_dict(ckpt["model"])
        model.eval()
        export_s1_onnx(model, onnx_path)
        if args.int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            tmp = out / "model_fp32.onnx"
            onnx_path.rename(tmp)
            quantize_dynamic(str(tmp), str(onnx_path),
                             weight_type=QuantType.QInt8, per_channel=True)
            tmp.unlink()
    check_onnx_inputs(onnx_path, ("ids", "mask"))
    copy_s = time.perf_counter() - t0

    # ---- tokenizer -------------------------------------------------------
    tok_path = out / "tokenizer.json"
    shutil.copy2(tokenizer_json_path(args), tok_path)

    # ---- config.json + model card ------------------------------------------
    import microsplit

    cfg_doc = {
        "format": CONFIG_FORMAT,
        "student": {
            "architecture": "s1",
            "name": config_name,
            "params": {"layers": cfg.layers, "d_model": cfg.d_model,
                       "ffn": cfg.ffn, "heads": cfg.heads,
                       "window": cfg.window, "chunk": cfg.chunk,
                       "vocab": cfg.vocab},
        },
        "threshold": float(threshold),
        "threshold_source": threshold_source,
        "tokenizer": {"name": args.tokenizer_name,
                       "revision": args.tokenizer_revision},
        "precision": precision,
        "microsplit_version": microsplit.__version__,
        "batch": DEFAULT_BATCH,
        "files": {
            "model.onnx": {"sha256": sha256_of_file(onnx_path),
                           "bytes": onnx_path.stat().st_size},
            "tokenizer.json": {"sha256": sha256_of_file(tok_path),
                               "bytes": tok_path.stat().st_size},
        },
    }
    (out / "config.json").write_text(
        json.dumps(cfg_doc, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (out / "README.md").write_text(model_card(cfg_doc), encoding="utf-8")

    sha16 = cfg_doc["files"]["model.onnx"]["sha256"][:16]
    print(f"packaged {config_name} ({precision}) -> {out}")
    print(f"  model.onnx  {onnx_path.stat().st_size / 1e6:.1f} MB "
          f"({copy_s:.0f}s)  sha256 {sha16}...")
    print(f"  threshold {threshold} ({threshold_source}); "
          f"microsplit {microsplit.__version__}")


if __name__ == "__main__":
    main()
