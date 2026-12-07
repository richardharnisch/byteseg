"""Run deepmultilingualpunctuation (SEPP-NLG 2021 winner, HTW) on the
English TED surprise set and score sentence ends officially.

Model: the task named 'oliverguhr/fullpunctuation', which does NOT exist on
the HF hub; the package default - and the actual SEPP-NLG 2021 winner model -
is oliverguhr/fullstop-punctuation-multilang-large (token classification,
labels: 0 , . ? : -). We use the package default, run locally in the
dedicated venv envs/fullpunct (torch 2.7.1+cpu, transformers 4.51.3, same
versions as the main .venv).

Protocol:
- 2 threads per process (task rule; other heavy jobs run).
- feed data/sepp/en/surprise_test/text.txt document by document:
  PunctuationModel.predict(words) with words = the document's tokens;
- a token is a predicted sentence end iff its label is in {'.', '?', '!'}
  (progress is mapped to '.' in the corpus labels '?', '!' by design);
- HOWEVER this model's label set is {0, ',', '.', '?', ':', '-'}; the
  sentence-end labels derived here are {'.', '?', '!'} intersected with
  what the model can output, i.e. {'.', '?'}; '!' cannot be predicted by
  this model ( corpus '!' was mapped to '.' by the task organizers).
- map token labels back to char offsets via tokens.json, write official
  TSVs (inverse function), score with the OFFICIAL subtask-1 script.

Usage: envs/fullpunct/bin/python scripts/sepp/run_fullpunct_en_ted.py
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sepp_io  # noqa: E402

import torch  # noqa: E402
torch.set_num_threads(2)

LANG = "en"
SPLIT = "surprise_test"
END_LABELS = {".", "?", "!"}   # sentence-end punctuation; model outputs . and ?
OUT = ROOT / "results" / "sepp" / "fullpunct_en_ted"
OFFICIAL_ZIP = ROOT / "data" / "sepp" / "raw" / "sepp_nlg_2021_data_v5.zip"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split_dir = ROOT / "data" / "sepp" / LANG / SPLIT

    import importlib.metadata as im
    from deepmultilingualpunctuation import PunctuationModel
    t0 = time.perf_counter()
    model = PunctuationModel()  # downloads oliverguhr/fullstop-punctuation-multilang-large
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_offsets = []
    n_docs = 0
    n_end_tokens = 0
    kept_label_counts = {}
    for _name, base, content in sepp_io.iter_docs(split_dir):
        words = sepp_io.tokenize_doc(content)
        tagged = model.predict(words)
        if len(tagged) != len(words):
            raise SystemExit(f"word count mismatch: {len(tagged)} vs {len(words)}")
        pos = 0
        for (word, label, _score), tok in zip(tagged, words):
            assert word == tok
            end = base + pos + len(tok)
            if label in END_LABELS:
                pred_offsets.append(end)
                n_end_tokens += 1
                kept_label_counts[label] = kept_label_counts.get(label, 0) + 1
            pos += len(tok) + 1
        n_docs += 1
    t_infer = time.perf_counter() - t0
    pred_offsets.sort()
    (OUT / "pred_offsets.json").write_text(json.dumps(pred_offsets), encoding="utf-8")

    diag = sepp_io.offsets_to_tsv(split_dir, pred_offsets, OUT / "preds" / LANG / SPLIT)
    print("tsv diag:", json.dumps(diag))

    t0 = time.perf_counter()
    # The official scorer needs scikit-learn, which envs/fullpunct lacks;
    # run it with the main .venv python instead.
    scorer_py = str(ROOT / ".venv" / "bin" / "python")
    proc = subprocess.run(
        [scorer_py, "-I", str(ROOT / "scripts" / "sepp" / "official" / "evaluate_sepp_nlg_2021_subtask1.py"),
         str(OFFICIAL_ZIP), LANG, SPLIT, str(OUT / "preds")],
        capture_output=True, text=True, check=True, cwd=str(OFFICIAL_ZIP.parent),
    )
    t_score = time.perf_counter() - t0
    (OUT / "official_scorer.txt").write_text(proc.stdout, encoding="utf-8")
    import re as _re
    _row = _re.compile(r"^\s*1\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+\d+\s*$")
    m = None
    for line in proc.stdout.splitlines():
        mm = _row.match(line)
        if mm:
            m = mm
    if m is None:
        raise SystemExit("no classification-report row for label 1 in scorer output (see official_scorer.txt)")
    official_f1 = float(m.group(3))

    # exact F1 from the same aggregated label lists
    from zipfile import ZipFile
    import io as _io
    with ZipFile(OFFICIAL_ZIP) as zf:
        prefix = f"sepp_nlg_2021_data/{LANG}/{SPLIT}/"
        gt, pred = [], []
        for fname in zf.namelist():
            if fname.startswith(prefix) and fname.endswith(".tsv"):
                with _io.TextIOWrapper(zf.open(fname), encoding="utf-8") as f:
                    gt.extend(r.split("\t")[1] for r in f.read().strip().split("\n"))
                p = (OUT / "preds" / LANG / SPLIT / Path(fname).name).read_text(encoding="utf-8")
                pred.extend(r.split("\t")[1] for r in p.strip().split("\n"))
    exact = sepp_io.f1_positive(gt, pred)

    report = {
        "package": "deepmultilingualpunctuation",
        "package_version": im.version("deepmultilingualpunctuation"),
        "model": "oliverguhr/fullstop-punctuation-multilang-large",
        "model_named_in_task": "oliverguhr/fullpunctuation (does not exist on HF hub)",
        "transformers": im.version("transformers"),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "end_labels": sorted(END_LABELS),
        "pred_label_counts": kept_label_counts,
        "docs": n_docs,
        "end_tokens": n_end_tokens,
        "t_model_load_s": round(t_load, 2),
        "t_inference_s": round(t_infer, 2),
        "t_official_scorer_s": round(t_score, 2),
        "official_f1(printed)": official_f1,
        "exact": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in exact.items()},
    }
    (OUT / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
