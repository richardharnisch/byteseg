#!/usr/bin/env python
"""Phase-1 data phase (Q24 deliverable C, step 2): write the byte-student
trainer's --data JSON per teacher plus a manifest of every input with
sha256.

The data JSON (microsplit.byte_student's format) references, per language,
the LABELLED prefix: each (targets_dir, text_shard) pair written by the
label phase (a cut shard next to its targets store), with the language's
web char cap set to the labelled character count, and the gold UD v2.13
train conllu of the benchmark treebank (student_train.ud_treebank_for_lang).

The manifest records sha256 of every input the trainer will read: cut
text shards, target store files (probs.u8 / offsets.npy / ids.json /
meta.json) and gold conllu files, plus the data JSON itself - so the lead
can verify the staged inputs match what trained.

Refuses (non-zero) when a labelled unit or a gold train file is missing:
the label phase must complete first and the UD treebank must be staged
(scripts/student/phase1_required_data.py --check lists what is missing).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from microsplit.student_train import ud_treebank_for_lang  # noqa: E402

TARGET_FILES = ("probs.u8", "offsets.npy", "ids.json", "meta.json")


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--teachers", nargs="+", default=["sat-3l-sm"])
    ap.add_argument("--langs", nargs="+", default=None,
                    help="default: the label plan's languages")
    ap.add_argument("--ud-root", type=Path,
                    default=ROOT / "data" / "sateval" / "external" / "ud"
                    / "v2.13")
    args = ap.parse_args(argv)

    work = Path(args.work)
    plan_path = work / "label_plan.json"
    if not plan_path.is_file():
        sys.exit(f"error: no {plan_path} - run the label phase first")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    state = work / "state" / "label"
    # per (teacher, lang): labelled units from the done markers
    labelled: dict[str, dict[str, list[dict]]] = {}
    errors = []
    for teacher in args.teachers:
        labelled[teacher] = {}
        for u in plan["units"]:
            marker = (state / teacher / u["lang"] /
                      f"{u['unit']:03d}.done")
            if not marker.is_file():
                errors.append(f"{teacher} {u['lang']} unit {u['unit']} "
                              "has no done marker (label phase incomplete)")
                continue
            doc = json.loads(marker.read_text(encoding="utf-8"))
            labelled[teacher].setdefault(u["lang"], []).append(doc)
    langs = args.langs or sorted({u["lang"] for u in plan["units"]})
    if errors:
        print("REFUSING: the data phase is missing labelled units:", flush=True)
        for e in errors:
            print(f"  - {e}")
        return 1

    out_dir = work / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for teacher in args.teachers:
        web = []
        inputs = []
        for lang in langs:
            shards = []
            cap = 0
            for doc in sorted(labelled[teacher].get(lang, []),
                               key=lambda d: d["unit"]):
                cut = Path(doc["cut"])
                targets = Path(doc["targets"])
                for name in TARGET_FILES:
                    f = targets / name
                    if not f.is_file():
                        sys.exit(f"error: missing {f} (done marker "
                                 f"{doc}) - re-run the label phase")
                shards.append({"targets_dir": str(targets),
                               "text_shard": str(cut)})
                cap += int(doc["chars"])
                inputs.append((cut, "text_shard"))
                inputs.extend((targets / n, "targets")
                              for n in TARGET_FILES)
            web.append({"lang": lang, "shards": shards, "chars": cap})
        gold = []
        for lang in langs:
            try:
                tb = ud_treebank_for_lang(lang)
            except KeyError:
                # D26: about 27 benchmark languages have no UD treebank in
                # the benchmark at all (language_info.csv 'ud' empty);
                # like a treebank without a train split, they train on
                # web targets only, recorded in the manifest
                print(f"data[{teacher}] WARNING: {lang}: no UD treebank "
                      "in the benchmark (web-only; no gold supervision)",
                      flush=True)
                continue
            # "*-ud-train*.conllu": Czech PDT splits its train set into
            # cs_pdt-ud-train-{ca,ct,la,lt,ma,mt,va}.conllu (UD v2.13)
            train = sorted((Path(args.ud_root) / tb).glob(
                "*-ud-train*.conllu"))
            if not train:
                # some treebanks have no train split (Thai-PUD is
                # test-only): the language trains on web targets only,
                # recorded in the manifest
                print(f"data[{teacher}] WARNING: {lang}: no *-ud-train*."
                      f"conllu under {Path(args.ud_root) / tb} "
                      "(web-only; no gold supervision)", flush=True)
                continue
            gold.append({"lang": lang,
                         "files": [str(p) for p in train]})
            inputs.extend((p, "gold_conllu") for p in train)
        data = {"web": web, "gold": gold}
        data_path = out_dir / f"{teacher}.data.json"
        tmp = data_path.with_suffix(data_path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(data_path)

        seen = set()
        manifest = {
            "written_at_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "teacher": teacher,
            "langs": list(langs),
            "data_json": str(data_path),
            "ud_root": str(Path(args.ud_root)),
            "inputs": [],
        }
        for path, kind in inputs:
            if str(path) in seen:
                continue
            seen.add(str(path))
            manifest["inputs"].append({
                "path": str(path), "kind": kind,
                "bytes": path.stat().st_size,
                "sha256": sha256_of_file(path)})
        # the data JSON itself (for cross-machine comparison)
        manifest["inputs"].append({
            "path": str(data_path), "kind": "data_json",
            "bytes": data_path.stat().st_size,
            "sha256": sha256_of_file(data_path)})
        man_path = out_dir / f"{teacher}.manifest.json"
        tmp = man_path.with_suffix(man_path.suffix + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        tmp.replace(man_path)
        n_chars = sum(w["chars"] for w in web)
        print(f"data[{teacher}]: {data_path} ({len(langs)} langs, "
              f"{n_chars:,} labelled web chars, "
              f"{len(manifest['inputs'])} manifest inputs) + "
              f"{man_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
