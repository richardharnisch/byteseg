#!/usr/bin/env python
"""Merge results.json + results__*.json into results.json.

Each per-condition / per-part run writes its own results<suffix>.json
(a concurrency discipline: never two writers of the same file). This
script merges all of them into results/lexical/results.json, asserting
that record keys are disjoint (no record ever existed in two files)
and preferring the MAIN file (no suffix) on meta conflicts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402

from run_lexical import PROTOCOL_NOTES  # noqa: E402


def main() -> None:
    main_path = OUT / "results.json"
    parts = sorted(OUT.glob("results__*.json"))
    merged = {"meta": {}, "records": {}}
    if main_path.exists():
        doc = json.loads(main_path.read_text(encoding="utf-8"))
        merged["meta"] = doc.get("meta", {})
        merged["records"] = doc.get("records", {})
    for p in parts:
        doc = json.loads(p.read_text(encoding="utf-8"))
        for k, v in doc.get("records", {}).items():
            if k in merged["records"]:
                if merged["records"][k] != v:
                    raise SystemExit(
                        f"record {k} DIFFERS between {p.name} and an "
                        f"earlier file (both would be merged)")
                continue   # identical record already merged: skip
            merged["records"][k] = v
        for k, v in doc.get("meta", {}).items():
            if k != "protocol":
                merged["meta"].setdefault(k, v)
    # authoritative protocol: the current code's notes
    merged["meta"]["protocol"] = PROTOCOL_NOTES
    main_path.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    print(f"merged: {len(parts)} part files, "
          f"{len(merged['records'])} records -> {main_path}")


if __name__ == "__main__":
    main()
