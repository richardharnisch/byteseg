#!/usr/bin/env python
"""Summarize the final speed runs into the paper's speed table (Q30 E).

Reads the per-configuration timing JSONs written by run_timing.py and
writes a JSON + a Markdown table:

- per system and thread count: median chars/s (min-max), per-script
  chars/s (Latin, Cyrillic, Devanagari, Hangul, CJK), speed-up against
  SaT's best matching configuration at points A and B (--ref-a/--ref-b;
  the lead fixes these from accuracy; {T} in the pattern is the row's
  thread count, so the comparison is always at equal threads),
  short-input latency (the matching __latency__t1 config), model size,
  load time, peak RSS;
- the machine block: CPU model, ORT version (read from the timing JSONs
  when the run recorded it, else from this environment), thread
  settings.

Usage:
  summarize_final.py [--timing-dir results/speed2/timing]
                     [--ref-a 'fastsat__sat-3l-sm__s256b32int8pc__t{T}']
                     [--ref-b 'fastsat__sat-12l-sm__s256b32int8pc__t{T}']
                     [--pattern GLOB ...]     # restrict rows (fnmatch on id)
                     [--out-root results/speed2/final_table]

Outputs <out-root>.json and <out-root>.md.  Nothing here times anything;
it only reads run_timing.py's outputs.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common2 as c2  # noqa: E402

c2.ensure_src()

SCRIPTS = ["Latin", "Cyrillic", "Devanagari", "Hangul", "CJK"]
SPEC_RE = re.compile(r"^s(?P<stride>\d+)b(?P<batch>\d+)"
                     r"(?P<prec>fp32|int8pc|int8)?$")


def parse_id(tid: str) -> dict:
    """Split a run_timing config id ('__'-separated; names never contain
    a double underscore): kind__name__[s<stride>b<batch><prec>|prec]
    [__latency]__t<threads>."""
    parts = tid.split("__")
    d = {"kind": parts[0] if parts else "?",
         "name": parts[1] if len(parts) > 1 else tid,
         "stride": None, "batch": None, "prec": "",
         "latency": "latency" in parts, "threads": None}
    if parts and parts[-1].startswith("t") and parts[-1][1:].isdigit():
        d["threads"] = int(parts[-1][1:])
    mid = parts[2] if len(parts) > 2 else ""
    m = SPEC_RE.match(mid)
    if m:
        d["stride"] = int(m.group("stride"))
        d["batch"] = int(m.group("batch"))
        d["prec"] = m.group("prec") or "fp32"
    elif mid in ("fp32", "int8", "int8pc"):
        d["prec"] = mid
    return d


def system_label(p: dict) -> str:
    if p["kind"] == "wtpsplit":
        return f"wtpsplit {p['name']} (library default)"
    if p["kind"] == "fastsat":
        return (f"fastsat {p['name']} s{p['stride']} {p['prec']} "
                f"b{p['batch']}")
    if p["kind"] == "bytestudent":
        return f"byte student {p['name']} {p['prec']}"
    if p["kind"] == "student":
        return f"student {p['name']} {p['prec']}"
    if p["kind"] == "teacher":
        return f"teacher {p['name']} (one-call)"
    return p["kind"]


def load_rows(timing_dir: Path, patterns: list[str]) -> list[dict]:
    rows = []
    for p in sorted(timing_dir.glob("*.json")):
        if p.name.startswith("summary") or p.name.startswith("pending."):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "id" not in d or "chars_per_s_median" not in d:
            continue
        if patterns and not any(fnmatch.fnmatch(d["id"], pat)
                                for pat in patterns):
            continue
        rows.append(d)
    return rows


def ort_version(rows: list[dict]) -> tuple[str, str]:
    """(version, source): recorded in the JSONs when run_timing wrote it,
    else this environment's (with the caveat in the source string)."""
    seen = {r.get("onnxruntime_version") for r in rows
            if r.get("onnxruntime_version")}
    if len(seen) == 1:
        return seen.pop(), "recorded in the timing JSONs"
    try:
        import onnxruntime

        return onnxruntime.__version__, (
            "current environment (the timing JSONs do not record it; "
            f"{len(seen)} distinct values across rows)")
    except ImportError:
        return "?", "onnxruntime not importable"


def summarize(timing_dir: Path, ref_a: str, ref_b: str,
              patterns: list[str]) -> dict:
    rows = load_rows(timing_dir, patterns)
    throughput = [r for r in rows if r.get("chars_per_s_median")]
    latency = {r["id"].replace("__latency", ""): r
               for r in rows if r.get("latency_ms")}

    def ref_cps(pattern: str, threads: int) -> float | None:
        """The reference's chars/s at the SAME thread count; the pattern
        is an fnmatch glob over config ids with {T} = the thread count
        (e.g. 'fastsat__sat-3l-sm__s256b*int8pc__t{T}' matches any swept
        batch).  The lead fixes the reference from accuracy."""
        pat = pattern.format(T=threads)
        best = None
        for r in throughput:
            if fnmatch.fnmatch(r["id"], pat):
                cps = float(r["chars_per_s_median"])
                if best is None or cps > best:
                    best = cps
        return best

    out_rows = []
    for r in throughput:
        p = parse_id(r["id"])
        t = int(r["threads"])
        lat = latency.get(r["id"])
        cps = float(r["chars_per_s_median"])
        ra, rb = ref_cps(ref_a, t), ref_cps(ref_b, t)
        out_rows.append({
            "id": r["id"], "system": system_label(p), "kind": p["kind"],
            "threads": t,
            "chars_per_s_median": cps,
            "chars_per_s_min": r.get("chars_per_s_min"),
            "chars_per_s_max": r.get("chars_per_s_max"),
            "per_script_chars_per_s": r.get("per_script_chars_per_s"),
            "speedup_vs_ref_a": (cps / ra if ra else None),
            "speedup_vs_ref_b": (cps / rb if rb else None),
            "latency_ms": (r.get("latency_ms") or
                           (lat or {}).get("latency_ms")),
            "model_size_mb": (r.get("model_info") or {}).get(
                "onnx_size_mb"),
            "model_load_s": (r.get("model_info") or {}).get("load_s"),
            "peak_rss_mb": ((r.get("peak_rss_kb") or 0) / 1024.0
                            if r.get("peak_rss_kb") else None),
            "texts": r.get("texts"), "reps": r.get("reps"),
        })
    out_rows.sort(key=lambda x: (x["kind"], x["system"],
                                 x["threads"]))

    machine = {}
    for r in rows:
        machine = r.get("machine") or machine
        if machine:
            break
    ver, ver_src = ort_version(rows)
    return {
        "note": ("medians over run_timing.py repetitions (min-max in "
                 "parentheses); speed-ups against the reference "
                 "configurations at the SAME thread count, where the "
                 "reference row is the FASTEST id matching the --ref "
                 "glob (the conservative speed-up; the lead fixes the "
                 "glob from accuracy); the paper's numbers, from the "
                 "idle-machine runs only"),
        "reference_a": ref_a,
        "reference_b": ref_b,
        "onnxruntime_version": ver,
        "onnxruntime_version_source": ver_src,
        "machine": machine,
        "rows": out_rows,
    }


def _fmt(x, nd=0):
    if x is None:
        return ""
    return f"{x:,.{nd}f}"


def to_markdown(doc: dict) -> str:
    head = [
        "# Final speed table (Q30; from run_timing.py idle-machine runs)",
        "",
        f"- Reference A (point A): `{doc['reference_a']}`",
        f"- Reference B (point B): `{doc['reference_b']}`",
        f"- CPU: {doc.get('machine', {}).get('model_name', '?')} "
        f"({doc.get('machine', {}).get('nproc', '?')} logical)",
        f"- ONNX Runtime {doc['onnxruntime_version']} "
        f"({doc['onnxruntime_version_source']})",
        "",
        "| system | t | chars/s (min-max) | " + " | ".join(SCRIPTS)
        + " | xA | xB | lat 100/1000 (ms) | MB | load (s) | RSS (MB) |",
        "|---|---:|---|" + "---:|" * (len(SCRIPTS) + 6),
    ]
    lines = []
    for r in doc["rows"]:
        ps = r.get("per_script_chars_per_s") or {}
        cps = (f"{_fmt(r['chars_per_s_median'])} "
               f"({_fmt(r['chars_per_s_min'])}-{_fmt(r['chars_per_s_max'])})")
        lat = r.get("latency_ms") or {}
        lines.append(
            f"| {r['system']} | {r['threads']} | {cps} | "
            + " | ".join(_fmt(ps.get(s)) for s in SCRIPTS)
            + f" | {_fmt(r['speedup_vs_ref_a'], 1)} | "
              f"{_fmt(r['speedup_vs_ref_b'], 1)} | "
              f"{_fmt(lat.get('prefix100'), 1)}/"
              f"{_fmt(lat.get('prefix1000'), 1)} | "
              f"{_fmt(r['model_size_mb'], 1)} | "
              f"{_fmt(r['model_load_s'], 1)} | "
              f"{_fmt(r['peak_rss_mb'])} |")
    return "\n".join(head + lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing-dir", type=Path,
                    default=c2.OUT / "timing")
    ap.add_argument("--ref-a", default="fastsat__sat-3l-sm__s256b*int8pc"
                                      "__t{T}",
                    help="config id (fnmatch glob, {T} = thread count) of "
                         "SaT's best matching configuration at point A "
                         "(the lead fixes this from accuracy)")
    ap.add_argument("--ref-b", default="fastsat__sat-12l-sm__s256b*int8pc"
                                      "__t{T}",
                    help="same for point B")
    ap.add_argument("--pattern", action="append", default=[],
                    help="restrict to ids matching this fnmatch glob "
                         "(repeatable); default: all")
    ap.add_argument("--out-root", type=Path,
                    default=c2.OUT / "final_table")
    args = ap.parse_args()

    doc = summarize(args.timing_dir, args.ref_a, args.ref_b,
                    args.pattern)
    c2.dump_json(args.out_root.with_suffix(".json"), doc)
    args.out_root.with_suffix(".md").write_text(
        to_markdown(doc), encoding="utf-8")
    print(f"wrote {args.out_root.with_suffix('.json')} and "
          f"{args.out_root.with_suffix('.md')} "
          f"({len(doc['rows'])} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
