#!/usr/bin/env python
"""Build the v219 study data: UD 2.19 text variants + metadata + stats.

For every treebank and split (train/dev/test where present) of the pinned
UD 2.19 checkouts in data/ud219/ this script builds 5 corruption variants
(clean, nopunct_tok, nopunct_all, lower, nopunct_all_lower) x 2 layouts
(para, flat) into data/v219/<Treebank>/<split>/<variant>/, each holding
text.txt, gold.json, para.json, sentences.json, plus meta.json per split
(document structure, doc-ordered heuristic, bootstrap units) and a stats
JSON under results/data_v219/.

Verification (fails loudly):
- the "clean" variant must equal the unhooked builder exactly (text,
  sentences, gold) - strongest possible regression net for the hook;
- analytic gold offsets must equal the whitespace-tolerant segment walker
  on every variant and layout (same style as scripts/build_ud.py);
- the structure scan's sentence count must equal the builder's sentence
  events (kept + dropped), and kept positions must equal gold.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import triggers, ud_text, variants  # noqa: E402

UD_DIR = ROOT / "data" / "ud219"
OUT_DIR = ROOT / "data" / "v219"
RESULTS_DIR = ROOT / "results" / "data_v219"
TURKISH = {"Turkish-IMST", "Turkish-BOUN"}   # Turkish-aware lowercasing

RE_SID = re.compile(r"^#\s*sent_id\s*=\s*(.*)$")


def conllu_files(repo_dir: Path, split: str) -> list[Path]:
    if split == "train":
        pats = ["*-ud-train*.conllu"]
    else:
        pats = [f"*-ud-{split}.conllu"]
    return sorted(
        p
        for pat in pats
        for p in repo_dir.glob(f"**/{pat}")
        if "not-to-release" not in str(p)
    )


# --------------------------------------------------------------- structure
class SentenceMeta:
    __slots__ = ("sent_id", "newdoc", "newpar", "mid_newpar",
                 "doc_idx", "para_idx")

    def __init__(self):
        self.sent_id = None
        self.newdoc = False
        self.newpar = False
        self.mid_newpar = False   # NewPar=Yes seen on a token of this sentence
        self.doc_idx = 0
        self.para_idx = 0     # paragraph the sentence ends in


def scan_structure(files: list[Path]) -> list[SentenceMeta]:
    """Per-sentence metadata, partitioned exactly like the builder's
    sentence events (every blank line -> one event; tokens after the last
    blank -> one final event)."""
    out: list[SentenceMeta] = []
    cur = SentenceMeta()
    tokens_since_blank = False
    for path in files:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw.rstrip("\n")
                if not line:
                    out.append(cur)
                    cur = SentenceMeta()
                    tokens_since_blank = False
                    continue
                if line.startswith("#"):
                    if ud_text.RE_NEWPAR.match(line):
                        cur.newpar = True
                    elif ud_text.RE_NEWDOC.match(line):
                        cur.newdoc = True
                    m = RE_SID.match(line)
                    if m and cur.sent_id is None:
                        cur.sent_id = m.group(1).strip()
                    continue
                if ud_text.RE_ID_MWT.match(line) or ud_text.RE_ID_TOK.match(line):
                    fields = line.split("\t")
                    misc = fields[9] if len(fields) > 9 else ""
                    if "NewPar=Yes" in misc:
                        cur.mid_newpar = True
                    tokens_since_blank = True
                # other lines (empty nodes, stray text) ignored - like feed()
    if tokens_since_blank:
        out.append(cur)
    # assign doc/para indices: group starts before sentence s are
    # newdoc/newpar flags of s and NewPar=Yes tokens *within* sentences.
    doc_i = 0
    para_i = 0
    for s in out:
        if s.newdoc:
            doc_i += 1
        if s.newdoc or s.newpar:
            para_i += 1
        if s.mid_newpar:
            para_i += 1   # sentence ENDS in the later paragraph
        s.doc_idx = doc_i
        s.para_idx = para_i
    return out


# ------------------------------------------------------------ doc-orderness
def _sid_key(sid):
    """Split a sent_id into (document key, sentence number).

    Strips one trailing sentence-number segment like '-s123', '_4',
    '-0001', 's12A' (annotation split suffixes A/B tolerated).
    """
    m = RE_SID_KEY.match(sid or "")
    if m:
        return m.group(1), int(m.group(2))
    return (sid or ""), -1


RE_SID_KEY = re.compile(r"^(.*?)[-_]?s?([0-9]+)[A-Za-z]?$")


def _key_runs(sent_ids):
    runs = []
    for sid in sent_ids:
        k, n = _sid_key(sid)
        if runs and runs[-1][0] == k:
            runs[-1][1].append(n)
        else:
            runs.append((k, [n]))
    return runs


def _step_stats(runs):
    steps = [b - a for _, nums in runs for a, b in zip(nums, nums[1:])]
    wild = sum(1 for d in steps if abs(d) > 2)
    nonmono = sum(1 for d in steps if d <= 0)
    return len(steps), wild, nonmono


def doc_ordered_heuristic(sentences: list[SentenceMeta], n_docs: int) -> dict:
    """Heuristic + recorded evidence for document order (v219 study).

    With newdoc markers, documents are the newdoc groups; a group is
    "shuffled" if it contains >= 3 document-key runs and > 30% of its
    within-key number steps jump by more than 2 (sampled sentences with
    gaps). Any shuffled group makes the split not doc-ordered.
    Without newdoc markers, the sent_id structure decides:
    - a flat renumbered pool (<= 2 keys in <= 2 runs covering the file)
      carries no document order;
    - a document key appearing in > 1 separated run means interleaved
      sentences from different documents (shuffled);
    - non-monotone or wildly gapped numbering inside a key run means
      the run was sampled, not ordered;
    - otherwise (>= 3 whole-document key runs, each coherent) the file
      is document-ordered (this is what ko_kaist looks like).
    """
    sids = [s.sent_id if s.sent_id is not None else "" for s in sentences]
    n_newdoc = sum(1 for s in sentences if s.newdoc)
    n = len(sentences)
    out = {
        "n_sentences": n,
        "n_newdoc": n_newdoc,
        "n_newpar": sum(1 for s in sentences if s.newpar),
        "n_mid_newpar": sum(1 for s in sentences if s.mid_newpar),
        "first_sent_id": sids[0] if sids else None,
        "last_sent_id": sids[-1] if sids else None,
    }
    if n_newdoc >= 1:
        groups: dict[int, list[str]] = {}
        for s, sid in zip(sentences, sids):
            groups.setdefault(s.doc_idx, []).append(sid)
        damaged_groups, damaged_sents, group_detail = [], 0, []
        for g, gid_sids in sorted(groups.items()):
            runs = _key_runs(gid_sids)
            n_steps, wild, nonmono = _step_stats(runs)
            shuffled = (len(runs) >= 3 and n_steps > 0
                       and wild / n_steps > 0.3)
            if shuffled:
                damaged_groups.append(g)
                damaged_sents += len(gid_sids)
            if len(groups) <= 30 or shuffled:
                group_detail.append({
                    "group": g, "sentences": len(gid_sids),
                    "key_runs": len(runs),
                    "steps": n_steps, "wild_steps": wild,
                    "shuffled": bool(shuffled),
                })
        out["n_newdoc_groups"] = len(groups)
        out["shuffled_newdoc_groups"] = damaged_groups
        out["sentences_in_shuffled_groups"] = damaged_sents
        out["group_detail"] = group_detail[:12]
        out["shuffled_group_examples"] = [
            {"sent_ids": groups[g][:12]} for g in damaged_groups[:3]
        ]
        value = damaged_sents == 0
        reason = ("newdoc groups all coherent" if value else
                  f"{len(damaged_groups)} newdoc group(s) contain "
                  "sampled/interleaved sentences (>=3 key runs with "
                  ">30% number gaps): document order is broken")
    else:
        runs = _key_runs(sids)
        keys = {}
        for k, _ in runs:
            keys[k] = keys.get(k, 0) + 1
        n_steps, wild, nonmono = _step_stats(runs)
        single_pool = len(keys) <= 2 and len(runs) <= 2
        interleaved_keys = sum(1 for v in keys.values() if v > 1)
        wild_frac = wild / n_steps if n_steps else 0.0
        out["n_key_runs"] = len(runs)
        out["n_distinct_keys"] = len(keys)
        out["keys_in_multiple_runs"] = interleaved_keys
        out["steps"] = n_steps
        out["nonmonotone_steps"] = nonmono
        out["wild_steps"] = wild
        value = not (single_pool or interleaved_keys or nonmono
                     or wild_frac > 0.2)
        if single_pool:
            reason = ("flat renumbered sent_id pool covers the whole "
                      "split (<=2 keys, <=2 runs); no document structure")
        elif interleaved_keys:
            reason = (f"{interleaved_keys} document key(s) appear in "
                      "several separated runs: sentences interleaved")
        elif nonmono:
            reason = (f"{nonmono} non-monotone number steps inside key "
                      "runs: sentences sampled/shuffled")
        elif wild_frac > 0.2:
            reason = (f"{wild_frac:.0%} of numbering steps jump by >2: "
                      "sentences sampled, not ordered")
        else:
            reason = (f"{len(runs)} coherent contiguous document key runs "
                      "(numbering monotone and gap-free or near-gap-free)")
    return {"value": value, "reason": reason, "evidence": out}


# ------------------------------------------------------------------- units
def group_cuts(positions: list[int | None], group_ids: list[int]) -> list[int]:
    """Last kept sentence end per group -> sorted unique cut offsets."""
    last: dict[int, int] = {}
    for pos, gid in zip(positions, group_ids):
        if pos is not None:
            if gid not in last or pos > last[gid]:
                last[gid] = pos
    return sorted(set(last.values()))


def unit_spans(cuts: list[int], text_len: int) -> list[list[int]]:
    """[0,c1),[c1,c2),...,[ck,len(text)) - contiguous partition."""
    spans: list[list[int]] = []
    start = 0
    for c in cuts:
        if c > start:
            spans.append([start, c])
            start = c
    if spans:
        spans[-1][1] = text_len
    else:
        spans.append([0, text_len])
    if spans[0][0] != 0:
        raise AssertionError("unit spans must start at 0")
    return spans


# -------------------------------------------------------------------- stats
def terminal_preceding_fraction(text: str, gold: list[int]) -> float:
    if not gold:
        return 0.0
    n = 0
    for g in gold:
        c = g - 1
        while c > 0 and text[c].isspace():
            c -= 1
        if c >= 0 and text[c] in triggers.TERMINALS:
            n += 1
    return n / len(gold)


def candidate_recall(text: str, gold: list[int]) -> dict:
    offs = set(gold)
    cand = set(triggers.candidate_positions(text))
    para = triggers.paragraph_end_offsets(text)
    covered = offs & (cand | para)
    missing = sorted(offs - cand - para)
    return {
        "gold": len(offs),
        "covered": len(covered),
        "recall": len(covered) / len(offs) if offs else 1.0,
        "missing_examples": [
            text[max(0, p - 30): p] for p in missing[:5]
        ],
    }


def save_variant(out: Path, text: str, gold: list[int], para: list[int],
                 sentences: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "text.txt").write_text(text, encoding="utf-8")
    (out / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    (out / "para.json").write_text(json.dumps(sorted(para)), encoding="utf-8")
    (out / "sentences.json").write_text(
        json.dumps(sentences, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------- main build
def build_split(treebank: str, split: str, files: list[Path]) -> dict:
    plain = ud_text.build_from_conllu(files, wrap=False)
    scan = scan_structure(files)
    n_events = len(scan)
    n_docs = (scan[-1].doc_idx + 1) if scan else 0
    n_paras = (scan[-1].para_idx + 1) if scan else 0
    doc_ordered = doc_ordered_heuristic(scan, n_docs)
    if n_docs >= 30:
        unit_type = "doc"
    elif n_paras >= 30:
        unit_type = "para"
    else:
        unit_type = "sentence"

    turkish = treebank in TURKISH
    split_stats = {"treebank": treebank, "n_scan_sentences": n_events,
                   "n_docs": n_docs, "n_paras": n_paras,
                   "doc_ordered": doc_ordered, "unit_type": unit_type,
                   "newdoc": doc_ordered["evidence"]["n_newdoc"],
                   "newpar": doc_ordered["evidence"]["n_newpar"],
                   "variants": {}}

    meta_units: dict[str, list] = {}
    for corruption in variants.VARIANTS:
        hook = variants.make_hook(corruption, turkish)
        vt = variants.run_builder(files, hook)
        # --- loud verification -----------------------------------------
        if corruption == "clean":
            assert vt.text == plain.text, f"{treebank}: clean != plain text"
            assert vt.sentences == plain.sentences, \
                f"{treebank}: clean != plain sentences"
            assert vt.gold == sorted(plain.gold), \
                f"{treebank}: clean != plain gold"
        assert len(vt.positions) == n_events, \
            (f"{treebank}: sentence events {len(vt.positions)} != "
             f"scan {n_events} ({corruption})")
        kept = [p for p in vt.positions if p is not None]
        assert kept == vt.gold, \
            f"{treebank}: kept positions != gold ({corruption})"
        for label, text, gold in (("para", vt.text, vt.gold),
                                  ("flat", vt.flat_text, vt.flat_gold)):
            walked = ud_text.segments_to_offsets(text, vt.sentences)
            if walked != set(gold):
                diff_a = set(gold) - walked
                diff_b = walked - set(gold)
                raise AssertionError(
                    f"analytic gold != walker gold for "
                    f"{treebank}/{corruption}/{label}: "
                    f"analytic-only={sorted(diff_a)[:5]} "
                    f"walked-only={sorted(diff_b)[:5]} "
                    f"counts {len(gold)} vs {len(walked)}")
        # --- para layout ------------------------------------------------
        para_ends = sorted(triggers.paragraph_end_offsets(vt.text))
        save_variant(OUT_DIR / treebank / split / corruption,
                     vt.text, vt.gold, para_ends, vt.sentences)
        # --- flat layout --------------------------------------------------
        save_variant(OUT_DIR / treebank / split / (corruption + "_flat"),
                     vt.flat_text, vt.flat_gold, [], vt.sentences)
        # --- bootstrap units (per layout) -------------------------------
        if unit_type == "doc":
            ids = [s.doc_idx for s in scan]
        elif unit_type == "para":
            ids = [s.para_idx for s in scan]
        else:
            ids = list(range(n_events))
        cuts = group_cuts(vt.positions, ids)
        spans = unit_spans(cuts, len(vt.text))
        meta_units[corruption] = spans
        flat_cuts = (variants.remap_flat_offsets(cuts, vt.flat_cells)
                     if cuts else [])
        meta_units[corruption + "_flat"] = unit_spans(
            flat_cuts, len(vt.flat_text))
        # --- stats ---------------------------------------------------------
        vkey = corruption
        split_stats["variants"][vkey] = {
            "chars": len(vt.text),
            "chars_flat": len(vt.flat_text),
            "sentences": len(vt.sentences),
            "dropped_sentences": vt.dropped_sentences,
            "dropped_paragraphs": vt.dropped_paragraphs,
            "paragraphs": (vt.text.count("\n\n") + 1) if vt.text else 0,
            "paragraph_ends": len(para_ends),
            "terminal_before_gold": terminal_preceding_fraction(
                vt.text, vt.gold),
            "candidate_recall": candidate_recall(vt.text, vt.gold),
            "candidate_recall_flat": candidate_recall(
                vt.flat_text, vt.flat_gold),
            "double_spaces": vt.text.count("  "),
            "units": len(spans),
        }
    # --- meta.json -------------------------------------------------------
    n_units = {k: len(v) for k, v in meta_units.items()}
    meta = {
        "newdoc": split_stats["newdoc"],
        "newpar": split_stats["newpar"],
        "sentences": n_events,
        "n_docs": n_docs,
        "n_paras": n_paras,
        "doc_ordered": doc_ordered,
        "unit_type": unit_type,
        "units": meta_units,
        "unit_counts": n_units,
    }
    (OUT_DIR / treebank / split / "meta.json").write_text(
        json.dumps(meta), encoding="utf-8")
    return split_stats


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    provenance = {}
    all_stats = {"provenance": {}, "splits": {}}
    for repo_dir in sorted(UD_DIR.iterdir()):
        if not repo_dir.is_dir() or not repo_dir.name.startswith("UD_"):
            continue
        treebank = repo_dir.name.replace("UD_", "")
        tag = subprocess.run(
            ["git", "-C", str(repo_dir), "describe", "--tags", "--exact"],
            capture_output=True, text=True).stdout.strip()
        commit = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True).stdout.strip()
        provenance[treebank] = {"tag": tag, "commit": commit}
        all_stats["provenance"][treebank] = provenance[treebank]
        for split in ("train", "dev", "test"):
            files = conllu_files(repo_dir, split)
            if not files:
                continue
            key = f"{treebank}/{split}"
            st = build_split(treebank, split, files)
            st["split"] = split
            all_stats["splits"][key] = st
            v = st["variants"]["clean"]
            print(
                f"{treebank:16s} {split:5s} chars={v['chars']:>9,} "
                f"sents={v['sentences']:>7,} paras={v['paragraphs']:>6,} "
                f"docs={st['n_docs']:>4} ordered={st['doc_ordered']['value']!s:5s} "
                f"units={st['unit_type']}",
                flush=True,
            )
    (RESULTS_DIR / "stats.json").write_text(
        json.dumps(all_stats, indent=1, ensure_ascii=False),
        encoding="utf-8")
    tot = sum(s["variants"]["clean"]["sentences"]
              for s in all_stats["splits"].values())
    print(f"\nBuilt {len(all_stats['splits'])} splits, "
          f"{tot:,} clean sentences, "
          f"{len(provenance)} treebanks. Stats: "
          f"{RESULTS_DIR / 'stats.json'}")


if __name__ == "__main__":
    main()
