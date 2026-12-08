#!/usr/bin/env python3
"""Q10: is our TED-2020 corrupted test set the authors'?

Analysis of the ted2020-corrupted-asr column of the reproduction
(results/sateval/repro/subset10_main.json) vs the authors' released JSONs,
focussing on the languages with |delta| > 0.005 (hi, ko, and the marginal
en/de/es/fr/it cells).

No SaT/model inference is run (the CPU is busy with the subset10 job).
Everything here is data arithmetic + the Moses perl tools on a handful of
sentences + the authors' scoring function applied to a trivial
"split at every space" baseline (a legal exact character-preserving
re-segmentation, so it scores through microsplit.sateval.evaluate_sentences).

Run:
    OMP_NUM_THREADS=1 nice -n 15 envs/sateval/bin/python \
        results/sateval/ted_check/analyze_ted.py

Writes results/sateval/ted_check/analysis.json; prints the report.
"""

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from microsplit import sateval  # noqa: E402

EV = os.path.join(ROOT, "data", "sateval", "evalsets")
REL = os.path.join(ROOT, "data", "sateval", "wtpsplit_repo", "wtpsplit",
                   "evaluation", "evaluation_results", "main")
OURS = os.path.join(ROOT, "results", "sateval", "repro", "subset10_main.json")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis.json")

VARIANTS = ["char", "moses", "mosesne"]
TED_LANGS = ["de", "en", "es", "fr", "hi", "it", "ko"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def split_at_space_baseline(lang, sentences, exclude_k):
    """F1 of the trivial 'boundary after every space' predictor.

    predicted sentences are an exact character-preserving re-segmentation
    (each segment keeps its trailing separator), so this scores through the
    authors' own evaluate_sentences path.
    """
    text = sateval.separator_for(lang).join(sentences)
    parts = text.split(" ")
    pred = [p + " " for p in parts[:-1]] + [parts[-1]]
    assert "".join(pred) == text
    f1, _ = sateval.evaluate_sentences(lang, sentences, pred, exclude_every_k=exclude_k)
    return f1


def variant_stats(lang, dataset, variant):
    """Stats of one corrupted evalset file + the split-at-space baselines."""
    path = os.path.join(EV, lang, f"{dataset}-corrupted-asr-{variant}.jsonl")
    if not os.path.exists(path):
        return None
    sents = load_jsonl(path)
    text = sateval.separator_for(lang).join(sents)
    intra = sum(s.count(" ") for s in sents)  # spaces INSIDE sentences
    return {
        "path": os.path.relpath(path, ROOT),
        "n_sentences": len(sents),
        "n_chars": sum(len(s) for s in sents),
        "mean_len": sum(len(s) for s in sents) / len(sents),
        "n_spaces_total": text.count(" "),
        "n_spaces_inside_sentences": intra,
        "spaces_per_sentence": intra / len(sents),
        "f1_split_at_space_k10": split_at_space_baseline(lang, sents, 10),
        "f1_split_at_space_k0": split_at_space_baseline(lang, sents, 0),
        "first": sents[0],
        "last": sents[-1],
    }


def released_u(stem, lang, dataset):
    path = os.path.join(REL, f"{stem}.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    cell = d.get(lang, {}).get(dataset) or {}
    return cell.get("u")


def our_f1(model, lang, dataset):
    with open(OURS, encoding="utf-8") as f:
        d = json.load(f)
    cell = d.get(f"{model}|{lang}|{dataset}") or {}
    return cell.get("f1")


def main():
    report = {"ted_variants": {}, "ko_hygiene": {}, "moses_repro": {}}

    print("== A. TED-2020 corrupted variants: size, spaces, split-at-space baseline ==")
    print(f"{'lang':5} {'variant':8} {'sents':>6} {'chars':>8} {'len/s':>6} "
          f"{'spaces/s':>9} {'F1split k=10':>13} {'F1split k=0':>12}")
    for lang in TED_LANGS:
        report["ted_variants"][lang] = {}
        for v in VARIANTS:
            st = variant_stats(lang, "ted2020", v)
            if st is None:
                continue
            report["ted_variants"][lang][v] = st
            print(f"{lang:5} {v:8} {st['n_sentences']:6d} {st['n_chars']:8d} "
                  f"{st['mean_len']:6.1f} {st['spaces_per_sentence']:9.2f} "
                  f"{st['f1_split_at_space_k10']:13.4f} {st['f1_split_at_space_k0']:12.4f}")

    print("\n== B. TED cells: released u vs our f1 vs split-at-space baselines ==")
    print(f"{'lang':5} {'released':>9} {'ours(1l-sm)':>12} {'delta':>8} | "
          f"{'sp@sp char':>11} {'sp@sp moses':>12} {'sp@sp mosesne':>14}")
    for lang in TED_LANGS:
        rel = released_u("sat-sm-1l", lang, "ted2020-corrupted-asr")
        ours = our_f1("sat-1l-sm", lang, "ted2020-corrupted-asr")
        tv = report["ted_variants"][lang]
        row = [tv[v]["f1_split_at_space_k10"] if v in tv else None for v in VARIANTS]
        print(f"{lang:5} {rel:9.4f} {ours:12.4f} {ours - rel:+8.4f} | "
              + " ".join(f"{x:11.4f}" if x is not None else f"{'--':>11}" for x in row))

    print("\n== C. ko/hi ud + opus100 corrupted variants (released base-model cells as reference) ==")
    for lang in ["ko", "hi"]:
        for ds in ["ud", "opus100"]:
            print(f"-- {lang} {ds}")
            for v in VARIANTS:
                st = variant_stats(lang, ds, v)
                if st is None:
                    continue
                report[f"{lang}_{ds}"] = report.get(f"{lang}_{ds}", {})
                report[f"{lang}_{ds}"][v] = st
                print(f"   {v:8} chars={st['n_chars']:7d} spaces/s={st['spaces_per_sentence']:6.2f} "
                      f"F1split(k=10)={st['f1_split_at_space_k10']:.4f}")
            for stem in ["sat-1l", "sat-3l", "sat-12l"]:
                print(f"   released {stem} {ds}-corrupted-asr u = "
                      f"{released_u(stem, lang, f'{ds}-corrupted-asr')}")

    print("\n== D. ko corruption hygiene: entities and spaces in the three TED variants ==")
    for v in VARIANTS:
        sents = load_jsonl(os.path.join(EV, "ko", f"ted2020-corrupted-asr-{v}.jsonl"))
        text = " ".join(sents)
        ent = {e: text.count(e) for e in ["&apos;", "&quot;", "&amp;", "&lt;", "&gt;", "&#124;"]}
        report["ko_hygiene"][v] = {
            "n_sentences": len(sents),
            "n_empty_sentences": sum(1 for s in sents if not s),
            "entities": ent,
            "n_hangul_chars": sum(1 for c in text if "\uac00" <= c <= "\ud7af"),
            "n_spaces_inside": sum(s.count(" ") for s in sents),
            "first_sentence": sents[0],
            "last_sentence": sents[-1],
        }
        h = report["ko_hygiene"][v]
        print(f"{v:8}: empty={h['n_empty_sentences']} hangul={h['n_hangul_chars']:6d} "
              f"spaces_inside={h['n_spaces_inside']:5d} entities={ent}")
        print(f"          first: {sents[0][:90]!r}")
        print(f"          last : {sents[-1][:90]!r}")

    print("\n== E. minimal Moses detokenizer CJK repro (envs/sateval mosestokenizer 1.2.1 perl) ==")
    from mosestokenizer import MosesDetokenizer, MosesTokenizer

    detok = MosesDetokenizer("ko")
    cases = [
        ["한국어", "단어", "테스트"],           # pure Hangul words
        ["한국어", "&apos;", "단어"],           # escaped entity between Hangul words
        ["한국어", "abc", "단어"],               # Latin word between Hangul words
        ["한국어", "3", "단어"],                 # digit between Hangul words
    ]
    for toks in cases:
        out = detok(toks)
        report["moses_repro"][f"detok ko {toks}"] = out
        print(f"   detok({toks!r}) -> {out!r}")
    detok.close()

    tok = MosesTokenizer("ko", no_escape=True)
    print("   MosesTokenizer('ko', no_escape=True) construction: OK")
    sample = "이것은 한국어 문장입니다. 하나 더 봅시다 \"quoted\" 단어 3개와 'apostrophe' 그리고 하이픈 a-b 끝."
    toks = tok(sample)
    report["moses_repro"]["tokens_ko_sample"] = toks
    print(f"   tokens: {toks}")
    tok.close()

    print("\n== F. full corrupt_asr_moses pipeline on clean ko UD sentences vs stored files ==")
    # re-run the exact build function (import from the build script) on a sample
    sys.path.insert(0, os.path.join(ROOT, "scripts", "sateval"))
    import build_evalsets as be  # noqa: E402

    clean = load_jsonl(os.path.join(EV, "ko", "ud.jsonl"))[:20]
    idx = [i for i, s in enumerate(clean) if "'" in s or '"' in s][:3]
    idx += [0, 1, 2]
    idx = sorted(set(idx))
    for no_escape, vname in ((True, "mosesne"), (False, "moses")):
        corr = be.corrupt_asr_moses(clean, "ko", no_escape=no_escape)
        stored = load_jsonl(os.path.join(EV, "ko", f"ud-corrupted-asr-{vname}.jsonl"))
        match = all(corr[i] == stored[i] for i in idx)
        report["moses_repro"][f"pipeline_sample_match_{vname}"] = match
        print(f"   {vname}: corrupt_asr_moses(clean[:20]) matches stored ud file on sample {idx}: {match}")
        for i in idx[:3]:
            print(f"     [{i}] clean   : {clean[i][:80]!r}")
            print(f"     [{i}] {vname}: {corr[i][:80]!r}")
    # char fallback comparison for the same sample
    corc = be.corrupt_asr_char(clean, "ko")
    storedc = load_jsonl(os.path.join(EV, "ko", "ud-corrupted-asr-char.jsonl"))
    matchc = all(corc[i] == storedc[i] for i in idx)
    report["moses_repro"]["pipeline_sample_match_char"] = matchc
    print(f"   char: corrupt_asr_char(clean[:20]) matches stored ud file on sample {idx}: {matchc}")

    print("\n== G. what exactly differs between the variants (ko and hi TED) ==")
    import collections
    for lang in ["ko", "hi"]:
        files = {v: load_jsonl(os.path.join(EV, lang, f"ted2020-corrupted-asr-{v}.jsonl"))
                 for v in VARIANTS}
        text = {v: " ".join(s) for v, s in files.items()}
        acc = {}
        for v in VARIANTS:
            acc[v] = {
                "apostrophes": text[v].count("'"),
                "double_quotes": text[v].count('"'),
                "hyphens": text[v].count("-"),
                "spaces_inside": sum(s.count(" ") for s in files[v]),
            }
        report[f"{lang}_variant_diff"] = {
            "accounting": acc,
            "n_mosesne_eq_char_modulo_spaces": sum(
                1 for a, b in zip(files["mosesne"], files["char"])
                if a.replace(" ", "") == b.replace(" ", "")),
            "n_moses_eq_mosesne_exactly": sum(
                1 for a, b in zip(files["moses"], files["mosesne"]) if a == b),
            "examples": [],
        }
        print(f"-- {lang}: quote/hyphen/space accounting across variants")
        for v in VARIANTS:
            print(f"   {v:8} '={acc[v]['apostrophes']:5d} \"={acc[v]['double_quotes']:5d} "
                  f"-={acc[v]['hyphens']:5d} spaces_inside={acc[v]['spaces_inside']:6d}")
        rg = report[f"{lang}_variant_diff"]
        print(f"   mosesne==char modulo spaces: {rg['n_mosesne_eq_char_modulo_spaces']}/10000; "
              f"moses==mosesne exactly: {rg['n_moses_eq_mosesne_exactly']}/10000")
        shown = 0
        for i in range(len(files["mosesne"])):
            a, b, c = files["mosesne"][i], files["moses"][i], files["char"][i]
            if a != b or a.replace(" ", "") != c.replace(" ", ""):
                rg["examples"].append({
                    "i": i, "mosesne": a[:110], "moses": b[:110], "char": c[:110]})
                print(f"   [{i}] mosesne: {a[:96]!r}")
                print(f"   [{i}] moses  : {b[:96]!r}")
                print(f"   [{i}] char   : {c[:96]!r}")
                shown += 1
                if shown >= (2 if lang == "ko" else 1):
                    break

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
