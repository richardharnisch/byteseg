#!/usr/bin/env python
"""Measurement 3: tokens/char and bytes/char per language (XLM-R tokenizer).

Per benchmark slice (the 20 cut slices from bench_text.json):
- n_tokens: XLM-R fast tokenizer, add_special_tokens=False,
  return_offsets_mapping=True - exactly how wtpsplit extract() tokenizes;
- n_chars, n_bytes (utf-8), n_words (whitespace-separated non-empty);
- ratios: tokens/char, tokens/word, bytes/char, words/char, chars/token.

Also measurement 2's tokenizer floor: the Hugging Face XLM-R tokenizer
ALONE (single string per call, TOKENIZERS_PARALLELISM=false = 1 rust
thread), end-to-end chars/s with warm-up + 3 reps per slice.

Output: results/speed/tok_stats.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_speed as cs  # noqa: E402

cs.ensure_src()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    cs.set_thread_env(args.threads)

    import numpy as np
    from transformers import AutoTokenizer

    bench = cs.load_bench_text()
    tok = AutoTokenizer.from_pretrained(
        "facebookAI/xlm-roberta-base", verbose=False)

    records = {}
    for key, rec in bench["records"].items():
        text = cs.read_slice(key)
        n_chars = len(text)
        n_bytes = len(text.encode("utf-8"))
        # whitespace-word count for the word-level student model
        n_words = sum(1 for w in text.split() if w)

        # floor timing (single string, warm-up + 3 reps, load-gated)
        def one():
            t0 = time.perf_counter()
            enc = tok(text, return_offsets_mapping=True,
                      add_special_tokens=False, verbose=False)
            return time.perf_counter() - t0, enc

        gate = cs.gate(f"tokfloor {key}", args.threads)
        one()  # warm-up
        timing = cs.timed_reps(lambda: one()[0], reps=3,
                               label=f"tokfloor {key}",
                               nthreads=args.threads, gate_each_rep=True)
        _, enc = one()
        per_call_s = timing["median_perf_s"]

        # count AFTER timing (tokenize once more for the counts)
        ids = enc["input_ids"]
        offs = np.asarray(enc["offset_mapping"])
        # probes.tokenize_text drops zero-length spans; none exist for this
        # tokenizer, so len(ids) == len(offs) is the token count.
        n_tokens = len(ids)
        records[key] = {
            "treebank": rec["treebank"], "lang": rec["lang"],
            "variant": rec["variant"],
            "n_chars": n_chars, "n_bytes": n_bytes, "n_tokens": n_tokens,
            "n_words": n_words,
            "tokens_per_char": n_tokens / n_chars,
            "bytes_per_char": n_bytes / n_chars,
            "tokens_per_word": n_tokens / n_words,
            "words_per_char": n_words / n_chars,
            "chars_per_token": n_chars / n_tokens,
            "tokenizer_floor": {
                "median_s": per_call_s,
                "times_s": timing["reps"],
                "chars_per_s": n_chars / per_call_s,
            },
        }
        print(f"{key}: tokens {n_tokens} chars {n_chars} "
              f"tok/char {n_tokens / n_chars:.3f} bytes/char "
              f"{n_bytes / n_chars:.3f} floor {n_chars / per_call_s:,.0f} c/s",
              flush=True)

    # macro (simple mean over the 10 sets, per variant)
    macro = {}
    for var in ("clean", "nopunct_all_lower"):
        keys = [k for k in records if records[k]["variant"] == var]
        macro[var] = {
            "tokens_per_char": sum(records[k]["tokens_per_char"]
                                   for k in keys) / len(keys),
            "bytes_per_char": sum(records[k]["bytes_per_char"]
                                  for k in keys) / len(keys),
            "chars_per_token": sum(records[k]["chars_per_token"]
                                   for k in keys) / len(keys),
            "tokens_per_word": sum(records[k]["tokens_per_word"]
                                   for k in keys) / len(keys),
            "floor_chars_per_s_macro_slices": sum(
                records[k]["n_chars"] for k in keys) / sum(
                records[k]["tokenizer_floor"]["median_s"] for k in keys),
        }
    doc = {
        "threads": args.threads,
        "machine": cs.machine_info(),
        "note": ("floor = HF XLM-R fast tokenizer alone, one string per call "
                 "(the extract() pattern), 1 rust thread "
                 "(TOKENIZERS_PARALLELISM=false), warmup+3 reps median"),
        "macro": macro,
        "records": records,
    }
    cs.dump_json(cs.OUT / "tok_stats.json", doc)
    print("macro:", {k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                         for kk, vv in v.items()} for k, v in macro.items()})


if __name__ == "__main__":
    main()
