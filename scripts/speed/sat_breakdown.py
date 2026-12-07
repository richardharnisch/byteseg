#!/usr/bin/env python
"""Measurement 2: where does sat-3l-sm ONNX inference time go?

Stage-by-stage replica of the exact wtpsplit 2.2.2 path SaT.split()
takes for ONE text (wtpsplit/extract.py:extract + token_to_char_probs +
sigmoid + indices_to_sentences + the split_on_input_newlines loop):

    tokenize     HF XLM-R fast tokenizer, add_special_tokens=False,
                 return_offsets_mapping=True (the extract() call)
    chunk_build  block reduction, num_chunks, buffer + chunk assembly
    forward      ORT session.run over chunk batches (mask astype fp16,
                 input_ids astype int64, logits[:, 1:-1, :])
    accumulate   per-chunk fp16 accumulation + weights (extract's inner
                 loop) and counts
    average      (logits / counts).astype(fp16)
    to_char      token_to_char_probs: special-token span filter +
                 (n_chars, n_labels) fp32 array filled with -inf +
                 assignment
    sigmoid      1 / (1 + np.exp(-x.astype(fp32))) over the label-0 column
    split        np.where(probs > threshold), indices_to_sentences,
                 input-newline split loop

The replica is verified against the library per slice: same sentences as
list(SaT.split(...)); per-char probabilities equal SaT.predict_proba
(max abs diff reported; identical op order, so expected exactly 0).

Run for strides 64 and 256 within one process; one process per --threads
(1 and 12).  Warm-up + 3 reps on the fixed timing text
(en-EWT__clean + ko-Kaist__clean), load-gated, suspend-safe.

Output: results/speed/breakdown_sat-3l-sm__onnx__t<threads>.json
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_speed as cs  # noqa: E402

STAGES = ["tokenize", "chunk_build", "forward", "accumulate", "average",
          "to_char", "sigmoid", "split"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sat-3l-sm")
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--strides", default="64,256")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    cs.set_thread_env(args.threads)

    import numpy as np
    import onnxruntime as ort
    from wtpsplit import SaT
    from wtpsplit.utils import indices_to_sentences

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sat = SaT(args.model, ort_providers=["CPUExecutionProvider"],
              ort_kwargs={"sess_options": so})
    assert (sat.model.ort_session.get_session_options()
            .intra_op_num_threads == args.threads)
    tok = sat.tokenizer
    sess = sat.model.ort_session
    special_tokens = sat.special_tokens
    thr = cs.default_threshold(args.model)
    n_labels = 1 if "sm" in args.model else 111

    bench = cs.load_bench_text()
    keys = bench["time_text"]
    slices = [(k, cs.read_slice(k)) for k in keys]
    n_chars = sum(len(t) for _, t in slices)

    def replica(text: str, stride: int, batch_size: int):
        """One full pass, per-stage timers.

        Returns (stage_times, sentences, sentence_probs, stats) with
        op-for-op wtpsplit equivalence (see module docstring).
        """
        t = {s: 0.0 for s in STAGES}

        p0 = time.perf_counter()
        tokens = tok([text], return_offsets_mapping=True,
                     add_special_tokens=False, verbose=False)
        t["tokenize"] += time.perf_counter() - p0

        p0 = time.perf_counter()
        batch_of_texts = tokens["input_ids"]
        text_lengths = [len(x) for x in batch_of_texts]
        cls_id, sep_id = tok.cls_token_id, tok.sep_token_id
        block_size = min(512, max(text_lengths))
        if block_size > 510:
            block_size = 510  # room for CLS and SEP
        num_chunks = sum(
            math.ceil(max(length - block_size, 0) / stride) + 1
            for length in text_lengths)
        input_ids = np.zeros((num_chunks, block_size + 2), dtype=np.int64)
        attention_mask = np.zeros((num_chunks, block_size + 2),
                                  dtype=np.float32)
        locs = np.zeros((num_chunks, 3), dtype=np.int32)
        current_chunk = 0
        for i in range(len(batch_of_texts)):
            for j in range(0, text_lengths[i], stride):
                start, end = j, j + block_size
                done = False
                if end >= text_lengths[i]:
                    end = text_lengths[i]
                    start = max(end - block_size, 0)
                    done = True
                chunk = ([cls_id] + batch_of_texts[i][start:end]
                         + [sep_id])
                input_ids[current_chunk, : len(chunk)] = chunk
                attention_mask[current_chunk, : len(chunk)] = 1
                locs[current_chunk, :] = [i, start, end]
                current_chunk += 1
                if done:
                    break
        assert current_chunk == num_chunks
        all_logits = [np.zeros((length, n_labels), dtype=np.float16)
                      for length in text_lengths]
        all_counts = [np.zeros(length, dtype=np.float16)
                      for length in text_lengths]
        # weighting == "uniform"
        weights = np.ones(block_size, dtype=np.float16)
        t["chunk_build"] += time.perf_counter() - p0

        n_batches = math.ceil(len(attention_mask) / batch_size)
        for batch_idx in range(n_batches):
            b0, b1 = (batch_idx * batch_size,
                      min(len(attention_mask), (batch_idx + 1)
                          * batch_size))
            p0 = time.perf_counter()
            batch_ids = input_ids[b0:b1]
            batch_att = attention_mask[b0:b1]
            logits = sess.run(
                ["logits"],
                {"attention_mask": batch_att.astype(np.float16),
                 "input_ids": batch_ids.astype(np.int64)})[0]
            logits = logits[:, 1:-1, :]
            t["forward"] += time.perf_counter() - p0

            p0 = time.perf_counter()
            for i in range(b0, b1):
                original_idx, s_char, e_char = locs[i]
                n = e_char - s_char
                all_logits[original_idx][s_char:e_char] += (
                    weights[:n, np.newaxis] * logits[i - b0, :n])
                all_counts[original_idx][s_char:e_char] += weights[:n]
            t["accumulate"] += time.perf_counter() - p0

        p0 = time.perf_counter()
        all_logits = [(lg / counts[:, None]).astype(np.float16)
                      for lg, counts in zip(all_logits, all_counts)]
        t["average"] += time.perf_counter() - p0

        # token_to_char_probs (wtpsplit utils/__init__.py:445)
        p0 = time.perf_counter()
        token_list = tokens["input_ids"][0]
        offsets = np.asarray(tokens["offset_mapping"][0])
        token_logits = all_logits[0]
        valid_indices = np.array(
            [idx for idx, token in enumerate(token_list)
             if idx < len(offsets) and token not in special_tokens])
        valid_offsets = offsets[valid_indices]
        char_probs = np.full((len(text), token_logits.shape[1]), -np.inf)
        char_probs[valid_offsets[:, 1] - 1] = token_logits[valid_indices]
        t["to_char"] += time.perf_counter() - p0

        p0 = time.perf_counter()
        sentence_probs = 1 / (1 + np.exp(
            -char_probs[:, 0].astype(np.float32)))
        t["sigmoid"] += time.perf_counter() - p0

        p0 = time.perf_counter()
        idx = np.where(sentence_probs > thr)[0]
        sentences = indices_to_sentences(text, idx)
        new_sents = []
        for i, s in enumerate(sentences):
            if i < len(sentences) - 1 and s.endswith("\n"):
                s = s[:-1]
            new_sents.extend(s.split("\n"))
        t["split"] += time.perf_counter() - p0

        stats = {"n_tokens": text_lengths[0], "n_chunks": num_chunks,
                 "block": block_size, "n_chars": len(text)}
        return t, new_sents, sentence_probs, stats

    out = {"model": args.model, "backend": "onnx", "threads": args.threads,
           "slices": keys, "chars": n_chars, "threshold": thr,
           "machine": cs.machine_info(), "reps": {}}

    for stride in [int(s) for s in args.strides.split(",")]:
        # ---- library references for verification (gated) ----------------
        ref = {}
        for k, text in slices:
            cs.gate(f"breakdown ref {k} s{stride}", args.threads)
            tw0 = time.time()
            pr = sat.predict_proba(text, stride=stride, block_size=512,
                                   batch_size=32)
            pr = (pr if isinstance(pr, np.ndarray)
                  else np.asarray(list(pr)[0]))
            ref_split = list(sat.split(text, stride=stride,
                                       block_size=512, batch_size=32))
            cs.append_activity(tw0, time.time(), args.threads)
            ref[k] = {"probs": pr, "sentences": ref_split}

        pass_log: list[dict] = []

        def one_pass():
            per = {s: 0.0 for s in STAGES}
            ver = []
            stat_acc = {}
            for k, text in slices:
                t, sents, sp, stats = replica(text, stride, 32)
                for s in STAGES:
                    per[s] += t[s]
                r = ref[k]
                dprob = float(np.max(np.abs(sp - r["probs"])))
                same = (len(sents) == len(r["sentences"])
                        and all(a == b for a, b in
                                zip(sents, r["sentences"])))
                ver.append({"key": k, "sentence_count": len(sents),
                            "ref_count": len(r["sentences"]),
                            "sentences_equal": bool(same),
                            "max_prob_diff": dprob})
                stat_acc[k] = stats
            per["total"] = sum(per[s] for s in STAGES)
            pass_log.append({"stages": per, "verify": ver,
                             "stats": stat_acc})
            return per["total"]

        cs.gate(f"breakdown warmup s{stride} t{args.threads}",
                args.threads)
        tw0 = time.time()
        one_pass()
        cs.append_activity(tw0, time.time(), args.threads)
        pass_log.clear()  # warm-up not reported

        res = cs.timed_reps(one_pass, reps=args.reps,
                            label=f"breakdown {args.model} s{stride} "
                                  f"t{args.threads}",
                            nthreads=args.threads, gate_each_rep=True)

        stage_by_rep = {s: [p["stages"][s] for p in pass_log]
                        for s in STAGES + ["total"]}
        med = {}
        for s, vals in stage_by_rep.items():
            v = sorted(vals)
            n = len(v)
            med[s] = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1]
                                                    + v[n // 2])
        out["reps"][f"s{stride}"] = {
            "stage_times_s": stage_by_rep,
            "stage_median_s": med,
            "stage_share": {s: med[s] / med["total"] for s in STAGES},
            "chars_per_s_replica_total": n_chars / med["total"],
            "timed_reps_total_perf_s": [r["perf_s"] for r in res["reps"]],
            "timed_reps_median_s": res["median_perf_s"],
            "timed_reps_min_max_s": [res["min_perf_s"],
                                     res["max_perf_s"]],
            "suspends": res.get("suspends", []),
            "gates": res.get("gates", []),
            "verify": pass_log[-1]["verify"] if pass_log else [],
            "stats": pass_log[-1]["stats"] if pass_log else {},
        }
        print(f"{args.model} s{stride} t{args.threads}: median total "
              f"{med['total']:.2f}s -> {n_chars / med['total']:,.0f} c/s | "
              + " ".join(f"{s} {med[s]:.3f}s ({med[s] / med['total']:.0%})"
                         for s in STAGES), flush=True)
        assert all(v["sentences_equal"] and v["max_prob_diff"] == 0.0
                   for rep_ver in [p["verify"] for p in pass_log]
                   for v in rep_ver), "replica != library"

    cs.dump_json(cs.OUT / f"breakdown_{args.model}__onnx__"
                 f"t{args.threads}.json", out)
    print("wrote", f"results/speed/breakdown_{args.model}__onnx__"
          f"t{args.threads}.json")


if __name__ == "__main__":
    main()
