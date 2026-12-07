#!/usr/bin/env python
"""Measurement 4: analytic compute, MFLOPs per input character.

SaT models (sat-1l/-3l/-12l and their -sm variants; XLM-R base shape:
hidden 768, FFN 3072, 12 heads, 111 output labels non-sm / 1 label sm)
at strides 64/128/256/512, block_size 512:

- one chunk = 510 content tokens + CLS + SEP, ALWAYS run as a full
  (batch_row, 512) padding (= how ORT executes it; every chunk of a text
  costs the full 512 positions, including the shorter tail chunk);
- per position per layer MACs: Q/K/V/O projections 4*d^2 + attention
  (QK^T and AV) 2 * S_mean * d + FFN 2*d*ffn;
- S_mean = 512 for the -sm models (full attention over the padded block).
  For the lookahead models the mask is tril(+la) with per-layer la =
  48 // num_layers (sat-1l/3l/12l: 48/16/4): row i attends j in
  [0, min(i + la, 511]], whose mean over the 512 rows is computed exactly;
- classifier head d * num_labels per position;
- embedding lookups, LayerNorm, softmax, biases, GELU, residual adds are
  IGNORED (not matmuls); FLOPs = 2 * MACs;
- chunk counts per slice come from the exact chunk plan replica
  (microsplit.probes.chunk_plan, verified against wtpsplit extract.py),
  with the REAL per-slice token counts from tok_stats.json, so the
  redundancy factor (processed positions / input tokens) is exact.

Hypothetical students (per processed unit; each unit processed exactly
once, no overlap):
  (a) subword transformer, 4 layers, hidden 256, FFN 1024, local
      attention window 128, assumes the SAME XLM-R tokenizer and its
      measured chars/token;
  (b) subword transformer, 6 layers, hidden 384, FFN 1536, window 256,
      same tokenizer assumption;
  (c) our byte-level ByteFC: dim 16, width 48, dilations 1..64,
      per BYTE: proj 1x1 conv 16->48 + 7 blocks of conv3 and width 48
      + head 1x1 48->1 (batch/GELU/residual ignored); per CHAR via the
      measured bytes/char;
  (d) byte-level dilated CNN: 10 layers, width 128, conv3 per layer per
      BYTE; per CHAR via measured bytes/char;
  (e) word-level hashed-embedding model: one embedding per whitespace
      word (lookup ignored), 2-layer BiGRU hidden 256; layer 1 input =
      embedding dim 64 (ASSUMPTION, stated), layer 2 input = 512
      (bidirectional concat); 3*(in+hid)*hid MACs per direction per
      layer; + a 512->1 head; per CHAR via measured words/char.

Output: results/speed/mflops.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_speed as cs  # noqa: E402

cs.ensure_src()

D, FFN, BLOCK = 768, 3072, 512          # XLM-R base shapes; block = 510+2
LABELS = {"sm": 1, "base": 111}
STRIDES = [64, 128, 256, 512]


def smean_full() -> float:
    return float(BLOCK)


def smean_lookahead(la: int) -> float:
    """Mean row-sum of tril(ones(512,512), diagonal=la): row i attends
    min(i + la, 511) - 0 + 1 columns."""
    total = sum(min(i + la, BLOCK - 1) + 1 for i in range(BLOCK))
    return total / BLOCK


def per_position_macs(d: int, ffn: int, smean: float) -> int:
    """Per position per layer: 4 projections + attention (2 matmuls) + FFN."""
    return 4 * d * d + 2 * smean * d + 2 * d * ffn


def layer_cost(la: int | None) -> dict:
    smean = smean_full() if la is None else smean_lookahead(la)
    return {"s_mean": smean,
            "per_position_per_layer_macs": per_position_macs(D, FFN, smean)}


def chunk_macs(layers: int, la: int | None, labels: int) -> int:
    """MACs for one chunk row (512 positions incl. CLS/SEP)."""
    lc = layer_cost(la)
    per_pos = layers * lc["per_position_per_layer_macs"] + D * labels
    return per_pos * BLOCK


def n_chunks(n_tokens: int, stride: int, block_size: int = 512) -> int:
    from microsplit.probes import chunk_plan

    plan, _ = chunk_plan(n_tokens, block_size, stride)
    return len(plan)


def main() -> None:
    tok = json.loads((cs.OUT / "tok_stats.json").read_text(encoding="utf-8"))
    records = tok["records"]

    sat_models = {
        "sat-1l": {"layers": 1, "la": 48, "labels": LABELS["base"]},
        "sat-3l": {"layers": 3, "la": 16, "labels": LABELS["base"]},
        "sat-12l": {"layers": 12, "la": 4, "labels": LABELS["base"]},
        "sat-1l-sm": {"layers": 1, "la": None, "labels": LABELS["sm"]},
        "sat-3l-sm": {"layers": 3, "la": None, "labels": LABELS["sm"]},
        "sat-12l-sm": {"layers": 12, "la": None, "labels": LABELS["sm"]},
    }
    out = {"assumptions": {
        "macs": "FLOPs = 2 * MACs (multiply-accumulate)",
        "counted": ("matmuls only: Q/K/V/O projections 4*d^2, attention "
                    "QK^T + AV 2*S_mean*d, FFN 2*d*ffn, classifier d*labels"
                    " per position"),
        "ignored": ("embedding lookups, LayerNorm, softmax, biases, GELU, "
                    "residual adds; CLS/SEP positions cost like content "
                    "positions (already inside the 512)"),
        "chunk": ("every chunk runs as a full (row, 512) padded block "
                  "(static ONNX shapes): tail chunks cost the same as "
                  "full ones"),
        "s_mean": {"sm": "512 (full attention over the padded block)",
                   "base": "exact mean row-sum of the tril(+la) lookahead "
                           "mask over the 512x512 window"},
        "chunk_plan": "microsplit.probes.chunk_plan (verified extract() "
                      "replica), real token counts from tok_stats.json",
    }, "layer_cost": {}, "per_slice": {}, "macro": {}, "students": {}}

    for name, cfg in sat_models.items():
        lc = layer_cost(cfg["la"])
        out["layer_cost"][name] = {
            "layers": cfg["layers"], "effective_lookahead": cfg["la"],
            "labels": cfg["labels"], **lc,
            "per_chunk_macs": chunk_macs(cfg["layers"], cfg["la"],
                                        cfg["labels"]),
        }

    # per slice x model x stride
    for key, rec in records.items():
        n_tok = rec["n_tokens"]
        n_chars = rec["n_chars"]
        row = {}
        for name, cfg in sat_models.items():
            per_chunk = out["layer_cost"][name]["per_chunk_macs"]
            for st in STRIDES:
                nc = n_chunks(n_tok, st)
                macs = nc * per_chunk
                row[f"{name}__s{st}"] = {
                    "n_tokens": n_tok, "n_chunks": nc,
                    "redundancy": nc * BLOCK / n_tok,
                    "mflops_per_char": 2 * macs / n_chars / 1e6,
                }
        out["per_slice"][key] = row

    # macro per model x stride (mean over the 10 sets, per variant)
    for var in ("clean", "nopunct_all_lower"):
        keys = [k for k in records if records[k]["variant"] == var]
        mac = {}
        for name in sat_models:
            for st in STRIDES:
                vals = [out["per_slice"][k][f"{name}__s{st}"]
                        ["mflops_per_char"] for k in keys]
                mac[f"{name}__s{st}"] = sum(vals) / len(vals)
        out["macro"][var] = mac

    # students -------------------------------------------------------------
    # per processed unit MACs (no overlap; head = d MACs unless noted)
    students = {
        "a_subword_tf_4L_d256_ffn1024_w128": {
            "desc": "subword transformer 4 layers, hidden 256, FFN 1024, "
                    "128-token local window, no overlap, XLM-R tokenizer",
            "per_token_macs": 4 * per_position_macs(256, 1024, 128.0),
            "unit": "token",
        },
        "b_subword_tf_6L_d384_ffn1536_w256": {
            "desc": "subword transformer 6 layers, hidden 384, FFN 1536, "
                    "256-token local window, no overlap, XLM-R tokenizer",
            "per_token_macs": 6 * per_position_macs(384, 1536, 256.0),
            "unit": "token",
        },
        "c_bytefc_dim16_w48_dil1-64": {
            "desc": "ByteFC dim 16, width 48, dilations 1..64 (RF 255), "
                    "per byte: proj 16*48 + 7 blocks * 3*48*48 + head 48",
            "per_byte_macs": 16 * 48 + 7 * (3 * 48 * 48) + 48,
            "unit": "byte",
        },
        "d_byte_cnn_w128_10L": {
            "desc": "byte-level dilated CNN, 10 layers of conv3, width 128, "
                    "per byte: 10 * 3 * 128 * 128",
            "per_byte_macs": 10 * (3 * 128 * 128),
            "unit": "byte",
        },
        "e_word_bigru_emb64_h256": {
            "desc": "word-level hashed embeddings (dim 64, assumption) + "
                    "2-layer BiGRU hidden 256 per whitespace word + 512->1 "
                    "head; per word: 2 * [3*(64+256)*256 + 3*(512+256)*256] "
                    "+ 512",
            "per_word_macs": 2 * (3 * (64 + 256) * 256 + 3 * (512 + 256)
                                  * 256) + 512,
            "unit": "word",
        },
    }
    for name, cfg in students.items():
        st = {"per_unit_macs": None, "unit": cfg["unit"], "desc": cfg["desc"]}
        for k in ("per_token_macs", "per_byte_macs", "per_word_macs"):
            if k in cfg:
                st["per_unit_macs"] = cfg[k]
        st["per_unit_mflops"] = 2 * st["per_unit_macs"] / 1e6
        out["students"][name] = st

    for name, st in out["students"].items():
        per_slice = {}
        for key, rec in records.items():
            if st["unit"] == "token":
                v = st["per_unit_mflops"] * rec["n_tokens"] / rec["n_chars"]
            elif st["unit"] == "byte":
                v = st["per_unit_mflops"] * rec["n_bytes"] / rec["n_chars"]
            else:  # word
                v = st["per_unit_mflops"] * rec["n_words"] / rec["n_chars"]
            per_slice[key] = v
        st["per_slice_mflops_per_char"] = per_slice
        st["macro"] = {
            var: sum(v for k, v in per_slice.items()
                     if records[k]["variant"] == var) / 10
            for var in ("clean", "nopunct_all_lower")
        }

    cs.dump_json(cs.OUT / "mflops.json", out)

    # ----- print a compact summary -----------------------------------------
    print("SaT MFLOPs/input char (macro over 10 sets, clean):")
    hdr = "model      " + "".join(f"  s{st:<10d}" for st in STRIDES)
    print(hdr)
    for name in sat_models:
        vals = [out["macro"]["clean"].get(f"{name}__s{st}") for st in STRIDES]
        print(f"{name:<10} " + "".join(f"{v:>11.1f} " for v in vals))
    print("Students, MFLOPs/input char (macro, clean / nopunct_all_lower):")
    for name, st in out["students"].items():
        m = st["macro"]
        print(f"  {name}: {m['clean']:.3f} / {m['nopunct_all_lower']:.3f}")
    print("layer cost details:")
    for name, cfg in out["layer_cost"].items():
        print(f"  {name}: S_mean {cfg['s_mean']:.1f}, "
              f"per-pos-per-layer MACs {cfg['per_position_per_layer_macs']:,}"
              f", per chunk {cfg['per_chunk_macs']:,} MACs")


if __name__ == "__main__":
    main()
