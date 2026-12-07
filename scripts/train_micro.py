#!/usr/bin/env python
"""Train Microsplit v2: fully-convolutional over raw byte chunks.

- Samples random 2048-byte chunks of the train corpus; one forward labels all
  candidates in the chunk; BCE at the natural class ratio (calibration).
- Candidates within SAFE_MARGIN bytes of a chunk edge are masked from the
  loss (their context is cut). Safe-zone candidates only.
- Dev boundary-F1 per epoch on the full inference path; per-epoch checkpoints.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit.datax import boundary_byte_offsets, char_start_bytes  # noqa: E402
from microsplit.evalx import prf_multi  # noqa: E402
from microsplit.model import CHUNK, ByteFC, MicroSplit  # noqa: E402
from microsplit.triggers import candidate_positions, paragraph_end_offsets  # noqa: E402
from microsplit.ud_text import load_built  # noqa: E402

RESULTS = ROOT / "results"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
STEPS_PER_EPOCH = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
LR = 1e-3
BATCH = 8          # chunks per step
SAFE = 256         # bytes of context a candidate needs inside a chunk
THREADS = int(sys.argv[3]) if len(sys.argv) > 3 else 10


class Corpus:
    """Byte-stream corpus of one split with candidate byte offsets + labels."""

    def __init__(self, split: str, treebanks: list[str]):
        self.texts: list[bytes] = []
        self.bb: list[np.ndarray] = []
        self.yy: list[np.ndarray] = []
        self.cum_bytes = [0]
        for tb in treebanks:
            b = load_built(ROOT / "data/built" / tb / split)
            par = paragraph_end_offsets(b.text)
            cand = [p for p in candidate_positions(b.text) if p not in par]
            enc = np.frombuffer(b.text.encode("utf-8"), dtype=np.uint8)
            starts = char_start_bytes(b.text)
            bbs = boundary_byte_offsets(starts, cand)
            y = np.fromiter((int(p in b.gold) for p in cand), dtype=np.uint8, count=len(cand))
            self.texts.append(enc)
            self.bb.append(bbs)
            self.yy.append(y)
            self.cum_bytes.append(self.cum_bytes[-1] + len(enc))
        self.total = self.cum_bytes[-1]

    def sample_chunk(self):
        """One random (m, C) uint8 chunk + candidate indices + labels."""
        t = np.random.randint(0, len(self.texts))
        enc = self.texts[t]
        n = len(enc)
        o = np.random.randint(0, max(1, n - CHUNK))
        chunk = np.zeros(CHUNK, dtype=np.uint8)
        end = min(n, o + CHUNK)
        chunk[: end - o] = enc[o: end]
        bb = self.bb[t]
        lo = int(np.searchsorted(bb, o + SAFE, side="left"))
        hi = int(np.searchsorted(bb, end - SAFE, side="right"))
        sel = np.arange(lo, hi)
        local = bb[sel] - o
        keep = (local >= SAFE) & (local < CHUNK - SAFE)
        sel = sel[keep]
        local = local[keep]
        # candidates in the zero-padded tail have no real context; also mask
        # candidates whose context runs past `end` into padding
        y = self.yy[t][sel]
        return chunk, local, y


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(THREADS)
    built_dir = ROOT / "data/built"
    treebanks = sorted(
        d.name for d in built_dir.iterdir()
        if (d / "train").exists() and (d / "dev").exists()
    )
    print(f"train treebanks: {treebanks}", flush=True)
    t0 = time.time()
    train = Corpus("train", treebanks)
    print(f"train corpus: {train.total:,} bytes ({time.time() - t0:.0f}s)", flush=True)
    dev_built = {tb: load_built(built_dir / tb / "dev") for tb in treebanks}

    model = ByteFC()
    nparams = sum(p.numel() for p in model.parameters())
    print(f"params: {nparams:,} ({nparams * 4 / 1024:.0f} KB fp32) "
          f"receptive field: {model.receptive_field()} bytes", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    total_steps = EPOCHS * STEPS_PER_EPOCH + 1
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=total_steps
    )
    lossf = torch.nn.BCEWithLogitsLoss()

    best = {"dev_f1": -1.0}
    ms = MicroSplit(model)
    for ep in range(EPOCHS):
        model.train()
        tot, nb, t0 = 0.0, 0, time.time()
        for step in range(STEPS_PER_EPOCH):
            xs = np.zeros((BATCH, CHUNK), dtype=np.uint8)
            locs, ys_ = [], []
            for b in range(BATCH):
                chunk, local, y = train.sample_chunk()
                xs[b] = chunk
                locs.append(local)
                ys_.append(y)
            x = torch.from_numpy(xs.astype(np.int64))
            logits = model(x)
            losses = []
            for b in range(BATCH):
                if len(locs[b]) == 0:
                    continue
                losses.append(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        logits[b, torch.from_numpy(locs[b])],
                        torch.from_numpy(ys_[b].astype(np.float32)),
                    )
                )
            if not losses:
                continue
            loss = torch.stack(losses).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        # dev eval on the true inference path
        model.eval()
        runs = []
        for tb, b_obj in dev_built.items():
            preds = ms.boundaries(b_obj.text)
            runs.append((preds, b_obj.gold))
        res = prf_multi(runs)
        print(
            f"epoch {ep}: loss {tot / max(1, nb):.4f} dev P {res['precision']:.4f} "
            f"R {res['recall']:.4f} F1 {res['f1']:.5f} ({(time.time() - t0) / 60:.1f} min)",
            flush=True,
        )
        if res["f1"] > best["dev_f1"]:
            best = {"dev_f1": res["f1"]}
            RESULTS.mkdir(exist_ok=True)
            torch.save(
                {
                    "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
                    "dev_f1": res["f1"], "treebanks": treebanks, "params": nparams,
                    "arch": {"dim": 16, "width": 48,
                             "dilations": (1, 2, 4, 8, 16, 32, 64)},
                    "epoch": ep,
                },
                RESULTS / "micro_cnn.pt",
            )
            print(f"  saved checkpoint (dev F1 {res['f1']:.5f})", flush=True)

    # dump dev probs of the final model for threshold/cascade tuning
    state = torch.load(RESULTS / "micro_cnn.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    ms = MicroSplit(model)
    dump = {}
    for tb, b_obj in dev_built.items():
        cand, probs = ms.predict_proba(b_obj.text)
        dump[tb] = {
            "cand": cand,
            "probs": [round(float(q), 4) for q in probs],
            "gold": sorted(b_obj.gold),
            "para": sorted(paragraph_end_offsets(b_obj.text)),
        }
    (RESULTS / "dev_probs.json").write_text(json.dumps(dump))
    print(f"done. best dev F1 {best['dev_f1']:.5f}", flush=True)


if __name__ == "__main__":
    main()
