"""Shared training library for Microsplit v3 (entry point: scripts/train_v3.py).

Correctness properties the v2 trainer (scripts/train_micro.py, frozen) lacked:

- margins derived from the model: half = (rf-1)//2, safe >= half,
  training chunk >= 8 * safe (asserted here);
- REAL text edges are trained: a chunk anchored at byte 0 or reaching the
  text end scores candidates over zero padding OUTSIDE the text, which is
  exactly what the inference path does at the first/last window; only
  ARTIFICIAL chunk cuts are masked (sampling restricted to candidates whose
  receptive field actually touches the edge, so the loss is not distorted);
- paragraph-end offsets are hard boundaries: excluded from candidates and
  the loss (from para.json per entry, or computed from the text);
- chunks are drawn from corpus entries in proportion to the configured
  weight;
- natural class-ratio BCE: one mean over every candidate in the batch;
- AdamW + OneCycleLR stepped EXACTLY `steps` times (v2 configured
  total_steps = epochs*steps + 1 and silently never completed the schedule);
- checkpoints store the real arch + receptive field (model.save_checkpoint).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .evalx import prf
from .model import (ByteFC, MicroSplit, min_chunk, save_checkpoint, safe_margin)
from .triggers import candidate_positions, paragraph_end_offsets


# --------------------------------------------------------------------------
# corpus spec: a list of entries {text_path, gold_path, para_path?, weight?}
# (accepts a JSON file containing such a list)
# --------------------------------------------------------------------------

def load_spec(spec) -> list[dict]:
    """Validate a corpus spec; returns entries with resolved Paths."""
    if isinstance(spec, (str, Path)):
        spec = json.loads(Path(spec).read_text(encoding="utf-8"))
    if not isinstance(spec, list) or not spec:
        raise ValueError(f"corpus spec must be a non-empty JSON list, got {spec!r}")
    used: set[str] = set()
    entries = []
    for i, e in enumerate(spec):
        if not isinstance(e, dict):
            raise ValueError(f"spec entry {i} is not an object: {e!r}")
        tpath = Path(e["text_path"])
        gpath = Path(e["gold_path"])
        ppath = Path(e["para_path"]) if e.get("para_path") else None
        for p in (tpath, gpath) + ((ppath,) if ppath else ()):
            if not p.is_file():
                raise FileNotFoundError(f"spec entry {i}: {p} not found")
        w = float(e.get("weight", 1.0))
        if w <= 0:
            raise ValueError(f"spec entry {i}: weight must be > 0, got {w}")
        name = str(e.get("name") or tpath.parent.name)
        if name in used:
            name = f"{name}#{i}"
        used.add(name)
        entries.append({"name": name, "text_path": tpath, "gold_path": gpath,
                        "para_path": ppath, "weight": w})
    return entries


def load_entry_raw(entry: dict) -> dict:
    """text / gold / paragraph-end offsets of one spec entry."""
    text = Path(entry["text_path"]).read_text(encoding="utf-8")
    gold = set(json.loads(Path(entry["gold_path"]).read_text(encoding="utf-8")))
    if entry.get("para_path"):
        para = set(json.loads(Path(entry["para_path"]).read_text(encoding="utf-8")))
    else:
        para = paragraph_end_offsets(text)
    return {"name": entry["name"], "text": text, "gold": gold, "para": para}


# --------------------------------------------------------------------------
# training corpus with edge-aware chunk sampling
# --------------------------------------------------------------------------

class TrainCorpus:
    """Byte streams of all training entries; chunks sampled by entry weight.

    `sample` mirrors the inference window rule (model.MicroSplit) exactly:

    - left_ok  = 0 if the chunk starts at the real text start else safe
    - right_ok = chunk length if the chunk reaches the real text end
                 else chunk length - safe

    so a chunk anchored at a text edge trains the zero-padding condition
    that inference sees at the first/last window, while artificial cuts
    (mid-text chunk boundaries) are masked. Anchor chunks additionally
    restrict candidates to those whose receptive field actually reaches the
    edge (<= half bytes away), so edge anchoring boosts exactly the
    candidates the v2 sampler never trained instead of re-scoring whole
    interior regions.
    """

    def __init__(self, entries: list[dict], receptive_field: int,
                 chunk: int, edge_frac: float = 0.05):
        self.entries = entries
        self.safe = safe_margin(receptive_field)  # assert rf sanity
        self.half = self.safe
        need = min_chunk(self.safe)
        if chunk < need:
            raise ValueError(
                f"chunk {chunk} < 8 * safe = {need} for receptive field "
                f"{receptive_field}; chunks must carry a full keep-region")
        self.chunk = int(chunk)
        if not 0.0 <= edge_frac < 1.0:
            raise ValueError(f"edge_frac must be in [0, 1), got {edge_frac}")
        self.edge_frac = float(edge_frac)

        self.enc: list[np.ndarray] = []
        self.bb: list[np.ndarray] = []
        self.yy: list[np.ndarray] = []
        for e in entries:
            raw = load_entry_raw(e)
            para = raw["para"]
            cand = [p for p in candidate_positions(raw["text"]) if p not in para]
            enc = np.frombuffer(raw["text"].encode("utf-8"), dtype=np.uint8)
            if not cand:
                self.enc.append(enc)
                self.bb.append(np.zeros(0, dtype=np.int64))
                self.yy.append(np.zeros(0, dtype=np.uint8))
                continue
            from .datax import boundary_byte_offsets, char_start_bytes
            starts = char_start_bytes(raw["text"])
            bb = boundary_byte_offsets(starts, cand)  # sorted byte offsets
            y = np.fromiter((int(p in raw["gold"]) for p in cand),
                            dtype=np.uint8, count=len(cand))
            self.enc.append(enc)
            self.bb.append(bb)
            self.yy.append(y)
        w = np.asarray([e["weight"] for e in entries], dtype=np.float64)
        self.cum_w = np.cumsum(w / w.sum())
        self.total_bytes = sum(len(x) for x in self.enc)

    def sample_chunk(self, rng: np.random.Generator):
        """One draw: (chunk (C,) uint8, o start byte, local byte positions,
        labels). `o + local` = absolute boundary byte."""
        e = int(np.searchsorted(self.cum_w, rng.random(), side="right"))
        e = min(e, len(self.enc) - 1)
        enc, bb, y = self.enc[e], self.bb[e], self.yy[e]
        n = len(enc)
        CH, safe, half = self.chunk, self.safe, self.half
        r = rng.random()
        focus = None
        if r < self.edge_frac:
            # anchored chunk: exercise a real text edge with EXACTLY the
            # semantics the inference path has there (see MicroSplit):
            # - start edge: chunk content begins at row position 0 ->
            #   implicit conv zero padding before the text;
            # - end edge: >= half explicit pad bytes after the text.
            if rng.random() < 0.5 or n <= CH:
                o = 0
                focus = "start"
            else:
                lo = max(0, n - CH + half)  # ensures >= half padding in the row
                hi = max(lo + 1, n - safe)   # keep-region stays non-degenerate
                o = int(rng.integers(lo, hi))
                focus = "end"
        else:
            o = int(rng.integers(0, max(1, n - CH)))
        end = min(n, o + CH)
        chunk = np.zeros(CH, dtype=np.uint8)
        chunk[: end - o] = enc[o: end]
        lo = int(np.searchsorted(bb, o, side="left"))
        hi = int(np.searchsorted(bb, end, side="right"))
        local = bb[lo:hi] - o
        # identical to the inference keep rule (real edges allowed)
        left_ok = 0 if o == 0 else safe
        right_ok = (end - o) if end >= n else (end - o) - safe
        keep = (local >= left_ok) & (local < right_ok)
        # anchor chunks score only candidates whose receptive field actually
        # reaches the real edge (others are interior candidates; interior
        # chunks already cover them), so the loss is not distorted:
        # - start-affected: boundary byte < half from the text start;
        # - end-affected: boundary byte >= half from the text end AND the
        #   chunk row really carries >= half padding bytes after it
        #   (matches the inference suffix guarantee).
        pad_tail = CH - (end - o)
        if focus == "start":
            keep &= ((local < half) |
                     ((end >= n) & (local >= (end - o) - half) & (pad_tail >= half)))
        elif focus == "end":
            assert pad_tail >= half
            keep &= (local >= (end - o) - half)
        sel = np.flatnonzero(keep)
        return o, chunk, local[sel], y[lo:hi][sel]

    def batch(self, rng: np.random.Generator, batch: int):
        xs = np.zeros((batch, self.chunk), dtype=np.uint8)
        blocals, ys = [], []
        for b in range(batch):
            _, xs[b], loc, y = self.sample_chunk(rng)
            blocals.append(loc)
            ys.append(y)
        return xs, blocals, ys


# --------------------------------------------------------------------------
# dev evaluation through the true inference path
# --------------------------------------------------------------------------

def evaluate_dev(ms: MicroSplit, dev_raw: list[dict], threshold: float,
                 batch_windows: int = 8) -> dict:
    """Per-entry P/R/F1 (standard and non-paragraph) + macro means."""
    per = {}
    for raw in dev_raw:
        cand, probs = ms.predict_proba(raw["text"], batch_windows=batch_windows)
        para = raw["para"]
        preds = {p for p, q in zip(cand, probs) if q >= threshold} | para
        m = prf(preds, raw["gold"])
        m_np = prf(preds - para, raw["gold"] - para)
        per[raw["name"]] = {"f1": m["f1"], "precision": m["precision"],
                            "recall": m["recall"], "pred": m["pred"],
                            "gold": m["gold"],
                            "f1_nonpara": m_np["f1"]}
    mean = lambda key: sum(v[key] for v in per.values()) / len(per)
    return {"per_entry": per, "mean_f1": mean("f1"),
            "mean_f1_nonpara": mean("f1_nonpara")}


# --------------------------------------------------------------------------
# run log
# --------------------------------------------------------------------------

class RunLog:
    def __init__(self, path: Path | None = None, echo: bool = True):
        self.path = path
        self.echo = echo
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        if self.echo:
            print(line, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


# --------------------------------------------------------------------------
# training driver
# --------------------------------------------------------------------------

@dataclass
class TrainConfig:
    name: str = "run"
    steps: int = 150
    epochs: int = 1
    batch: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0
    threads: int = 4
    arch: dict = field(default_factory=lambda: {
        "dim": 16, "width": 48, "dilations": [1, 2, 4, 8, 16, 32, 64]})
    chunk: int | None = None          # default: max(CHUNK legacy, 8 * safe)
    edge_frac: float = 0.05           # fraction of chunks anchored at a real edge
    threshold: float = 0.5
    batch_windows: int = 8
    log_every: int = 50
    train: list = field(default_factory=list)
    dev: list = field(default_factory=list)


def run_training(cfg: TrainConfig, run_dir: Path) -> Path:
    """Train and write artifacts into `run_dir` (must already exist).

    Writes: best.pt, config.json, train.log, metrics.json, dev_probs.json.
    Returns run_dir.
    """
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    log = RunLog(run_dir / "train.log")

    model = ByteFC(**cfg.arch)
    rf = int(model.receptive_field())
    safe = safe_margin(rf)
    need_chunk = min_chunk(safe)
    from .model import CHUNK as LEGACY_CHUNK
    chunk = int(cfg.chunk) if cfg.chunk else max(LEGACY_CHUNK, need_chunk)
    ms = MicroSplit(model, threshold=cfg.threshold)  # asserts derived margins

    log(f"run '{cfg.name}': threads {cfg.threads}, seed {cfg.seed}")
    log(f"arch: dim {model.dim} width {model.width} "
        f"dilations {model.dilations}")
    log(f"receptive field {rf} -> safe {safe} (half {(rf - 1) // 2}), "
        f"assert chunk {chunk} >= 8*safe {need_chunk}, "
        f"inf window {ms.inf_win} (min {ms.min_inf_win}), "
        f"overlap {ms.overlap} (>= 2*safe {2 * safe})")
    assert chunk >= need_chunk

    train_spec = load_spec(cfg.train)
    dev_spec = load_spec(cfg.dev)
    corpus = TrainCorpus(train_spec, rf, chunk=chunk, edge_frac=cfg.edge_frac)
    dev_raw = [load_entry_raw(e) for e in dev_spec]
    log(f"train corpus: {len(corpus.enc)} entries, {corpus.total_bytes:,} "
        f"bytes, {sum(len(b) for b in corpus.bb):,} candidates; "
        f"dev: {len(dev_raw)} entries; edge_frac {cfg.edge_frac}")

    nparams = sum(p.numel() for p in model.parameters())
    log(f"params: {nparams:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    # EXACT total steps: the scheduler is stepped exactly once per training
    # step and never anywhere else (v2 passed epochs*steps + 1 and silently
    # left the last schedule step unexecuted).
    total_steps = int(cfg.steps)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=total_steps)
    assert total_steps >= 1 and cfg.epochs >= 1

    steps_per_epoch = [total_steps // cfg.epochs + (1 if i < total_steps % cfg.epochs else 0)
                       for i in range(cfg.epochs)]
    assert sum(steps_per_epoch) == total_steps

    best = {"mean_f1": -1.0, "epoch": -1, "state": None}
    lossf_mean = torch.nn.BCEWithLogitsLoss()  # one mean over the batch = natural ratio
    metrics: list[dict] = []
    done = 0
    for ep, n_steps in enumerate(steps_per_epoch):
        model.train()
        tot, nb, t0, t_ep = 0.0, 0, time.perf_counter(), 0
        for _ in range(n_steps):
            xs, blocals, ys = corpus.batch(rng, cfg.batch)
            sizes = [len(l) for l in blocals]
            n_cand = sum(sizes)
            opt.zero_grad(set_to_none=True)
            if n_cand:
                x = torch.from_numpy(xs.astype(np.int64))
                logits = model(x)
                flat_b = np.repeat(np.arange(cfg.batch, dtype=np.int64), sizes)
                flat_p = np.concatenate(blocals) if n_cand else np.zeros(0, np.int64)
                sel = logits[torch.from_numpy(flat_b), torch.from_numpy(flat_p)]
                y = torch.from_numpy(np.concatenate(ys).astype(np.float32))
                loss = lossf_mean(sel, y)
                loss.backward()
                opt.step()
                tot += float(loss.item())
                nb += 1
            sched.step()  # exactly once per step, whatever the batch had
            done += 1
            t_ep = time.perf_counter() - t0
            if done % cfg.log_every == 0 or done == total_steps:
                log(f"  step {done}/{total_steps}: loss {tot / max(1, nb):.4f} "
                    f"({t_ep:.0f}s)")
        assert sched.last_epoch == done, "scheduler must consume steps exactly"
        # dev eval on the true inference path
        model.eval()
        res = evaluate_dev(ms, dev_raw, threshold=cfg.threshold,
                           batch_windows=cfg.batch_windows)
        per = " ".join(f"{k} {v['f1']:.4f}" for k, v in res["per_entry"].items())
        log(f"epoch {ep + 1}/{cfg.epochs}: loss {tot / max(1, nb):.4f} | "
            f"dev mean F1 {res['mean_f1']:.5f} (mean nonpara "
            f"{res['mean_f1_nonpara']:.5f}) | {per}")
        metrics.append({"epoch": ep, "steps_done": done,
                        "train_loss": tot / max(1, nb),
                        **{k: v for k, v in res.items()}})
        if res["mean_f1"] > best["mean_f1"]:
            best = {"mean_f1": res["mean_f1"], "epoch": ep,
                    # deep-copied snapshot, independent of the live model
                    "state": {k: v.detach().clone() for k, v in
                              model.state_dict().items()}}
            save_checkpoint(model, run_dir / "best.pt",
                            threshold=cfg.threshold, state_dict=best["state"],
                            dev_mean_f1=res["mean_f1"], epoch=ep,
                            dev_metrics={"per_entry": res["per_entry"],
                                         "mean_f1": res["mean_f1"]})
            log(f"  saved best.pt (dev mean F1 {res['mean_f1']:.5f})")
    assert done == total_steps, "training must run exactly cfg.steps steps"

    # dev probabilities of the best model through the true inference path
    ms_best = MicroSplit.load(run_dir / "best.pt")  # exercises the fixed load
    assert ms_best.receptive_field == rf
    dump = {}
    for raw in dev_raw:
        cand, probs = ms_best.predict_proba(raw["text"],
                                            batch_windows=cfg.batch_windows)
        dump[raw["name"]] = {
            "cand": cand,
            "probs": [float(q) for q in probs],
            "gold": sorted(raw["gold"]),
            "para": sorted(raw["para"]),
        }
    (run_dir / "dev_probs.json").write_text(
        json.dumps(dump, ensure_ascii=False), encoding="utf-8")

    config_out = {
        "name": cfg.name, "steps": cfg.steps, "epochs": cfg.epochs,
        "batch": cfg.batch, "lr": cfg.lr, "weight_decay": cfg.weight_decay,
        "seed": cfg.seed, "threads": cfg.threads, "arch": cfg.arch,
        "chunk": chunk, "edge_frac": cfg.edge_frac, "threshold": cfg.threshold,
        "batch_windows": cfg.batch_windows, "log_every": cfg.log_every,
        "train": [{k: str(v) for k, v in e.items()} for e in train_spec],
        "dev": [{k: str(v) for k, v in e.items()} for e in dev_spec],
        "margins": {"receptive_field": rf, "safe": safe,
                    "overlap": ms.overlap, "min_inf_win": ms.min_inf_win,
                    "min_chunk": need_chunk},
        "best": {"mean_f1": best["mean_f1"], "epoch": best["epoch"]},
    }
    (run_dir / "config.json").write_text(
        json.dumps(config_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"done: best dev mean F1 {best['mean_f1']:.5f} "
        f"(epoch {best['epoch'] + 1}); artifacts in {run_dir}")
    return run_dir
