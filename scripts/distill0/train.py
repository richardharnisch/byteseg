#!/usr/bin/env python
"""Train sat-1l-sm on clean/corrupted views with soft teacher targets.

Recipe (task spec): initialize from sat-1l-sm PyTorch weights (wtpsplit's
registered model classes); train the newline head (logit index 0) with
BCE on SOFT targets at every token; freeze the input embedding matrix and
train the rest; blocks of 256 tokens fed as [CLS]+tokens+[SEP], batch 32,
AdamW lr 3e-5 (torch default weight_decay 0.01), linear warm-up 100 steps
then linear decay to 0, one pass over the blocks, seed 0.

Arms: A1 corrupted blocks carry mapped CLEAN-view targets; A2 (control)
carries teacher probabilities computed on the corrupted view itself. The
block sets, order and schedule are IDENTICAL (same permutation seed);
only the corrupted-block targets differ.

Checkpoint selection: every --eval-every steps (and at step 0 and the
final step) evaluate on held-out web dev text (first DEV_EVAL_CHARS chars
per language and view): mean of clean and noisy dev F1 at threshold 0.25
against teacher clean-view dev boundaries (the same gold for both arms).
The best checkpoint is kept in best.pt; last.pt enables resume.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

c.set_thread_env(10)

from microsplit import distill0 as d0  # noqa: E402


def build_batch(blocks, i0, batch, device="cpu"):
    import torch
    sl = blocks["ids"][i0:i0 + batch]
    n, L = sl.shape
    ids = np.empty((n, L + 2), dtype=np.int64)
    ids[:, 0] = 0            # CLS (xlm-roberta-base)
    ids[:, 1:-1] = sl
    ids[:, -1] = 2           # SEP
    att = np.ones((n, L + 2), dtype=np.float32)
    tgt = d0.dequantize_u8(blocks["targets"][i0:i0 + batch])
    to = (lambda t: t) if device == "cpu" else (lambda t: t.to(device))
    return (to(torch.from_numpy(ids)), to(torch.from_numpy(att)),
            to(torch.from_numpy(tgt)))


def lr_lambda_factory(warmup: int, total: int):
    def lam(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))
    return lam


def load_dev(data_root, langs, eval_chars):
    corpus = data_root / "corpus"
    tdir = data_root / "targets"
    devs = {}
    for lang in langs:
        gold = c.json.loads(
            (tdir / lang / "dev_gold.json").read_text(encoding="utf-8"))
        devs[lang] = {
            "clean_text": (corpus / lang / "dev.txt").read_text(
                encoding="utf-8"),
            "corr_text": (tdir / lang / "corr_dev_text.txt").read_text(
                encoding="utf-8"),
            "gold_clean": gold["gold_clean"],
            "gold_corr": gold["gold_corr"],
        }
    return devs


def dev_macro(model, devs, eval_chars):
    per_lang = {}
    for lang, dev in devs.items():
        per_lang[lang] = d0.dev_f1(model, dev, chars=eval_chars)
    macro_clean = float(np.mean([v["clean"] for v in per_lang.values()]))
    macro_noisy = float(np.mean([v["noisy"] for v in per_lang.values()]))
    return {
        "macro_clean": macro_clean, "macro_noisy": macro_noisy,
        "criterion": 0.5 * (macro_clean + macro_noisy),
        "per_lang": per_lang,
    }


def resolve_device(spec: str) -> str:
    """Map {cpu, cuda, auto} to a concrete torch device string. Training is
    fp32 on every device (no autocast, no half precision)."""
    import torch
    if spec == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if spec == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "--device cuda: torch.cuda.is_available() is False")
    return spec


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A1", "A2"], required=True)
    ap.add_argument("--data-root", type=Path, default=c.DATA_ROOT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--langs", nargs="+", default=d0.LANGS)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu",
                    help="torch device for training and dev evaluation "
                         "(fp32 either way; default cpu)")
    ap.add_argument("--batch", type=int, default=d0.TRAIN_BATCH)
    ap.add_argument("--lr", type=float, default=d0.LR)
    ap.add_argument("--warmup", type=int, default=d0.WARMUP_STEPS)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--dev-chars", type=int, default=d0.DEV_EVAL_CHARS)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="smoke runs only: cap the number of steps")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    c.set_thread_env(args.threads)
    out = args.out or (c.RESULTS / args.arm)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    if device == "cuda":
        print(f"device cuda: {torch.cuda.get_device_name(0)} "
              f"(torch {torch.__version__})", flush=True)
    else:
        print(f"device {device} (torch {torch.__version__})", flush=True)
    torch.manual_seed(d0.SEED)
    rng_perm = np.random.default_rng(d0.SEED)

    # ------------------------------------------------------------- blocks --
    bdir = args.data_root / "blocks"
    all_blocks = []
    for lang in args.langs:
        with np.load(bdir / f"{lang}.npz") as z:
            ids_c, tgt_c = z["clean_ids"], z["clean_targets"]
            ids_v = z["corr_ids"]
            tgt_v = (z["a2_corr_targets"] if args.arm == "A2"
                     else z["corr_targets"])
        for ids, tgt, view in ((ids_c, tgt_c, "clean"),
                               (ids_v, tgt_v, "corr")):
            all_blocks.append((ids, tgt, lang, view))
    n_total = sum(len(i) for i, _, _, _ in all_blocks)
    perm = rng_perm.permutation(n_total)
    # flat block list in permuted order
    flat_ids = np.concatenate([b[0] for b in all_blocks])
    flat_tgt = np.concatenate([b[1] for b in all_blocks])
    blocks = {"ids": flat_ids[perm], "targets": flat_tgt[perm]}
    n_steps = len(perm) // args.batch
    if args.max_steps:
        n_steps = min(n_steps, args.max_steps)
    print(f"arm {args.arm}: {n_total} blocks -> {n_steps} steps "
          f"(batch {args.batch})", flush=True)

    # ------------------------------------------------------- model / optim --
    model = d0.load_student_torch().to(device)
    n_frozen = d0.freeze_input_embeddings(model)
    n_trainable = sum(p.numel() for p in model.parameters()
                     if p.requires_grad)
    print(f"frozen input embedding params: {n_frozen:,}; "
          f"trainable: {n_trainable:,}", flush=True)
    model.train()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(args.warmup, n_steps))
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    devs = load_dev(args.data_root, args.langs, args.dev_chars)

    state_path = out / "last.pt"
    start_step = 0
    best = {"score": -1.0, "step": -1}
    if (out / "best.json").exists():
        best = c.json.loads((out / "best.json").read_text(encoding="utf-8"))
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["torch_rng"])
        start_step = st["step"]
        print(f"resuming from step {start_step}", flush=True)
    model.train()

    (out / "train.pid").write_text(str(__import__("os").getpid()))
    scores_path = out / "dev_scores.jsonl"

    def evaluate(step: int):
        nonlocal best
        model.eval()
        res = dev_macro(model, devs, args.dev_chars)
        model.train()
        rec = {"step": step, **{k: v for k, v in res.items()
                                if k != "per_lang"},
               "per_lang": res["per_lang"]}
        c.append_jsonl(scores_path, rec)
        print(f"dev @ step {step}: clean {res['macro_clean']:.4f} "
              f"noisy {res['macro_noisy']:.4f} "
              f"criterion {res['criterion']:.4f}", flush=True)
        if res["criterion"] > best["score"]:
            best = {"score": res["criterion"], "step": step,
                    "macro_clean": res["macro_clean"],
                    "macro_noisy": res["macro_noisy"]}
            tmp_best = out / "best.pt.tmp"
            torch.save({"model": model.state_dict(), "step": step},
                       str(tmp_best))
            tmp_best.replace(out / "best.pt")
            c.dump_json_atomic(out / "best.json", best)
            print(f"  new best (criterion {best['score']:.4f})", flush=True)
        return res

    def save_state(step: int):
        torch.save({
            "model": model.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "step": step,
            "torch_rng": torch.get_rng_state(),
        }, str(state_path.with_suffix(".pt.tmp")))
        state_path.with_suffix(".pt.tmp").replace(state_path)

    # step 0 (before any update) for the record
    if start_step == 0 and not scores_path.exists():
        evaluate(0)

    t_train = 0.0
    t_dev = 0.0
    t0 = time.perf_counter()
    losses = []
    for step in range(start_step, n_steps):
        i0 = step * args.batch
        ids, att, tgt = build_batch(blocks, i0, args.batch, device=device)
        t_s = time.perf_counter()
        logits = model(input_ids=ids, attention_mask=att).logits
        loss = bce(logits[:, 1:-1, 0], tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        dt = time.perf_counter() - t_s
        t_train += dt
        losses.append(float(loss))
        if (step + 1) % 20 == 0 or step == n_steps - 1:
            done = step + 1 - start_step
            rate = (time.perf_counter() - t0) / done
            eta = rate * (n_steps - step - 1)
            print(f"step {step + 1}/{n_steps} loss "
                  f"{np.mean(losses[-20:]):.4f} lr "
                  f"{sched.get_last_lr()[0]:.2e} {dt:.2f}s/step ETA "
                  f"{eta / 60:.1f}m", flush=True)
        if (step + 1) % args.eval_every == 0 or step == n_steps - 1:
            t_d = time.perf_counter()
            evaluate(step + 1)
            t_dev += time.perf_counter() - t_d
            save_state(step + 1)
            t0 = time.perf_counter()  # ETA excludes dev evals
        if (step + 1) % 50 == 0 and (step + 1) % args.eval_every != 0 \
                and step != n_steps - 1:
            save_state(step + 1)

    summary = {
        "arm": args.arm, "steps": n_steps, "blocks": int(n_total),
        "train_s": t_train, "dev_s": t_dev,
        "s_per_step": t_train / max(1, n_steps - start_step),
        "best": best, "frozen_params": n_frozen,
        "trainable_params": n_trainable,
        "langs": args.langs, "batch": args.batch, "lr": args.lr,
        "warmup": args.warmup, "seed": d0.SEED,
        "max_steps_cap": args.max_steps, "device": device,
    }
    c.dump_json_atomic(out / "train_summary.json", summary)
    print(f"done: {summary['s_per_step']:.2f}s/step, best step "
          f"{best['step']} criterion {best['score']:.4f}", flush=True)
    (out / "train.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
