"""Train NLTK Punkt sentence models per treebank on the treebank's train split.

Same recipe as scripts/run_eval.py run_punkt: PunktTrainer().train(train_text,
finalize=True, verbose=False); pickles stored under
results/baselines/punkt_models/<Treebank>.pkl.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktTrainer  # noqa: E402


def main():
    out_dir = common.OUT / "punkt_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    for tb in common.TREEBANKS:
        out_p = out_dir / f"{tb}.pkl"
        d = common.DATA / tb / "train"
        if not (d / "text.txt").exists():
            print(f"{tb}: NO train split (test-only treebank, e.g. PUD) - skip")
            continue
        if out_p.exists():
            print(f"{tb}: exists, skip")
            continue
        text = (d / "text.txt").read_text(encoding="utf-8")
        t0 = time.time()
        trainer = PunktTrainer()
        trainer.train(text, finalize=True, verbose=False)
        params = trainer.get_params()
        tok = PunktSentenceTokenizer(params)
        dt = time.time() - t0
        with open(out_p, "wb") as f:
            pickle.dump(tok, f)
        print(f"{tb}: fit in {dt:.1f}s ({len(text):,} train chars) -> {out_p.name}", flush=True)


if __name__ == "__main__":
    main()
