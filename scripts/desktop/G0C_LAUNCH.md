# G0c launch on the desktop (gate G0c, decisive experiment)

Everything on the desktop side is set up; the lead starts the run with the
command below. Do NOT start it from a setup session.

## What is in place (Q15 setup, 2026-12-08)

- Clone `/home/richard/sat-cascade-src` = `main` (`bfe20bb`) **plus the
  uncommitted Q15 working-tree changes** (`scripts/distill0/train.py` with
  `--device`, `run_full.sh` with `D0_DEVICE`, `run_smoke.sh` with output
  overrides, `tests/test_distill0.py`, `scripts/desktop/`). Do not `git
  pull` on the desktop while the run is active; after Q15 is committed and
  reviewed, `git -C ~/sat-cascade-src stash` clears the working-tree diff
  without changing any file content.
- Environments (uv, Python 3.12.9): `.venv` = requirements/main.txt with
  **torch 2.7.1+cu126** (codeserver: 2.7.1+cpu), transformers 4.51.3,
  wtpsplit 2.2.2, onnxruntime 1.32.0; `scripts/distill0/.venv_data` =
  requirements/distill0_data.txt. GPU check passed: CUDA available,
  GTX 1660 SUPER (compute 7.5), fp32 matmul rel err 3.6e-07.
- Models in `~/.cache/huggingface`: sat-1l-sm `00a78343`,
  sat-3l-sm `137da054` (pinned snapshots, sha256 identical to codeserver),
  xlm-roberta-base tokenizer files; `refs/main` written for all three
  (Hub main == pin), so `HF_HUB_OFFLINE=1` works.
- Data: everything the remaining G0c phases read is present and sha256-
  verified against codeserver: `data/distill_pilot/corpus`,
  `targets/{en,de,fr}` incl. the gitignored `corr_train_map.npz` (staged,
  hashes agree), `data/v219` dev splits of the ten benchmark treebanks,
  `results/speed/bench_text.json`, `results/distill0/state/` (markers
  `prep_decontam`, `fetch`, `assemble` done -> skipped) and `logs/`.
  `targets/es` is intentionally absent: no `done_clean.json`, so
  `teacher_clean` recomputes it. No test split was staged.
- Teacher: sat-3l-sm runs through ONNX Runtime on the CPU (as on
  codeserver); no `--device` flag exists for `teacher.py`. A CUDA
  execution provider probe (onnxruntime-gpu 1.26.0, pip-only CUDA 12
  libraries) is documented at the bottom; G0c uses the CPU teacher.

## Launch

Check the machine is idle first: `uptime`, `w -h`, `nvidia-smi` (0% GPU
util). Then on the desktop (inside WSL; `ssh desktop` lands in PowerShell,
so use the helper), from `~/sat-cascade-src`:

    tmux new-session -d -s g0c -c /home/richard/sat-cascade-src \
      'D0_THREADS=12 D0_DEVICE=cuda bash scripts/distill0/run_full.sh \
       > results/distill0/driver_desktop.log 2>&1; \
       echo "G0C EXIT: $?" >> results/distill0/driver_desktop.log'

Or from codeserver, one command (writes a launch script on the desktop,
then runs it in tmux; the exit code lands in the log when it ends):

    printf 'cat > /tmp/launch_g0c.sh <<"EOS"\ncd /home/richard/sat-cascade-src\nD0_THREADS=12 D0_DEVICE=cuda bash scripts/distill0/run_full.sh > results/distill0/driver_desktop.log 2>&1\necho "G0C EXIT: $?" >> results/distill0/driver_desktop.log\nEOS\ntmux new-session -d -s g0c "bash /tmp/launch_g0c.sh"\n' | dsh

- PID file: `results/distill0/driver.pid` (written by the driver itself,
  removed at the end). Log: `results/distill0/driver_desktop.log` (phase
  transitions) and `results/distill0/logs/<phase>.log` (per phase).
- `D0_THREADS=12`: all 12 hardware threads of the i5-12400 (the desktop is
  dedicated to this run; codeserver used 4 of 4 busy cores). The teacher
  probe confirmed 12 intra-op threads beats 6 (15.7k vs 12.6k chars/s).
- `D0_DEVICE=cuda`: training phases (train_A1, train_A2) run on the GPU in
  fp32 with unchanged hyperparameters; every other phase is unchanged
  (default remains `cpu`, so codeserver behaviour is identical).
- Interrupted runs resume: re-run the same command; done phases are
  skipped via `results/distill0/state/*.done`, training resumes from
  `last.pt`, the teacher per language.

## Progress

    tail -f results/distill0/driver_desktop.log    # phase start/done lines
    cat results/distill0/driver.pid && kill -0 $(cat results/distill0/driver.pid) && echo running
    ls results/distill0/state/                     # done markers so far
    tail -f results/distill0/logs/teacher_clean.log   # current phase log
    tail -n 20 results/distill0/logs/train_A1.log     # training progress
    nvidia-smi                                     # GPU busy during train_A1/train_A2

Expected phase order and rough durations (GPU smoke on this machine,
12 threads: teacher_clean 86 s, teacher_corr 59 s, train per arm 23 s for
20 steps at 0.01 s/step + dev evals, export 13 s, eval 31 s; monitor
peaks 6,258 MiB host RSS, 2,474 MiB GPU delta). Scaling to the full 10
languages:

| phase | estimate |
|---|---:|
| teacher_clean (es only, en/de/fr done) | ~6 min |
| blocks + blocks_a2 | ~2 min |
| train_A1 / train_A2 (GPU, ~1,770 steps each + 8 dev evals) | ~5 min each |
| teacher_corr (10 langs, ~47M chars, CPU 12 threads at ~15.7k chars/s) | ~50 min |
| export_A1 + export_A2 | ~2 min |
| 12 eval runs + oracle (CPU) | ~1-1.5 h |
| analyze (bootstraps) | ~10 min |
| **total** | **~2.5-3 h** |

RAM: the smoke peaked at 6.3 GiB of the 7.6 GiB (+2 GiB swap). Do not run
anything else heavy on the desktop during the run. VRAM peaked 2.5 GiB
over baseline (of 6 GiB) - no fp16 anywhere, fp32 only.


## Pulling results back to codeserver

`dpull` copies a whole directory, so stage the subset on the desktop
first (this drops `last.pt` resume checkpoints, the ONNX exports and the
smoke artifacts - none of them are needed for the G0c tables):

    # on the desktop:
    mkdir -p ~/g0c_pull && rsync -a --exclude='*.pt' --exclude='*.onnx' \
        --exclude='*.tmp' --exclude='/smoke_gpu/data/' \
        ~/sat-cascade-src/results/distill0/ ~/g0c_pull/distill0/
    du -sh ~/g0c_pull/distill0/
    # on codeserver (pulls into a NEW dir; do not merge into
    # results/distill0/ before review):
    dpull /home/richard/g0c_pull/distill0 ~/sat-cascade/results/distill0_desktop

To also fetch the trained arms (best.pt ~0.8 GB each, ONNX export
~1.7 GB each - only if needed):

    # on the desktop (into the same staging tree as above):
    rsync -a ~/sat-cascade-src/results/distill0/A1/best.pt ~/g0c_pull/distill0/A1/
    rsync -a ~/sat-cascade-src/results/distill0/A2/best.pt ~/g0c_pull/distill0/A2/
    rsync -a ~/sat-cascade-src/results/distill0/A1/onnx/   ~/g0c_pull/distill0/A1/onnx/
    rsync -a ~/sat-cascade-src/results/distill0/A2/onnx/   ~/g0c_pull/distill0/A2/onnx/
    # then dpull as above

## Notes

- The smoke run on this machine (GPU, fp32) is in
  `results/distill0/smoke_gpu/` (log `smoke_gpu.log`, SMOKE_LOG.txt,
  state markers with per-phase wall times, monitor peaks).
- Teacher CPU-vs-CUDA probe: `results/distill0/ortgpu_probe/` - see the
  bottom of this file before changing the teacher.
- `D0_EVAL_TEST` stays unset: G0c is judged on the UD 2.19 dev splits
  only (decision D1, docs/STATUS.md).

## Teacher: CPU vs CUDA execution provider (measured, Q15)

`teacher.py` runs sat-3l-sm through ONNX Runtime; G0c uses the CPU
teacher (the pinned `onnxruntime==1.32.0`, no extra dependencies). Probe
on 150k chars of `corpus/es/train.txt`, teacher.py's exact computation
(`results/distill0/ortgpu_probe/`):

| session | chars/s | note |
|---|---:|---|
| CPU, intra-op 12 threads (`D0_THREADS=12`) | 15,739 | what G0c uses |
| CPU, intra-op 6 threads | 12,576 | 12 > 6: keep 12 |
| CUDAExecutionProvider, onnxruntime-gpu 1.26.0 | 25,453 | +62%, works without system packages |

The CUDA EP needs onnxruntime-gpu **1.26.0** (1.28+ is built for CUDA 13;
this machine's driver 536.67 is CUDA 12.2) with its `[cuda,cudnn]` pip
extras and `LD_LIBRARY_PATH` pointing into the venv's
`site-packages/nvidia/*/lib` (probe script shows the exact invocation).
Switching the teacher to it would save roughly 20 min of wall time in
G0c (~52M teacher chars: 55 min CPU vs 34 min CUDA) at the cost of
deviating from the pinned onnxruntime version - the lead's call, not
wired into `run_full.sh`.
