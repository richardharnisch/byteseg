# Q17 GPU bench: prepared inputs staged to the desktop (one dpush)

Everything `scripts/desktop/bench_gpu.sh` needs besides the repo tree,
the clone's venvs and the HF models.  Prepared on codeserver
(2026-12-08, run Q17b; verified unchanged by Q17c), all from dev/web
text only.

## Contents (16 MB total, well under the 50 MB cap)

| path | what | size |
|---|---|---|
| `parity/texts/<name>.txt` | 6 parity slices: latin_en, cyrillic_ru, devanagari_hi, hangul_ko (200,000 chars of the web dev corpus each) + cjk_ja, cjk_zh (the UD v2.13 Japanese-GSD / Chinese-GSDSimp DEV splits, 20,148 / 20,022 chars - the project has no CJK web corpus and train splits are off-limits) | 1.6 MB |
| `parity/refs/<name>.npy` | float32 per-character CPU teacher references: wtpsplit SaT sat-3l-sm, ONNX CPU EP (the exact distill0 targets pipeline: stride 256, block 512), fp16 export | 3.4 MB |
| `parity/meta.json` | provenance: source paths, sha256 per text, engine versions, boundary counts; the teacher outer batch used per slice (64/16 - numerically identical, verified bitwise on latin_en) | 2.3 kB |
| `bench_text.txt` | the FIXED throughput text: 300,000 chars of `data/distill_pilot/corpus/en/dev.txt` (sha256 b993b06373679a02..., every teacher variant runs on the identical bytes) | 302 kB |
| `student_blocks/bench.npz` | bench training blocks: 4096 x 512 real XLM-R token ids of the same bench text (tiled x30; int32), random uint8 targets (seed 0 - values do not affect speed), zero view/source | 10.5 MB |
| `student_blocks/manifest.json` | the manifest train_student.py reads (langs ["bench"], block_tokens 512, chars_per_token 4.172) | 551 B |

The parity references are the fp16 wtpsplit CPU teacher, computed on
codeserver - they do NOT depend on the fp16->fp32 converter and are
unchanged by the Q17c converter fix (the converted model is produced
on the desktop in bench step 1 and compared against these refs).

## Staging and running (desktop, idle; total at most 20 minutes)

    # 1) the code tree (this working tree's src/ and scripts/):
    dpush /home/richard/sat-cascade/src       /home/richard/q17c/src
    dpush /home/richard/sat-cascade/scripts    /home/richard/q17c/scripts
    # 2) the prepared inputs - ONE dpush, ~16 MB:
    dpush /home/richard/sat-cascade/results/gpu /home/richard/q17c/gpu_inputs
    # 3) run the bench (creates the dir; writes exactly two files,
    #    bench_gpu.json + bench_gpu.log):
    bash /home/richard/q17c/scripts/desktop/bench_gpu.sh \
        /home/richard/q17c/bench_results
    # optional mechanics test first (tiny inputs; smoke numbers are
    # NOT measurements):
    bash /home/richard/q17c/scripts/desktop/bench_gpu.sh \
        /home/richard/q17c/bench_smoke --smoke

Refuses to start unless the machine is idle: more than 1.5 GB of RAM
in use, or the GPU already holding > 500 MiB, or a tmux session other
than the one the bench runs in, each refuse (Q17B_FORCE=1 overrides -
NOT recommended).  Every measured variant is deadline-guarded against
the 20-minute cap; skipped variants are recorded in the JSON.

Output: exactly two files in the results dir - `bench_gpu.json`
(environment + parity + teacher throughput fp16-vs-fp32 + student
steps/s + per-phase peak host RSS / GPU memory / GPU util +
wall-time estimates) and `bench_gpu.log` (progress + the MON monitor
series appended at the end).

Defaults: inputs at `<tree>/gpu_inputs` (override with `--inputs` or
Q17B_INPUTS); venvs from the read-only clone
`/home/richard/sat-cascade-src` (`.venv` = torch 2.7.1+cu126 + onnx;
the Q15 ortgpu probe venv = onnxruntime-gpu 1.26.0 + pip CUDA 12
libs; override with Q17B_TORCH_PY / Q17B_ORTGPU_PY).  The fp32
conversion (~2 GB under `~/.cache/microsplit-fp32`) happens once in
step 1 and is cached across runs; sat-12l-sm's model_optimized.onnx
(~556 MB) downloads from HF on first run.
