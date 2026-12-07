# distill0 smoke run (2026-11-26/27)

Whole pipeline end to end on tiny data (en/ru/ko, 200k train + 40k dev
chars per language, 20 training steps per arm). Every phase ran;
the laptop suspended overnight mid-run and the marker-based resume
completed the remaining phases after wake-up, as designed.

## Validation results

| check | result |
|---|---|
| fetch (FineWeb `sample-10BT` + FineWeb-2 `rus_Cyrl`, `kor_Hang`, streamed) | ok; revisions recorded (fineweb `9bb295ddab0e05d785b879661af7260fed5140fc`, fineweb-2 `af9c13333eb981300149d5ca60a8e9d659b276b9`); decontam dropped 0 docs on smoke data |
| assemble | train/dev streams, no newlines, doc ids recorded |
| teacher sat-3l-sm ONNX (predict_proba, stride 256, block 512) | ok; uint8 targets, corrupted view + index maps, dev gold at 0.25 |
| corruption/mapping vs v219 | unit tests pass (22) incl. Turkish-IMST and Korean-Kaist first-paragraph equality with the v219 `nopunct_all_lower` variant |
| blocks | 753 blocks (270 clean + 483 corr), per-token targets at span ends |
| training | frozen input embeddings 192,001,536 params; trainable 7,485,697; dev eval works (step 0: clean 0.9086 / noisy 0.5239 web-dev F1 vs teacher pseudo-gold) |
| ONNX export of fine-tuned student | parity max abs P(onnx)-P(torch) = **5.95e-05** on German-GSD__clean |
| **eval harness vs published numbers** | A0 = sat-1l-sm unchanged, bench cut, stride 256: macro nonpara F1 clean **97.59**, nopunct_all_lower **53.41** — exactly results/speed/tables.md (sat-1l-sm onnx s256b32: 97.59 / 53.41) |

## Measured rates (10 threads, sat-cascade laptop, AMD Ryzen 5 PRO 7540U)

| phase | measurement | rate |
|---|---|---:|
| fetch | 240k chars/lang | ~8-13 s/lang (row-group streaming) |
| teacher sat-3l-sm ONNX, clean | 843k chars (en/ru/ko) | en 8.7k, ru 7.8k, ko 3.7k chars/s (token-rate bound; ko 0.578 tokens/char) |
| blocks | 3 langs | 1-7 s/lang |
| training step (32 x [CLS]+256+[SEP]) | smoke | 4.4-4.8 s/step during smoke (machine contended by another session); 1.78 s/step on the idle machine (forward 0.40 s + backward + AdamW); 3.6 s/step with a parallel gzip burst |
| dev eval (torch student) | 400k chars/checkpoint | ~25-30 s |
| eval bench cut (sat-1l-sm onnx s256) | 20 slices | ~35 s per arm (~11k chars/s) |

## Full-run estimate (10 languages, 5M+0.5M chars each)

Scale-up: ~55M teacher chars (clean), ~46M (corrupted, arm A2), ~14.5M
training tokens -> ~1770 steps, ~9 dev checkpoints per arm, 12 eval runs
(3 arms x 2 cuts x 2 strides) + oracle diagnostics + bootstrap analysis.

| phase | idle machine | contended |
|---|---:|---:|
| fetch + decontam + assemble | ~10 min | ~15 min |
| teacher clean (A1 targets) | ~2.0 h | ~2.5 h |
| blocks | ~5 min | ~5 min |
| train A1 (+dev evals) | ~1.3 h | ~2.7 h |
| teacher corr (A2 targets) | ~1.7 h | ~2.2 h |
| blocks A2 | ~3 min | ~3 min |
| train A2 (+dev evals) | ~1.3 h | ~2.7 h |
| export + evals (12 runs) | ~1.7 h | ~2 h |
| analyze (bootstraps) | ~10 min | ~15 min |
| **total** | **~8 h** | **~11-12 h** |

The run is a single sequential background job (one heavy CPU job, 10
threads), resumable at every phase boundary and inside training; the
laptop may suspend during the run.

## Commands

    bash scripts/distill0/run_smoke.sh            # smoke (this report)
    bash scripts/distill0/run_full.sh             # full experiment (background)

Artifacts: data/distill_pilot/smoke/ (corpus, targets, blocks),
results/distill0/smoke/ (A1/, A2/, eval/, state/, SMOKE_LOG.txt).
