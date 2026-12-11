# Desktop drivers as run (9 December 2026)

Exact copies of the shell drivers that ran on the desktop GPU (WSL2,
`/home/richard/*.sh`) for Phase 1 (leg 2, the D36 variants, the fast G1
compare) and Phase 2 (81-language teacher labels and the final students).
Copied on 9 Dec 2026 at about 21:40 UTC, sha256 identical to the desktop
files. They use the desktop's absolute paths (`/home/richard/sat-cascade-src`
clone, `/home/richard/sat-cascade-hash` worktree) and are kept as the
record of what ran; `docs/STATUS.md` names which driver produced which
result.

| script | role |
|---|---|
| `p2_setup.sh`, `p2_fixcuts.sh`, `p2_switch.sh` | Phase-2 cut setup (81 languages, 20M chars each) |
| `p2_label.sh`, `p2_label_t.sh` | Phase-2 teacher labelling (one done marker per language unit) |
| `p2_train.sh`, `p2_train2.sh` | final student training (`p2_train2.sh <preset> <teacher> <seed>...`; presets 4x, w120, hash, hash2) |
| `seq_p2.sh` | labels -> variant from `p2_variant.txt` -> seeds 0 1 2 -> D35 threshold |
| `seq_after_leg2.sh`, `leg2_launch.sh` | Phase-1 leg 2 (sat-12l-sm teacher) sequence |
| `hash_train*.sh`, `hash2_train.sh`, `w120_train.sh` | Phase-1 variant students (D34 (c), D36) |
| `g1_fast.sh`, `diag_thr.sh`, `par_eval_desk.sh` | dev G1 compare, threshold diagnostic, desktop dev evaluation |
| `mem_watchdog.sh`, `p1_markers_invalidate.sh` | desktop memory guard; marker reset after the Czech glob fix |
| `abl_train.sh`, `deploy_abl.sh` | D40/D41 ablations and seed replicates on the 20 Phase-1 languages (worktree `/home/richard/sat-cascade-abl`; deployed from codeserver by `deploy_abl.sh`), plus byte-4x-t12l at its D35-rule threshold |
| `deploy_p5.sh`, `desk_p5_ff.sh` | D45: bring the desktop clone to a commit (bundle; untracked files the merge would overwrite are moved aside, not deleted) and push the dev index; run on codeserver |
| `p5_train.sh`, `p5_train2.sh` | D45 81-language runs with the dev index (`--web-decontam-index`): base48k, clean48k (clean 0.75 / lower 0.25, 48,000 steps, snapshots), clean12k (clean views only, 12,000 steps); `p5_train2.sh` adds clean12k and exports best.pt |
| `p5_queue.sh` | D45: one trainer at a time on the desktop (two filled its swap); written for the owner-waived night of 11-12 Dec, no window check |
| `p5_snap_watch2.sh`, `p5_summ.py` | codeserver: pull each snapshot or best.pt when stable, export, sweep on devsets2, summarize against the tools (dev only) |
| `p5_train3.sh`, `p5_queue2.sh` | D47: clean48k / deep48k (11 x 76 with the table) per seed, corpus cache shared per seed; queue runs one trainer at a time (night waiver 11-12 Dec, no window check) |
| `p5_train4.sh`, `p5_queue3.sh` | D48: adds cleanonly48k (clean48k recipe with `--view-filter clean` on the shared cache); queue runs one trainer at a time (night waiver 11-12 Dec, no window check) |
| `p5_d47_chain.sh`, `p5_d48_chain.sh` | codeserver: routed dev gate (`punct_gate.sh`) on each candidate's best.pt once swept, then `punct_decide.py pilot` (D47 over two, D48 over three candidates) |
| `p5_snap_watch3.sh`, `p5_seed_chain.sh` | codeserver, after D48: pull/export/sweep the winner's seeds 1 and 2, gate seeds 0-2 as `results/punct/final_models/final-<var>-s<seed>` (routed with the current student of the same seed), then `punct_decide.py pretest` -> `results/punct/final_config.json` (reviewed and committed by the lead before any test run) |
