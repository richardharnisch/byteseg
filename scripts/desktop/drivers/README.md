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
