# Decision log

The project's decision log, newest first: one entry per numbered decision
(D1 to D51) with date (UTC), reason and files. New decisions go at the
top with the next number (D52).

## Current state (12 December 2026)

**Routed pair (D45 to D51, TEST_ACCESS A14).** A second student
(`p5-cleanonly48k`, the same architecture, trained on clean views only)
and the student sit behind the D46 router. The configuration was fixed on
development data (`results/punct/final_config.json`, D50) before one
logged test evaluation per seed.
- **Test rule:** holds in every seed (`results/final/compare/final-cleanonly48k__test_rule.json`).
  No faster measured system is more accurate, on clean text or without
  punctuation.
- **Clean leads** over the four tools that beat the student: anySeg
  +3.00 to +3.13, Punkt +1.63 to +1.68, spaCy senter +1.80 to +1.86,
  razdel +2.17 to +2.42. Every CI is at or above +0.83.
- **Against the released student:** clean +2.92 to +3.45; corrupted
  −0.19 to +0.77.
- **Means:** 85.15 clean and 45.08 corrupted.
- **Speed:** 111,263 chars/s on one thread and 222,436 on four, timed in
  one block with the student (112,199 and 225,165).
- The paper, README, model card (`docs/release/model_card_sections_routed.md`)
  and the release packaging (`package_model.py --routed-dir
  --card-sections`) report the pair. The title is unchanged; a proposal
  is in `OWNER_ACTION_NEEDED.md`.

**The student (A13; the paper's main system).**

A byte-level convolutional student (dilated residual blocks over UTF-8
bytes) distilled from SaT `sat-3l-sm`, with a 67 MB table of hashed byte
n-gram embeddings, trained on web text in 81 languages with three seeds;
seed 0 is released. See `README.md` and `paper/` for detail.

Test results (81 languages, one logged evaluation per seed, TEST_ACCESS
A13): student minus SaT `sat-3l-sm` fp32, macro F1, 95% CI.

| Seed | Clean | Corrupted (no punctuation, no casing) |
|---|---|---|
| s0 | -9.17 [-9.32, -9.01] | -20.58 [-20.83, -20.33] |
| s1 | -9.83 [-9.98, -9.67] | -20.41 [-20.64, -20.17] |
| s2 | -9.33 [-9.48, -9.18] | -20.85 [-21.12, -20.58] |

Seed means 82.03 clean and 44.72 corrupted, against SaT's 91.47 and
65.33. Speed (seed 0, fp32): 106,628 chars/s on 1 thread, 15.5 times the
optimized SaT (`sat-3l-sm` int8); 225,340 on 4 threads (17.9 times).
Holds (D43): without punctuation, in every seed, the student is on the
speed-accuracy Pareto frontier. The 9 faster systems are 36.89 to 45.97
points less accurate (every CI at or above 35.65); the more accurate ones
are slower: NNSplit (+5.67 to +6.86 on its 9 languages) 2.2 times,
`sat-3l-sm` int8 (+20.19 to +20.63) 15.5 times; `sat-1l-sm` int8 is
dominated (student +2.47 to +2.91, CIs +2.16 to +3.21).
Does not hold: the 10x goal at SaT's accuracy failed (SaT is 20.61 points
better without punctuation, 9.44 clean; seed means); on clean text anySeg,
Punkt, razdel and spaCy senter are faster and more accurate than the
student alone (the routed pair above repairs this); the frontier framing
came after the test results (D43); the corrupted half of the SaT
reproduction is not reproducible (D44).

## Gates

| Gate | Tested; threshold | Outcome | Result file |
|---|---|---|---|
| G0a | Reproduce SaT's numbers, 10 languages; within 0.3 macro, 90% of languages within 0.5 | Clean PASS (largest macro diff 0.05; 10/10 within 0.5). Corrupted FAIL: sacrene 61.18 vs 60.40 (+0.78), 4/10 within 0.5. Owner accepted (D44) | `results/sateval/repro/subset10_main.json` |
| G0c | Fine-tuning sat-1l-sm on corrupted views (dev, D1); PASS noisy +10, FAIL below +5 | FAIL: noisy +1.00 (bench s256), +0.46, +2.88, +2.86; clean -0.23 | `results/distill0_desktop/tables_dev.md` |
| G0b | Student speed; at least 15x int8 sat-3l-sm | PASS only for bytes: pilot 412,678 / 977,549 vs 7,303 / 14,946 chars/s (56x / 65x); best subword 19,002 | `results/speed2/timing/summary.json` |
| G1 | Phase-1 student on dev (D17); clean CI lower bound above -0.5 vs sat-3l-sm | FAIL, all five students; best hash -4.18 [-4.48, -3.93] (D32, D34) | `results/phase1/g1/`, `decision.json` |
| Tools gate | Beat every fast tool on clean dev, lower bound above 0 (D34) | Not met: hash beats 9 of 10; anySeg +0.26 [-1.86, +2.64]; owner chose option A (D38) | `results/phase1/tools_gate/` |
| Option A | Clearly beat Punkt on clean (D38) | 20-language student +3.64 [+3.19, +4.11] dev; final student test -0.97 [-1.20, -0.73]; reframed (D43) | `tools_gate/p2-hash-t3l-s0-dev20__tools_gate.md` |
| D45 pre-test | Routed pair on dev: every seed CI low > 0 against every faster tool, mean lead >= +1.0, sacrene >= -0.2 | PASS: anySeg +1.29, Punkt +1.43, senter +1.72, razdel +6.59 (means) | `results/punct/final_config.json` |
| D45 test | Routed pair on test: no faster system more accurate, every seed, clean and corrupted | PASS in every seed; lowest clean CI bound +0.83 (razdel) | `results/final/compare/final-cleanonly48k__test_rule.json` |

## Decisions

### D51 (12 Dec, 01:02): the test rule holds; the paper reports the routed pair
- **A14** (one logged test evaluation per seed; 11 Dec 23:59:49 to 12 Dec
  00:53:08 UTC): every seed completed its main cells, SEPP, tweets, pairs,
  compare files and tools gate.
- **D45 test rule** (`scripts/final_eval/routed_test_rule.py` →
  `results/final/compare/final-cleanonly48k__test_rule.json`): PASS in
  every seed, on clean and on corrupted text. Every CI lower bound against
  a faster tool is also above 0. Clean, routed minus tool, seeds 0/1/2:

  | Tool | Seed 0 | Seed 1 | Seed 2 | Lowest CI bound |
  |---|---|---|---|---|
  | anySeg | +3.10 | +3.00 | +3.13 | +2.31 |
  | Punkt | +1.67 | +1.63 | +1.68 | +1.42 |
  | spaCy senter | +1.80 | +1.86 | +1.85 | +1.46 |
  | razdel (1 language) | +2.33 | +2.17 | +2.42 | +0.83 |

  - The other five faster tools trail by at least 13 points.
  - Corrupted: every faster tool trails by at least 35.89 (CI ≥ +34.79).
- **Against the current student of the same seed:**
  - Clean: +2.92, +3.45, +3.00 (CI ≥ +2.79).
  - Corrupted: +0.50, −0.19 [−0.20, −0.18], +0.77. Seed 1 is
    significantly but slightly below the student. The paper states this
    (D50 addendum: the student is a component, not part of the frontier
    set).
- **Against SaT:** means of 85.15 clean and 45.08 corrupted, −6.32 and
  −20.25 against sat-3l-sm (the student: 82.03 and 44.72).
  - `sat-1l-sm` int8 (5.6 times slower): the pair leads on both, clean
    +2.82 to +2.94 and corrupted +2.72 to +3.24, every CI ≥ +2.44.
  - `sat-3l` int8: clean +0.44 to +0.57.
  - Compare files added 12 Dec 01:56 from committed cells only.
- **All 14 tools on clean**, slower ones included: the pair leads each
  in every seed with CI low > 0. The closest is Stanza, +0.43 [+0.15].
- **Paper** (`3663495f`):
  - Abstract, intro, results, conclusion and limitations report the pair.
  - New Appendix G with Tables 7 and 8 (speed on one and four threads).
  - The main text still ends on page 4.
  - The title is unchanged; a new title is proposed in
    `OWNER_ACTION_NEEDED.md`.
- **Reviews:** two independent reviews (GLM-5.3, Mistral Large 4,
  through Vibe) on an export of `3663495f`:
  - Round r5: GLM accept with minor revisions (three majors, fixed in
    `aafc5a6c`); Mistral accept, no majors.
  - Confirmation round r6, on `aafc5a6c`: every r5 issue resolved, no new
    major issue; the minor wording issues are fixed.
  - Round r7 (Mistral), on the later 14-tool and SaT int8 additions
    (`8172965e`): pass, no majors; two wording fixes.
  - Filed under `docs/reviews/paper/2026-12-12_P5_*`, `_P6_*` and `_P7_*`.

### D50 (11 Dec, 23:59): the final routed configuration, recorded before test
- **The configuration:** `results/punct/final_config.json`, name
  `final-cleanonly48k`, pretest_rule PASS. It records the sha256 of every
  seed's routed.json and gate summary, and `final_routed_eval.sh` checks
  them. For seed s:
  - **System:** `results/punct/final_models/final-cleanonly48k-s<s>/routed`.
  - **Clean model:** `p5-cleanonly48k-s<s>` `best.pt`, steps 38,000,
    41,500 and 39,500. Clean views only, 7 × 96, 48k steps. Threshold
    0.30 in every seed: the clean dev optimum on the 0.05 grid.
  - **Unpunctuated model:** the current student `p2-hash-t3l-s<s>` at its
    sacrene dev optimum, 0.15 in every seed (D45 item 5), not at its
    released threshold.
  - **Router:** `punct_density` with `upper_min`. An input goes to the
    clean model if uppercase is at least upper_min of its cased letters,
    or if sentence-final punctuation is at least the cutoff share of its
    non-whitespace characters. Both are the D46 argmax on dev: upper_min
    0.001 in every seed; cutoff 0.013 for seeds 0 and 1 and 0.03 (the top
    of the grid) for seed 2.
- **Pre-test rule (D45 item 3), dev, devsets2:**
  - Every seed leads every faster tool with CI low above 0. Lowest leads:
    anySeg +1.16 [CI low +0.25] (seed 0), +1.30 [+0.38], +1.40 [+0.52].
  - Mean leads over the seeds: anySeg +1.29, Punkt +1.43, senter +1.72,
    razdel +6.59, the other five at least +13.26.
  - Sacrene against the current student of the same seed: +0.49, −0.02,
    +0.44; the limit is −0.2.
  - Routed clean dev macro: 85.15, 84.95, 85.00.
- **Speed (D45 item 4):** 111,263 chars/s on one thread and 222,436 on
  four (routed seed 0, `results/speed2/timing_punct`), above the 85,000
  floor. The seeds share the architecture.
- **Next:** one logged test evaluation per seed,
  `scripts/final_eval/final_routed_eval.sh 0 1 2` (TEST_ACCESS A14). Then
  the D45 test rule: in every seed, no faster measured system has a
  higher point estimate on clean or on corrupted text, with the paired
  95% CIs reported beside it. If it fails in any seed, the paper's claim
  stays as it is and the options go to `OWNER_ACTION_NEEDED.md`.
- **Addendum (12 Dec, 00:12; while the A14 run was going, before any of
  its comparison files existed):**
  - **What counts as a faster system.** The measured systems of D45
    item 2 are the tools and SaT configurations of
    `paper/figures/pareto_*.json`.
  - **Where the current student sits.** It is one of the routed system's
    two models, and in `timing_punct` it is 0.8% faster, which is within
    session noise. It is not a competitor in the frontier set: item 3
    compares it with the routed system under its −0.2 allowance (dev).
  - **What the paper reports.** The test difference against the current
    student, on clean and on corrupted text, per seed with CIs
    (`RoutedVsStudent*`).
  - **A tie.** A tool whose point estimate equals ours does not break the
    frontier; it has to be more accurate.

### D49 (11 Dec, 18:41): the clean specialist is `cleanonly48k` (D48 outcome)
- **The decision:** `punct_decide.py pilot` applied D48 to the three
  seed-0 candidates (`results/punct/gate/d48_decision.json`).
  `cleanonly48k` passes the pilot rule with the highest routed clean
  macro, 85.15. `deep48k` (84.85) also passes. `clean48k` (84.63) fails
  against anySeg at +0.92 [−0.01, +1.92].
- **`cleanonly48k+s0` on dev** (`results/punct/gate/cleanonly48k+s0/`;
  `best.pt` is step 38,000; clean threshold 0.30; router as in D46).
  Against the faster tools:

  | Tool | Lead [95% CI] | Languages |
  |---|---|---|
  | anySeg | +1.16 [+0.25, +2.10] | 2 |
  | Punkt | +1.47 [+1.27, +1.68] | 19 |
  | spaCy senter | +1.77 [+1.38, +2.16] | 7 |
  | razdel | +6.25 [+4.38, +8.27] | 1 |
  | the other five | ≥ +13.36 | — |

  Against the current student of seed 0: clean +3.04 [+2.87, +3.21],
  sacrene +0.49 [+0.27, +0.74].
- **Speed:** the shape is the current student's (7 × 96), so the routed
  pilot timing applies (109,094 chars/s on 1 thread). The next tool by
  speed, UDPipe (80,856), is slower, so the set of faster tools is
  unchanged.
- **Seeds 1 and 2:** `cleanonly48k` with the same flags on the desktop.
  `deep48k` seed 1 had been queued ahead of the decision; it was stopped
  at step 2,200, and its seed-1 cache is reused.
  - Every seed is gated as `results/punct/final_models/final-cleanonly48k-s<seed>`,
    routed with the current student of the same seed.
  - `punct_decide.py pretest` (D45 item 3) then writes
    `results/punct/final_config.json`.
  - That file and its STATUS entry are committed before any test run.
- **Tried, not adopted: two thresholds**, one after sentence-final
  punctuation and one at bare whitespace. On `clean48k`'s `best.pt`, the
  81-language choice (0.30 / 0.25) lowers the lead over anySeg to +0.43.
  It gains only with thresholds chosen on the tools' own languages, which
  the rules exclude.

### D48 (11 Dec, 14:07): a third clean candidate, clean views only
Recorded before any of its results exist.
- **Where D47 stands:** `clean48k` (`best.pt`, step 36,500), routed with
  the current student of seed 0, fails the pilot rule only against
  anySeg: +0.92 [−0.01, +1.92] on 2 languages. Its leads are Punkt +1.20
  [+0.99, +1.41], senter +1.46 [+1.06, +1.88] and razdel +6.27; the
  fallback misses too, because anySeg's CI lower bound is −0.01
  (`results/punct/gate/c48k+s0/`). `deep48k` matches `clean48k` at step
  12,000 (clean dev 83.00 against 82.91).
- **Why a third candidate:** the dev sweeps show that the gap is
  calibration, not the teacher.
  - On Spanish UD the teacher sat-3l-sm scores 99.03; `clean48k` scores
    95.36 at the global threshold 0.30 but 98.20 at that cell's best
    threshold (0.85).
  - The clean-views-only ablation `abl-views-clean` (D40) has its cell
    optima near the global threshold (Spanish UD 97.78 at 0.30).
  - The 25% lowercased views appear to teach the model to split where
    clean text has a capital-letter cue it should rely on.
- **Run `cleanonly48k`:** the `clean48k` recipe and corpus cache with
  `--view-filter clean` (sampling-time filter, D40; cache and identity
  unchanged), seed 0, 48,000 steps, snapshots, the same shape and speed.
- **Rule:** D47 applies unchanged to the three candidates `clean48k`,
  `deep48k` and `cleanonly48k` (pilot rule, then the fallback, then the
  owner). The winner's seeds 1 and 2 use the same flags.

### D47 (11 Dec, 11:49): the deep clean specialist (lead 5); how the final clean model is chosen
Recorded before any deep-model accuracy exists.
- **What dev has shown so far, on `clean48k` at step 12,000** (dev
  only; probe scripts in the scratch area):
  - At its clean-optimal threshold of 0.30 it trails Punkt by 0.34 and
    anySeg by 1.69.
  - Thresholds cannot close the gap. A second threshold for positions
    without sentence-final punctuation, chosen over all 81 languages,
    adds nothing (82.91 either way).
  - Making that second threshold depend on the text's punctuation
    density adds 0.32: Punkt +0.22, anySeg −0.72.
  - The reason is in the cells: 57 of the 148 clean cells, mostly
    OPUS100, need splits where no punctuation precedes, and density does
    not tell them apart from the cells that must not get such splits.
  - What remains is the model.
- **Run `deep48k`:**
  - Shape: the `abl-deep` dilation cycle (11 blocks: 1…64, then 1, 2, 4,
    8) with the hashed table, at width 76.
  - Computation: 193,116 MACs/byte against 196,704 for the current
    7 × 96 shape. `abl-deep` gained +2.03 clean at equal computation,
    without the table (D40).
  - Recipe: otherwise exactly `clean48k`'s (views clean 0.75 /
    lowercased 0.25, 48,000 steps, seed 0, the same corpus cache, dev
    index, snapshots), so the two runs differ only in shape.
  - Speed, measured on untrained exports of both shapes (codeserver
    alone, D31 protocol): 104,781 chars/s on 1 thread for 11 × 76,
    against 111,344 for 7 × 96. Above the 85,000 floor. The 11 × 80 shape
    runs at 96,354 and is not used.
- **`clean12k` is dropped.** It would only tell clean views alone from
  the clean/lowercased mix, which matters less than shape.
- **Choosing the final clean model, on `devsets2` only:**
  - **Checkpoint:** each run's `best.pt` (the trainer's clean dev
    criterion), as for the current students. The snapshots are
    diagnostics of exposure (lead 3) and select nothing.
  - **Candidates:** `clean48k` and `deep48k`, each as the clean model of
    a routed system whose unpunctuated model is the current student of
    the same seed. Thresholds by D45 item 5; router by D46.
  - **Rule:** among candidates that pass the D45 item 3 pilot rule
    (seed 0), the one with the higher routed clean macro over all 81
    languages wins. Its seeds 1 and 2 then train with `--seed` (own
    corpus draws, like the current students).
  - **If neither passes:** the candidate whose smallest point lead over
    a faster tool is larger still gets seeds 1 and 2, but only if that
    lead is at least +0.5 with every CI lower bound above 0. The
    pre-test rule (each seed's CI lower bound above 0, mean lead over
    the seeds at least +1.0) can still hold then, because the seeds
    differ: the current student's seeds 1 and 2 are about 0.5 ahead of
    seed 0 against Punkt. Otherwise the result goes to the owner
    (BRIEF §4, second form).

### D45 progress (11 Dec, 10:49): what dev says so far, and the GPU plan
- **The gap is in the model:** on `devsets2` (seed 0, the threshold
  that is best on clean text, 0.25), the student trails Punkt by 0.54,
  spaCy senter by 0.67 and anySeg by 1.92 (point estimates, each tool on
  its own languages); seeds 1 and 2 are level with Punkt and senter. The
  student leads razdel by 2.53. A two-threshold variant (one threshold
  after punctuation, one elsewhere) adds 0.05, so it is dropped. By
  corpus, the gap is on Ersatz (about −3) and UD; on OPUS100 the student
  already leads. On Ersatz it makes 3,142 false positives where no
  punctuation precedes; Punkt makes 3.
- **The clean-only ablation:** `abl-views-clean` (20 languages, clean
  views only, threshold 0.35) is level with Punkt overall (−0.03). It
  leads by 2.19 on the 10 languages it was trained on and trails by 2.50
  on the 9 it was not. A clean specialist trained on all 81 languages is
  therefore the main lead.
- **The desktop runs one trainer at a time:**
  - With the dev index, the trainer peaks at 4.9 GB resident. Two
    trainers filled the desktop's 2 GB swap.
  - `base48k` (lead 3) was stopped during its corpus build and is
    deferred: the unpunctuated model can be the current student, whose
    three seeds exist.
  - The queue is `clean48k` first (views clean 0.75 / lowercased 0.25,
    48,000 steps, snapshots at 12k, 24k, 36k and 48k, checkpoint chosen
    on clean dev), then `clean12k` (clean views only, 12,000 steps).
- **The night of 11–12 December** runs under the owner's waiver
  (BRIEF §6); the queue script has no window check, and it must not be
  reused after 12 December, 23:00 CET.

### D46 (11 Dec, 09:34): router family and how it is chosen
Recorded before any clean-specialist number exists. The evaluator passes
each cell's whole text to the system, so the router decides once per
input text. On `devsets2` (no model involved, router_calibration),
punctuation density alone separates the two kinds poorly. The sacrene
build keeps some sentence-final punctuation (Korean OPUS100 sacrene has
0.0138, above most clean cells). Any cutoff that keeps every clean cell
on the clean model also sends 31 to 77 of the 148 sacrene cells there.
Casing separates the kinds wherever the script has it: every sacrene
cell has no uppercase letters, and every cased clean cell has some
except Latin UD, whose punctuation density is 0.011.

- **Router family:** route to the clean model if the share of uppercase
  letters among cased letters is at least u, or if the punctuation density
  (sentence-final punctuation over non-whitespace characters) is at least
  c; otherwise route to the unpunctuated model.
  - u takes one of: disabled, 0.001, 0.005, 0.01.
  - c takes values on a 0.0005 grid up to 0.03.
  - Both are in `routed.json`.
- **Criterion:** maximize the mean of the routed system's clean and sacrene
  dev macros over the 81 languages of `devsets2`. Each cell's routed F1 is
  the chosen model's F1 on that cell, at that model's D45 threshold. The
  D45 item 3 constraints (tools on clean text, sacrene against the final
  student) apply to the routed system. Ties go to the larger c.

### D45 (11 Dec, 08:54): clean-text frontier; rules fixed before any new number
New goal (owner, 11 Dec): the student on the speed-accuracy frontier for
clean, punctuated text too, without the unpunctuated result getting
worse. On clean test four faster tools are more accurate on their
languages (seed 0: Punkt -0.97, spaCy senter -1.43, anySeg -1.07,
razdel -3.42). Nothing else from the test sets guides this work. These
rules are fixed before any new dev cell or test cell exists.

1. **Dev extension (`devsets2`).** `data/sateval/devsets` plus new cells
   for the corpora that have no dev split, from the same source
   distribution:
   - Ersatz, from the suite's other manually segmented file: cs `wmt18`,
     de `wmt19`, en `merged.nc-wsj`, fi `wmt18`, fr `wmt15.fr-en`, ru
     `wmt18`, tr `wmt16`, zh `wmt18`. es has no second file.
   - OPUS100, from the OPUS-100 `en-fr`, `en-nl` and `en-ru` validation
     splits (the benchmark's `fr-nl`, `nl-ru` and `ru-zh` pairs have
     none).
   - Every new cell is filtered against every benchmark file of its
     language (the D14 rule), with all corrupted variants built as before.
   - Every new training run excludes training documents and gold
     sentences that overlap any `devsets2` or benchmark file.
2. **Test rule, per kind of text (clean; corrupted = sacrene).** Our
   system lies on the frontier if, in every seed, no measured system that
   is faster on one thread (D31 timing records) has a higher macro F1
   than ours on the languages it supports (point estimate of the paired
   difference, test cells). The CI version is reported beside it. The
   measured systems are the 18 of `paper/figures/pareto_*.json`, plus any
   new one. The claim needs both kinds of text.
3. **Dev rule for choosing the final configuration.** On `devsets2`
   clean cells, against every tool faster than the candidate on one
   thread, each on all of its dev languages, by the paired block
   bootstrap (10,000 resamples):
   - for a pilot (seed 0), the lead over every such tool is at least
     +1.0 point and the CI lower bound is above 0;
   - before the test runs, every seed of the final configuration leads
     every such tool with a CI lower bound above 0, and the mean lead over
     the seeds is at least +1.0.

   On the corrupted (sacrene) cells of all 81 languages, the system is
   not worse than the current final student of the same seed: the paired
   difference is at least -0.2 points in each seed. If the corrupted path
   is the current final student itself, this holds by construction.
4. **Speed floor.** At least 85,000 chars/s on one thread under the D31
   protocol for the system as released, router included. UDPipe (80,856)
   beats the student on clean test, so a slower system would add it to
   the faster set.
5. **Thresholds and routing.** Each model's threshold comes from its own
   text kind, on the 0.05 grid over all 81 languages of `devsets2`. A
   clean model maximizes the clean dev macro, an unpunctuated model the
   sacrene dev macro, and a single model keeps the D35 joint rule. A
   router picks one model for each input text from that text alone. Its
   rule and cut-off are chosen on dev text and recorded before any test
   run.
6. The configuration (models, router, thresholds) is written here before
   its test runs. Each final model gets one logged test evaluation per
   seed (TEST_ACCESS). The paper says that the clean-text model was
   developed after the first test results were known.

### D44 (10 Dec, 21:05): owner accepts G0a
The owner (22:10 CET) accepted G0a as met. The clean half is within
tolerance for all three models (largest macro difference 0.05; 10 of 10
languages within 0.5). The corrupted half cannot be reproduced, because
the authors' tokenizer version is not recorded; it is met by documenting
the rebuild and the gap, every system scored on the same rebuilt files.
The paper already does this (Setup, Appendix B, Limitations). Closes D16, D19.

### D43 (10 Dec, 16:21): the paper claims the Pareto frontier
The owner (16:00 CET) chose: the paper claims the final student lies on
the speed-accuracy frontier for text without punctuation, across 81
languages. Nothing new is evaluated on test; the claim rests on logged
cells (TEST_ACCESS A10, A11, A13) and `results/speed2/timing_d31/`. The
framing was chosen after the test results, from configurations fixed in
advance, and the paper says so. Replaces option A (D38), whose condition
failed. Evidence, student minus system without punctuation, seeds 0 to 2
(`results/final/compare/tools/p2-hash-t3l-s*__tools_gate.json`,
`.../p2-hash-t3l-s*__vs__*.json`):
- Faster on 1 thread (106,628 chars/s): anySeg, razdel, blingfire, Punkt,
  spaCy xx_sent_ud, sentencizer and senter, segtok, syntok. Student
  better by 36.89 to 45.97, every CI above 0. (The owner's "38 to 48"
  was wrong: 48 is PySBD, slower than the student. senter and xx_sent_ud
  are statistical, 2.2 and 21 times faster.)
- More accurate, all slower: sat-3l-sm fp32 +20.41 to +20.85 (39.9 times
  slower), sat-3l int8 +12.26 to +12.70 (17.6), NNSplit +5.67 to +6.86
  (2.23), sat-3l-sm int8 (15.5; from logged cells, `compare_frontier2.sh`).
- sat-1l-sm int8 (5.3 times slower): +2.47 to +2.91, every CI above 0;
  clean -0.63 to +0.03, seed 1 below 0, so "within 0.7 points", not
  "dominates". On clean text Punkt, anySeg, razdel and senter beat the
  student by 0.78 to 5.11 on their languages.
Figure: `make_figures.py` figure `pareto`
(`paper/figures/pareto_corrupted.json`): x chars/s on 1 thread, y system minus student
(seed 0) on the system's languages, paired with CI (tools cover
different language subsets). "Without punctuation" is the benchmark
corruption (D19), not speech transcripts. WtP is named in Limitations as
not measured.

### D42 (10 Dec, 14:04): data-size ablations were invalid; rerun
D40's data-size runs dropped views, not data: `keep_data_fraction` kept
the first ceil(F*n) entries per (language, source), but the cache lists
entries grouped by view, clean first. abl-data25 kept 2,672 of en's
10,683 entries against 3,633 clean ones; its -1.19 clean / -32.89 sacrene
matches the clean-view ablation (-0.44 / -32.30). Fix: key on (language,
source, view), pinned by `tests/test_ablation_flags.py`. Rerun against the
table student (dev): 25% data clean -1.68 [-1.88, -1.50], sacrene -5.87;
50% clean -0.52 [-0.69, -0.36], sacrene -3.12.

### D41 (9 Dec, 23:25): Phase-1 evidence reported at the D35 threshold
After paper review P1, before results: every Phase-1 comparison uses
each student's D35-rule threshold, not its exported one (clean UD dev
only; the hash student's noisy dev F1 was 40.6 exported, 53.0 at 0.20).
CIs come from dev cells of a copy of the export with only `threshold`
changed (`rethreshold_copy.py`); exported numbers stay in the appendix.
"Equal compute" is claimed only for the table (+0.8% MACs) and the
teacher; the wider network (304,440 vs 196,704 MACs/byte) and larger
table are "within the tenfold target".
Results (`results/phase1/g1/*-d35__vs__*.json`; 20 dev languages; SaT
89.56 / 64.59), clean / sacrene: base 81.08 / 36.58, hash 85.04 / 52.92.
Hash minus base +3.96 [+3.70, +4.22] and +16.34 [+15.92, +16.87]; t12l
minus base +0.30, -0.15; w120 -0.22, +2.42; hash2 minus hash +0.21,
+0.29; hash vs SaT -4.51 [-4.74, -4.24] and -11.67. The table's gain is
over ten times any other: "moved F1 far more", not "the only change".

### D40 (9 Dec, 23:03): the ablations under option A
Before results: D18's ablations run around the hash student (20 dev
languages, seed 0, same recipe), each compared by `compare.py` at the D35
threshold: `abl-views-clean` (`--view-filter clean`): 84.60 clean, 20.62
sacrene vs 85.04, 52.92, so corrupted views carry almost all noisy
accuracy (targets from the teacher reading corrupted text were not run:
SaT scores 64.6 there against 89.6 clean); `abl-data25/50` (D42);
`abl-deep`, 11 blocks of width 96 (305,760 MACs/byte) vs byte-w120-t3l
(304,440): clean +2.03 [1.82, 2.24], sacrene +0.37 [0.03, 0.72]; int8 vs
fp32 of the final seed 0: -0.04 [-0.08, -0.01] and -0.04 [-0.10, +0.02],
17.0 MB vs 68.0 MB; `abl-hard`: 0.25-thresholded vs soft targets; plus
seed replicates. No ablation selects anything for the final students.

### D39 (9 Dec, 22:40): the speed table under option A
Before timings: the table has the final student at 1 and 4 threads, the
optimized SaT frontier at both thread counts, the library default and
tool speeds (D37); an edge-optimum batch extends the sweep. Student int8
is timed only if dev F1 is within 0.1 of fp32. Batch 1 was fastest for
sat-1l-sm int8pc and sat-3l: 40,570 and 13,003 chars/s at 4 threads,
20,029 and 6,042 at 1 thread. Student int8 (dev -0.04) runs 34,308 and
73,864 against fp32's 106,628 and 225,340 (dynamic quantization of
convolutions is slower); the headline stays fp32. Latency 1.46 ms per 100
characters; the model takes 97.9% of time on 1 thread
(`results/speed2/profile/`).

### D38 (9 Dec, 22:20; owner 23:20 CET): option A with the hash student
The owner chose option A with the 67 MB lookup-table student (as D36): a
speed-accuracy result against optimized SaT and fast tools with CIs; 10x
at SaT's accuracy not reached; lookup memory moved accuracy (+2.6 clean,
+22 noisy on dev at equal compute) while a larger teacher, wider network
and larger table did not; every tool reported, the anySeg tie included.
Condition: clearly more accurate on clean text than Punkt. Replaced by
D43: it held for the 20-language student but not the final one (dev
+0.34 [-0.25, +0.97]; test seed 0 -0.97 [-1.20, -0.73] on Punkt's 19
languages); the rule was not rerun on the final student's dev cells
before its test evaluation (lead's error). 81 languages cost about 1.6
clean and 4.2 sacrene points on the 20 dev languages. Switching back to
the 20-language student would be selection after the test result.

### D37 (9 Dec, 19:35): tool speeds for the Pareto figure
Before any tool timing: time the 14 baseline tools in their evaluated
configurations (`run_timing.py --preset tools`, D31 protocol, 1 thread,
bench12clean slices of each tool's languages), counting only the adapter
call in the tool's worker, compared with SaT and the students on the
same slices. Nothing is selected on these numbers.

### D36 (9 Dec, 17:19): hash speed, hash2, final variant rule
Before results: hash fp32 runs at 108,164 chars/s on 1 thread (6.4% below
byte-4x-t3l's 115,553), 15.8 times optimized SaT (6,860), room under the
10x bar (68,601). Extra run byte-4x-hash2-t3l (7 orders, 2^21 x 16, 134 MB). Rule: among hash, hash2, w120 the highest clean
dev macro wins if 1-thread speed is at least 82,321 chars/s and sacrene
is within 1.0 of hash's 40.63; it must beat hash's 85.38 by 0.3, else
hash. Outcome: hash stays (`phase1_decision.py`). hash2 fails all three:
85.33 clean, 38.43 sacrene, speed untimed then (later 107,349); G1 -4.23
[-4.53, -4.00]. w120 misses speed (80,213 chars/s).

### D35 (9 Dec, 16:31): the final student's decision threshold
Before any 81-language student existed. Exported thresholds come from
clean UD dev, which under-calibrates OPUS100-style and non-UD languages
(Thai OPUS100 F1 24.0 at 0.55, 65.8 at 0.1). Rule, per seed:
`threshold_sweep.py` scores the dev cells of all benchmark languages (ud,
opus100, ersatz; clean and sacrene) at every grid value 0.05, 0.10, ...,
0.95; the threshold maximizing the mean of clean and sacrene dev
macro F1 wins, ties to the higher; one threshold serves both text kinds,
as SaT uses one. It is written to `student.json` (`threshold_selection`)
before the one test evaluation and never chosen or changed on test data;
`apply_threshold.py` applies it and `final_student_eval.sh` refuses an
export without it. The paper says so, SaT's being its default (0.25).
Evidence (hash,
`results/phase1/diag/threshold_sweep_byte-4x-hash-t3l.json`): clean 85.38 at 0.60 (best 85.89 at 0.40), sacrene 40.63 (best
53.01 at 0.20); the rule picks 0.25 (85.04 / 52.92). Final seed 0 uses
0.20. Launch rule (10 Dec, before any final dev cell was seen): a seed's
one test evaluation starts only if its threshold record matches and its
dev macros pass a sanity floor (clean 0.75, sacrene 0.35; catches a
broken export, selects nothing); all passed
(`results/final/final_eval_go.log`).

### D34 (9 Dec, 13:50): decisive runs and the Phase-1 decision rule
Before results, from the owner's instruction, all on dev: (a) leg 2
(byte-4x-t12l, sat-12l-sm targets) and byte-w120-t3l; (b) the ten fast tools
(within about 4x of the student's speed or faster: blingfire, Punkt,
PySBD, nnsplit, segtok, syntok, anySeg, razdel, two spaCy) on the same
20-language cells, student minus tool by
`compare.py`; (c) byte-4x-hash-t3l: byte-4x-t3l plus hashed byte n-gram
embeddings (orders 3/4/6/8, one table 2^20 x 16 = 16.8M parameters, 67
MB, 1,536 extra MACs/byte). Rule: a student passing G1 continues the
primary claim; else if the best beats EVERY tool in (b) on clean dev
with lower bound above 0, option A; else report to the owner. Unchanged
after results. Labels use sat-12l-sm only if t12l beats byte-4x-t3l's
82.74 clean by 1.0, else sat-3l-sm.
Results (20 dev languages, exported thresholds; SaT 89.56 / 64.59), clean
/ sacrene: byte-4x-t3l 82.74 (-6.82 [-7.20, -6.55]) / 18.47; t12l 82.53 /
17.28; hash 85.38 (-4.18 [-4.48, -3.93]) / 40.63; w120 82.86 / 18.06. None
passes G1. The larger teacher does not help (-0.21), so labels use
sat-3l-sm; the table adds +2.64 clean, +22.16 sacrene. Hash vs tools, clean: Punkt (best) +3.64 [3.19, 4.11], the others
+5.46 to +19.43, anySeg +0.26 [-1.86, 2.64]. Noisy: beats all but nnsplit
(-13.57 [-14.77, -12.43]). Outcome `report_to_owner`
(`phase1_decision.py`, `results/phase1/decision.json`); the owner chose
option A (D38). A threshold sweep (diagnostic, selects nothing) showed
missing signal, not calibration, drives the gaps, except Thai (-50,
mostly calibration), which led to D35. Leg 2 overwrote leg 1's sat-3l-sm
targets in `results/phase1/cuts/`; they survive in byte-4x-t3l's corpus
cache, which later runs load after an identity check, with no fallback.

### D33 (9 Dec, 12:57): first steady-state speeds; size lever not spent
Corrects D32's "size lever used up" (quick checks on a busy machine).
Steady state (D31): byte-4x-t3l fp32 115,553 chars/s on 1 thread, 242,361
on 4, i.e. 16.8x and 19.3x of sat-3l-sm int8pc (6,860, 12,575; bars
68,601 and 125,746), so a student with 1.6 times its compute is
admissible: byte-w120-t3l (width 120, 304,440 MACs/byte); see D34.

### D32 (9 Dec, 11:46): G1 fails for byte-4x-t3l; levers run
Dev, 20 languages: clean 82.74 vs 89.56, -6.82 [-7.20, -6.55], not
non-inferior; sacrene 18.47 vs 64.59 (reported, not gated). The dev curve
is flat from step 6,000, a capacity limit, so a longer schedule is ruled
out; under D17 and D30 the teacher lever runs (leg 2). Expected first: it
will not pass (the student is 2.4 below its teacher on UD clean, more than
the 2.8-point gain from the larger teacher). If leg 2 fails, the goal as
written is unreachable and the owner decides (see D38).

### D31 (9 Dec, 11:27): steady-state timing protocol
Before any byte student was timed. The same sat-3l-sm configuration
measured 11.3% slower after a long run than after idle, repetitions
agreeing to 0.2%: the package power limit (PL1 15 W over 56 s, PL2 60 W)
gives a turbo burst to a run starting after idle, favouring a fast
student. Rule (`run_timing.py`): each throughput configuration preheats
180 s (PREHEAT_S) before its first repetition, and each repetition
repeats whole passes for at least 30 s (MIN_REP_S). All claim numbers come
from `results/speed2/timing_d31/`; unswept precisions take the pre-D31
best batch (`best_batch_prec`), never 32. Pre-D31 files: `timing_final/`.

### D30 (9 Dec, 10:57): G1 on the first student
Before any leg-1 student trained: G1 is decided on byte-4x-t3l alone
(`g1_fast.sh`). If it passed, the all-language student would use its
recipe with seeds 0 to 2; else teacher or schedule next (it failed: D32).

### D29 (9 Dec, 09:48): the protocol cut to what the paper needs
Before the runs (owner's note): point B is dropped. Timing keeps the claim
pair (sat-3l-sm s256 fp32 and int8pc vs the student), the Pareto points
of sat-1l-sm and sat-3l int8pc, the wtpsplit default, latency and the
subword cost (D25); no 8-thread line; text set bench12clean. Test
accuracy, one run per system: sat-3l-sm fp32 (claim reference) and int8pc,
sat-1l-sm and sat-3l int8pc; no sat-12l-sm. Stride 256 for every SaT
system. Stride check (dev, 20 languages; stride 128 dropped for time):
sat-3l-sm int8 at SaT's default 64 minus 256: clean +0.07 [-0.01, +0.14],
sacrene +0.97 [+0.78, +1.16]
(`results/final/compare/dev/sat-3l-sm_s64_int8pc__vs__s256_int8pc.json`); the paper says stride 256
costs SaT about a point without punctuation (Appendix C, Limitations).
Addendum: the reference's best batch sat at the grid edge, so sweeps
extend to smaller batches (see D39).

### D28 (9 Dec, 09:06): thermal dips void a repetition
A configuration is valid only if every power check (warm-up, each
repetition, end) reads nominal limits; else nothing is written and it is
retried after a 300 s cool-down (at most 8 times). Cause seen: the
laptop's own thermal control (not the owner's cap); the rule binds SaT
and the student alike. The owner's night CPU cap invalidates timing:
`run_timing.py` refuses to start, or writes nothing, when turbo is off,
`max_perf_pct` is below 100 or EPP is `power`, and records `cpu_power`.
The first cap began 8 Dec 22:49:30; G0b and earlier timing ran uncapped.

### D27 (9 Dec, 07:59): the batch sweep extends down to 4 and 8
At 1 thread the fastest batch was the grid's smallest (16) for every -sm
model, so the SaT frontier could be understated: `SWEEP_BATCHES` becomes
[4, 8, 16, 32, 64]. Extended again by D29 and D39.

### D26 (9 Dec, 07:38): the final student covers all 81 languages
Before any student: the claim is non-inferiority on the 81-language
benchmark, so the final student trains on all of them; Phase 1's 20
languages select the recipe only. Narrowing to 20 would change the goal,
an owner decision. A dev miss would go to the owner, not narrow the claim
(it happened: D38, D43). Web text only for languages without a UD v2.13
train split.

### D25 (9 Dec, 03:12): claim only the measured tokenizer cost
The paper does not say tokenization makes SaT-tokenizer students too slow:
the tokenizer alone ran at 1,973,135 chars/s, 27 times the 73,000 bar
(`results/speed/SPEED_PROFILE.md`), and G0b tried only subword students of
4 to 8 layers, width 192 to 384 (peak 19,002). The paper states what was
measured (preset `final-subword`), saying tokenization dominates only if
tokenizer-only time is at least half the S1 student's end-to-end time.
Supersedes D13's "tokenizer-bound".

### D24 (9 Dec, 01:27): the dev mirror stays as built
SaT dev references show ar/opus100 at F1 0.22 because one of 1,968
validation rows is 1,069,490 characters (91.5% of the cell; median 31),
present in OPUS-100 itself. No row is removed; selection and G1 use every
cell. The bootstrap resamples blocks of 10 sentences, so that block
carries most of the cell's variance; per-language differences name it.

### D23 (9 Dec, 00:20): decontamination recall from a new audit
The paper's recall (`DecontamRecall*`) comes from a new audit of the v2
index under current rules (`scripts/corpus/recall_audit.py`, TEST_ACCESS
B12; `results/corpus/recall_audit_v2.json`), using the `sateval` source's
counts; other sources and per-language counts are reported as found.

### D22 (8 Dec, 23:25): code follows D19; SaT test references at night
Before any final test evaluation: `final_eval`'s "corrupted" variant
reads sacrene files (`CORRUPTED_SUFFIX = -corrupted-asr-sacrene`);
`phase1.sh --corrupt-variant` defaults to sacrene. SaT references on test
(TEST_ACCESS A10) run one language per call at night; nothing is selected.

### D21 (8 Dec, 22:37): teacher labels at stride 256
Before any Phase-1 label: label at stride 256, the reference
configuration, not the default 128, so the student learns the system it
is compared with, at 1.5x throughput (`phase1_label.py --stride`). A GPU
memory leak that slowed labelling to 10k to 18k chars/s (131k to 136k
expected) was fixed (`gpu_leak_check.py`: +9 MiB over 100 calls).

### D20 (8 Dec, 21:34): the n-gram rule for Thai, Khmer, Burmese
Before any th, km, my text was used. D12's character 13-gram rule dropped
96.7% of Thai documents (99.5% of characters), 96.8% of Khmer, 54.3% of
Burmese (7.6% Chinese, 0.2% Hindi), because combining marks are code
points, so 13 characters are about three words
(`results/corpus/d20_probe/`). Rule, th/km/my only: a document is
contaminated if it has a run of at least 26 consecutive 13-character
windows that are all benchmark n-grams (a span of at least 38
characters); exact-document and exact-sentence rules stay, and
(addendum 21:47) every space-delimited span of 10 to 37 normalized
characters is also an exact-sentence candidate. Drop rates with both
channels: Thai 4.3% of documents (10.7% of characters), Khmer 0.75%,
Burmese 4.5%, similar to zh (7.6%), ja (13.8%), which keep the stricter
rule. Self-check B8 (`selfcheck_b8_b9.json`): every th/km/my benchmark
sentence of at least 38 characters is flagged embedded in filler. Code:
`src/microsplit/corpus.py` (`RUN_RULE_LANGS`, `NGRAM_RUN_MIN`,
`max_true_run`), `test_decontam_run_rule_th_km_my`.

### D19 (8 Dec, rule 20:38; decision 21:13): sacrene is the corrupted benchmark
Rule, written before q26b's SaT numbers were read: `sacrene` (sacremoses
0.1.0, no escaping) replaces `mosesne` if, on the 28 corrupted test cells
of 10 languages with base sat-3l (threshold 0.025), its mean |delta| to
released cells is below mosesne's (1.79) and within 0.3 of it on the 7
languages other than hi, ko, ru. Outcome: 1.17 vs 1.79 and 0.55 vs 0.58;
both hold. Macro: released 60.40, mosesne 62.20, sacrene 61.18 (+0.78);
still off: hi ud -3.79, hi opus100 +9.44, ko opus100 +3.22, ru opus100
+2.46. Consequences: corrupted test and dev cells of every system are
`-corrupted-asr-sacrene` files (mosesne stays recorded); training views
use sacremoses (`train_byte_student.py --moses-backend sacre`); G0a's
corrupted half stays failed until D44, so the paper claims clean
reproduction only and reports the residual; both systems are scored on
the same rebuilt files. Replaces D16. File:
`results/sateval/compare/referee_sat3l_{mosesne,sacrene}.json`.

### D18 (8 Dec, 18:53): the ablations mapped to the byte family
Before any student: on Phase-1 dev, one seed: clean-only vs mixed view
targets; 25% and 50% of data; depth vs width at equal MACs; int8 vs
fp32; soft vs hard targets (replacing the byte-less "embedding
initialization"). Paired CIs, no test use. Carried out by D40.

### D17 (8 Dec, 18:30): the Phase-1 plan and G1 on dev
Before any student: 20 Phase-1 languages, 20M labelled characters each;
leg 1 sat-3l-sm targets, byte students at 4x and 2x the pilot's MACs;
leg 2 sat-12l-sm targets. Dev references: sat-3l-sm s256 fp32 (accuracy)
and its int8 per-channel (speed). G1: clean
difference to sat-3l-sm s256 fp32 with 95% lower bound above -0.5 at a
size clearing 10x int8 sat-3l-sm at 1 and 4 threads; noisy reported, not
gated (D13). If none passes: larger teacher, longer training, 4x size,
before any change of claim. Outcome D32.

### D16 (8 Dec, 18:20): mosesne chosen; G0a's corrupted half fails
From SaT models only (D3's referee, base sat-3l, threshold 0.025): mean
|delta| to released cells, mosesne vs moses: UD 1.28 vs 2.21, OPUS100
2.66 vs 2.82, Ersatz 1.34 vs 2.36, so mosesne defined the corrupted
benchmark. It still misses: macro 62.20 vs 60.40 (+1.79), 4 of 10
languages within 0.5, excess in hi (+6.46), ko (+7.24) and ru (+1.52).
Replaced by D19. Files: `results/sateval/repro/referee_sat3l_*.json`.

### D15 (8 Dec, 17:50): teacher labelling on the desktop GPU, fp32
The fp32 CUDA engine matches the CPU teacher (boundary agreement 1.000
on 6 scripts) and labels sat-3l-sm at 131,000 to 136,000 chars/s, so 20M
characters x 20 languages take about 50 minutes (sat-12l-sm 3.1 hours).
Evidence: `results/gpu_bench_desktop2/README.md`.

### D14 (8 Dec, 16:25): selection sets are filtered against the benchmark
After code review R2: every selection set (UD 2.13 and 2.19 dev, web dev,
`data/sateval/devsets`) loses every sentence whose normalized form occurs
in any benchmark file of its language (eligible or short; clean,
corrupted, code-switching), with an assertion where loaded
(`src/microsplit/devsets.py`; dev build in
`scripts/sateval/build_evalsets.py`). UD 2.19 dev had 12 eligible and 140
short overlaps among 27,654 sentences. The distill0 pilot corpus
(`data/distill_pilot`) is retired. G0c's FAIL is unaffected.

### D13 (8 Dec, 16:24): G0c fails; main line moves to byte-level students
Before any student test evaluation. G0c failed (Gates; the noisy dev curve
is flat after step 250, a capacity limit). G0b: the best SaT match is int8
per-channel sat-3l-sm (keeps accuracy: clean 98.66 vs 98.75), 7,303 and
14,946 chars/s, so the 10x bars are about 73,000 and 149,000; the byte
pilot (54k parameters) runs 412,678 / 977,549 and, trained on gold only,
scores clean 97.05 vs 98.33, -1.49 [-1.76, -1.25], noisy -47.17. Decided:
(1) a byte-level student distilled from SaT targets on web text plus gold
UD with corrupted views; subword students only as an ablation. (2) Pursue
the owner's fallback claim: 10x int8 sat-3l-sm, clean non-inferiority
against fp32 sat-3l-sm s256, noisy gap reported with CIs. (3) No point B.
(4) The router to SaT is optional. (5) Phase 1 compares sizes and teachers.

### D12 (8 Dec, 13:16): Thai is decontaminated at character level
Before any Thai text was sampled: the index treated only ja, km, my, zh
as space-less (`src/microsplit/corpus.py` `NO_WHITESPACE`), leaving most
Thai test sentences unprotected (share eligible for the exact-sentence
hash: UD 22.5%, OPUS100 4.7%; 99.9% and 93.0% under the character rule).
Fix: `CHAR_GRAM_LANGS = NO_WHITESPACE | {th}` for the two rules; `load()`
refuses an index built with another set. Final index: 93,945,351 n-grams, 4,001,587 sentences; Thai self-check UD
999/999, OPUS100 1,843/1,843; pins in `data/corpus/decontam/PINS.sha256`;
builds on codeserver only (10.8 GB). Refined by D20.

### D11 (8 Dec, 13:05): the desktop is exclusive to its heavy job
G0c attempt 1 died when the OOM killer took its teacher because a
delegated run held another process on the 7.6 GB desktop. Rule: while a
heavy job runs there, nothing else of the project runs.

### D10 (8 Dec, 12:09): Phase-1 corpus on the desktop
Phase 1 runs on the desktop, not an HPC cluster: 20 languages (the 10 G0a
languages plus zh ja th ar fa he el vi fi ta; varied scripts, three
without spaces; 19 with a UD v2.13 train split, not th), 100M characters
each (FineWeb `sample-10BT` for en, FineWeb-2 otherwise), decontaminated
by the index, revisions pinned. Only the 2.1 GB hash-only index was copied.

### D9 (8 Dec, 12:00): seeds and the scope of the CI
After code review R1, before any test evaluation: three seeds, each
compared with SaT separately (paired bootstrap, `compare.py`);
non-inferiority holds only if all three pass on clean and noisy text. The
paper reports all intervals and the mean, calls the CI conditional on the
benchmark and a percentile paired bootstrap (one-sided 2.5%), not SaT's
permutation test.

### D8 (8 Dec, 11:52): reviewers
Independent reviews use a model family other than the implementer's
(GLM-5.3): Mistral Large 4 on an export of the reviewed commit. Code
reviews R1 to R4 led to D9, D12, D14, D20; paper reviews are in
`docs/reviews/paper/`.

### D7 (8 Dec, 11:50): which timings count
G0b is a go/no-go gate (15x bar) and tolerated light neighbours. The
paper's speed table comes only from the final protocol, with no other
project process on codeserver and the activity log committed (D28, D31).

### D6 (8 Dec, 11:36): gold UD source and dev overlap rule
Gold supervision uses UD v2.13 train splits
(`data/sateval/external/ud/v2.13`), the benchmark's release; other releases re-split treebanks
(`data/ud` has a GUM with 11,314 vs 8,548 train sentences). Gold is
decontaminated on top. The UD-dev overlap assertion fires on sentences
eligible under the index's rule (5 words, or 10 characters for zh/ja/km/
my); en GUM dev shares 40 fragments ("Oh.") with test, none eligible.

### D5 (8 Dec, 11:17): two machines
The owner added the desktop (i5-12400, 7.6 GB RAM, GTX 1660 SUPER 6 GB);
one heavy job per machine. Codeserver (i7-1195G7, 4 cores, no GPU) is the
speed hardware; the desktop takes G0c, training and labelling.

### D4 (8 Dec, 08:03): G0a drops TED-2020 cells for sat-12l-sm
TED-2020 is outside the benchmark and only corroborates; each cell cost
about 22 minutes at sat-12l-sm speed. The run stopped after fr; its TED
results (en, de, fr) stay.

### D3 (8 Dec, 07:55): corrupted-benchmark variant and G0a referee
The TED-2020 corrupted column only corroborates, and Korean and Hindi
depend on the Moses wrapper (`mosesne` glues Korean words). Released -sm
files lack main-table corrupted cells, so the referee is base sat-3l on 10
languages built with `mosesne` and with `moses`; the build matching
released cells defines the corrupted benchmark and training views, decided
from SaT only before any student test evaluation. Outcome D16, D19. File:
`results/sateval/ted_check/TED_CHECK.md`.

### D2 (8 Dec, 07:54): G0b thread settings
G0b uses 1 and 4 threads (the 4 physical cores), not an old laptop's 12;
an 8-thread line was planned and dropped (D29).

### D1 (8 Dec, 07:54): G0c is judged on dev data, not test
Before any G0c evaluation: the first driver scored arms on UD 2.19 test
splits, largely the sentences of the benchmark's UD 2.13 test sets, so
test data would steer the claim. New rule: UD 2.19 dev splits of the same
ten treebanks (`clean`, `nopunct_all_lower`, threshold 0.25, strides 256
and 64). Criterion (A0 = sat-1l-sm, A1 = fine-tuned on corrupted views with
clean-view targets): PASS if A1 noisy >= A0 + 10 with clean >= A0 - 0.3;
FAIL if the gain is below 5; 5 to 10 continues. Code:
`scripts/distill0/eval_arm.py`, `analyze.py`. Before D1 the speed study and distill0 smoke run used UD 2.19 test cuts
(SaT numbers that set targets; `docs/TEST_ACCESS.md`); since D1 student
choices use dev data. Outcome D13.

## Spend

Vibe (Mistral) allowance spend for December 2026: USD 143.36, under the
monthly cap of USD 200 (stop rule: no new runs at the cap; ask the owner).
