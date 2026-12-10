# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:razdel:default:razdel-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 1 languages compared. Computing time: 0.2s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 81.82 |
| macro F1 B (tool:razdel:default:razdel-0.5.0) | 85.23 |
| difference A-B (points) | -3.42 |
| percentile 95% CI (points) | [-4.80, -1.97] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ru | ersatz,opus100,ud | 81.82 | 85.23 | -3.42 | [-4.80, -1.97] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 37.84 |
| macro F1 B (tool:razdel:default:razdel-0.5.0) | 0.27 |
| difference A-B (points) | +37.57 |
| percentile 95% CI (points) | [+36.31, +38.87] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ru | ersatz,opus100,ud | 37.84 | 0.27 | +37.57 | [+36.31, +38.87] |
