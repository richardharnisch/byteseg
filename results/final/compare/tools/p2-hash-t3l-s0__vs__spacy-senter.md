# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:spacy:senter:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 7 languages compared. Computing time: 2.0s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 89.53 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 90.96 |
| difference A-B (points) | -1.43 |
| percentile 95% CI (points) | [-1.80, -1.05] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.43 | 88.70 | -3.27 | [-4.73, -2.05] |
| en | ersatz,opus100,ud | 91.61 | 91.89 | -0.28 | [-1.01, +0.50] |
| es | ersatz,opus100,ud | 93.22 | 94.79 | -1.57 | [-2.16, -0.97] |
| fr | ersatz,opus100,ud | 92.84 | 91.32 | +1.52 | [+0.76, +2.25] |
| it | opus100,ud | 90.22 | 92.17 | -1.95 | [-3.07, -0.93] |
| pl | ersatz,opus100,ud | 91.58 | 95.44 | -3.86 | [-4.50, -3.22] |
| ru | ersatz,opus100,ud | 81.82 | 82.40 | -0.59 | [-1.94, +0.87] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 40.36 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 1.41 |
| difference A-B (points) | +38.95 |
| percentile 95% CI (points) | [+38.32, +39.60] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.42 | 1.56 | +41.86 | [+40.31, +43.40] |
| en | ersatz,opus100,ud | 43.86 | 0.53 | +43.33 | [+42.18, +44.48] |
| es | ersatz,opus100,ud | 40.68 | 0.60 | +40.08 | [+39.01, +41.17] |
| fr | ersatz,opus100,ud | 42.45 | 1.23 | +41.23 | [+39.48, +42.87] |
| it | opus100,ud | 37.10 | 0.28 | +36.82 | [+33.89, +39.76] |
| pl | ersatz,opus100,ud | 37.19 | 1.62 | +35.56 | [+34.33, +36.81] |
| ru | ersatz,opus100,ud | 37.84 | 4.04 | +33.80 | [+32.30, +35.32] |
