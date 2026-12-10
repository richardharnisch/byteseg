# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2 vs tool:spacy:senter:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 7 languages compared. Computing time: 1.6s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 89.37 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 90.96 |
| difference A-B (points) | -1.59 |
| percentile 95% CI (points) | [-1.97, -1.20] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.20 | 88.70 | -3.50 | [-4.97, -2.31] |
| en | ersatz,opus100,ud | 90.95 | 91.89 | -0.94 | [-1.74, -0.07] |
| es | ersatz,opus100,ud | 93.59 | 94.79 | -1.20 | [-1.77, -0.62] |
| fr | ersatz,opus100,ud | 92.45 | 91.32 | +1.13 | [+0.35, +1.93] |
| it | opus100,ud | 90.41 | 92.17 | -1.76 | [-2.91, -0.70] |
| pl | ersatz,opus100,ud | 90.98 | 95.44 | -4.46 | [-5.20, -3.72] |
| ru | ersatz,opus100,ud | 82.02 | 82.40 | -0.39 | [-1.81, +1.11] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 39.81 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 1.41 |
| difference A-B (points) | +38.41 |
| percentile 95% CI (points) | [+37.78, +39.04] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.50 | 1.56 | +41.94 | [+40.47, +43.38] |
| en | ersatz,opus100,ud | 43.56 | 0.53 | +43.03 | [+41.86, +44.19] |
| es | ersatz,opus100,ud | 39.24 | 0.60 | +38.65 | [+37.56, +39.74] |
| fr | ersatz,opus100,ud | 42.14 | 1.23 | +40.92 | [+39.02, +42.76] |
| it | opus100,ud | 36.17 | 0.28 | +35.89 | [+33.06, +38.78] |
| pl | ersatz,opus100,ud | 35.84 | 1.62 | +34.21 | [+33.03, +35.38] |
| ru | ersatz,opus100,ud | 38.26 | 4.04 | +34.21 | [+32.74, +35.75] |
