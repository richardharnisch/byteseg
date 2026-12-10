# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1 vs tool:stanza:tokenize:stanza-1.15.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 2.8s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 89.01 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 92.63 |
| difference A-B (points) | -3.62 |
| percentile 95% CI (points) | [-3.97, -3.27] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 84.65 | 88.14 | -3.48 | [-4.95, -2.29] |
| en | ersatz,opus100,ud | 90.65 | 94.84 | -4.18 | [-4.84, -3.53] |
| es | ersatz,opus100,ud | 93.31 | 95.46 | -2.15 | [-2.72, -1.58] |
| fr | ersatz,opus100,ud | 91.81 | 94.73 | -2.92 | [-3.65, -2.21] |
| it | opus100,ud | 89.67 | 93.17 | -3.50 | [-4.84, -2.27] |
| pl | ersatz,opus100,ud | 90.36 | 96.46 | -6.10 | [-6.90, -5.29] |
| ru | ersatz,opus100,ud | 80.12 | 85.27 | -5.15 | [-6.49, -3.76] |
| tr | ersatz,opus100,ud | 91.53 | 93.00 | -1.47 | [-2.15, -0.80] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 42.36 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 2.31 |
| difference A-B (points) | +40.04 |
| percentile 95% CI (points) | [+39.50, +40.61] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.33 | 1.32 | +40.02 | [+38.75, +41.33] |
| en | ersatz,opus100,ud | 43.63 | 0.52 | +43.11 | [+42.01, +44.21] |
| es | ersatz,opus100,ud | 39.74 | 0.38 | +39.36 | [+38.38, +40.34] |
| fr | ersatz,opus100,ud | 40.87 | 0.82 | +40.05 | [+38.43, +41.67] |
| it | opus100,ud | 36.39 | 2.69 | +33.70 | [+31.23, +36.45] |
| pl | ersatz,opus100,ud | 37.21 | 0.04 | +37.17 | [+36.10, +38.26] |
| ru | ersatz,opus100,ud | 37.16 | 2.68 | +34.49 | [+33.09, +35.91] |
| tr | ersatz,opus100,ud | 62.52 | 10.07 | +52.45 | [+50.58, +54.37] |
