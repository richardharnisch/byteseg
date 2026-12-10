# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2 vs tool:stanza:tokenize:stanza-1.15.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 89.71 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 92.63 |
| difference A-B (points) | -2.92 |
| percentile 95% CI (points) | [-3.25, -2.59] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.20 | 88.14 | -2.94 | [-4.39, -1.78] |
| en | ersatz,opus100,ud | 90.95 | 94.84 | -3.88 | [-4.50, -3.28] |
| es | ersatz,opus100,ud | 93.59 | 95.46 | -1.87 | [-2.42, -1.31] |
| fr | ersatz,opus100,ud | 92.45 | 94.73 | -2.28 | [-2.97, -1.59] |
| it | opus100,ud | 90.41 | 93.17 | -2.76 | [-3.91, -1.68] |
| pl | ersatz,opus100,ud | 90.98 | 96.46 | -5.49 | [-6.25, -4.74] |
| ru | ersatz,opus100,ud | 82.02 | 85.27 | -3.25 | [-4.56, -1.90] |
| tr | ersatz,opus100,ud | 92.12 | 93.00 | -0.88 | [-1.50, -0.29] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 42.66 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 2.31 |
| difference A-B (points) | +40.35 |
| percentile 95% CI (points) | [+39.75, +40.95] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.50 | 1.32 | +42.18 | [+40.79, +43.58] |
| en | ersatz,opus100,ud | 43.56 | 0.52 | +43.04 | [+41.91, +44.15] |
| es | ersatz,opus100,ud | 39.24 | 0.38 | +38.86 | [+37.78, +39.94] |
| fr | ersatz,opus100,ud | 42.14 | 0.82 | +41.33 | [+39.56, +43.08] |
| it | opus100,ud | 36.17 | 2.69 | +33.47 | [+30.61, +36.42] |
| pl | ersatz,opus100,ud | 35.84 | 0.04 | +35.80 | [+34.64, +36.92] |
| ru | ersatz,opus100,ud | 38.26 | 2.68 | +35.58 | [+34.21, +37.05] |
| tr | ersatz,opus100,ud | 62.60 | 10.07 | +52.53 | [+50.54, +54.51] |
