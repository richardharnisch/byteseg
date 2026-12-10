# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2 vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 89.71 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.83 |
| difference A-B (points) | -1.12 |
| percentile 95% CI (points) | [-1.45, -0.79] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.20 | 86.62 | -1.42 | [-2.91, -0.22] |
| en | ersatz,opus100,ud | 90.95 | 91.96 | -1.01 | [-1.60, -0.42] |
| es | ersatz,opus100,ud | 93.59 | 94.39 | -0.80 | [-1.39, -0.21] |
| fr | ersatz,opus100,ud | 92.45 | 94.00 | -1.55 | [-2.30, -0.83] |
| it | opus100,ud | 90.41 | 91.86 | -1.45 | [-2.64, -0.39] |
| pl | ersatz,opus100,ud | 90.98 | 95.81 | -4.84 | [-5.58, -4.11] |
| ru | ersatz,opus100,ud | 82.02 | 78.60 | +3.42 | [+2.17, +4.66] |
| tr | ersatz,opus100,ud | 92.12 | 93.40 | -1.28 | [-1.90, -0.68] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 42.66 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.60 |
| difference A-B (points) | +40.06 |
| percentile 95% CI (points) | [+39.48, +40.67] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.50 | 1.06 | +42.44 | [+41.12, +43.73] |
| en | ersatz,opus100,ud | 43.56 | 1.90 | +41.66 | [+40.52, +42.81] |
| es | ersatz,opus100,ud | 39.24 | 1.04 | +38.21 | [+37.11, +39.31] |
| fr | ersatz,opus100,ud | 42.14 | 1.00 | +41.14 | [+39.45, +42.83] |
| it | opus100,ud | 36.17 | 2.95 | +33.22 | [+30.32, +36.23] |
| pl | ersatz,opus100,ud | 35.84 | 0.41 | +35.42 | [+34.25, +36.56] |
| ru | ersatz,opus100,ud | 38.26 | 2.83 | +35.42 | [+34.01, +36.88] |
| tr | ersatz,opus100,ud | 62.60 | 9.63 | +52.97 | [+51.04, +54.94] |
