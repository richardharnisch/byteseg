# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1 vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 2.7s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 89.01 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.83 |
| difference A-B (points) | -1.82 |
| percentile 95% CI (points) | [-2.16, -1.48] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 84.65 | 86.62 | -1.97 | [-3.44, -0.76] |
| en | ersatz,opus100,ud | 90.65 | 91.96 | -1.31 | [-1.98, -0.66] |
| es | ersatz,opus100,ud | 93.31 | 94.39 | -1.08 | [-1.70, -0.47] |
| fr | ersatz,opus100,ud | 91.81 | 94.00 | -2.20 | [-2.96, -1.44] |
| it | opus100,ud | 89.67 | 91.86 | -2.20 | [-3.57, -0.95] |
| pl | ersatz,opus100,ud | 90.36 | 95.81 | -5.45 | [-6.25, -4.64] |
| ru | ersatz,opus100,ud | 80.12 | 78.60 | +1.52 | [+0.27, +2.78] |
| tr | ersatz,opus100,ud | 91.53 | 93.40 | -1.87 | [-2.55, -1.19] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 42.36 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.60 |
| difference A-B (points) | +39.75 |
| percentile 95% CI (points) | [+39.20, +40.32] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.33 | 1.06 | +40.27 | [+39.08, +41.49] |
| en | ersatz,opus100,ud | 43.63 | 1.90 | +41.73 | [+40.60, +42.85] |
| es | ersatz,opus100,ud | 39.74 | 1.04 | +38.71 | [+37.70, +39.69] |
| fr | ersatz,opus100,ud | 40.87 | 1.00 | +39.87 | [+38.33, +41.38] |
| it | opus100,ud | 36.39 | 2.95 | +33.44 | [+30.92, +36.24] |
| pl | ersatz,opus100,ud | 37.21 | 0.41 | +36.79 | [+35.70, +37.91] |
| ru | ersatz,opus100,ud | 37.16 | 2.83 | +34.33 | [+32.90, +35.80] |
| tr | ersatz,opus100,ud | 62.52 | 9.63 | +52.89 | [+51.02, +54.79] |
