# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 2.3s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 89.87 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.83 |
| difference A-B (points) | -0.96 |
| percentile 95% CI (points) | [-1.28, -0.65] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.43 | 86.62 | -1.19 | [-2.63, +0.00] |
| en | ersatz,opus100,ud | 91.61 | 91.96 | -0.35 | [-0.94, +0.23] |
| es | ersatz,opus100,ud | 93.22 | 94.39 | -1.17 | [-1.77, -0.57] |
| fr | ersatz,opus100,ud | 92.84 | 94.00 | -1.16 | [-1.97, -0.39] |
| it | opus100,ud | 90.22 | 91.86 | -1.64 | [-2.78, -0.60] |
| pl | ersatz,opus100,ud | 91.58 | 95.81 | -4.23 | [-4.90, -3.58] |
| ru | ersatz,opus100,ud | 81.82 | 78.60 | +3.21 | [+2.03, +4.41] |
| tr | ersatz,opus100,ud | 92.25 | 93.40 | -1.14 | [-1.76, -0.53] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 43.28 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.60 |
| difference A-B (points) | +40.68 |
| percentile 95% CI (points) | [+40.07, +41.28] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.42 | 1.06 | +42.35 | [+40.95, +43.79] |
| en | ersatz,opus100,ud | 43.86 | 1.90 | +41.96 | [+40.82, +43.10] |
| es | ersatz,opus100,ud | 40.68 | 1.04 | +39.64 | [+38.57, +40.74] |
| fr | ersatz,opus100,ud | 42.45 | 1.00 | +41.45 | [+39.89, +42.97] |
| it | opus100,ud | 37.10 | 2.95 | +34.15 | [+31.15, +37.21] |
| pl | ersatz,opus100,ud | 37.19 | 0.41 | +36.77 | [+35.55, +37.97] |
| ru | ersatz,opus100,ud | 37.84 | 2.83 | +35.00 | [+33.64, +36.41] |
| tr | ersatz,opus100,ud | 63.73 | 9.63 | +54.10 | [+52.24, +55.97] |
