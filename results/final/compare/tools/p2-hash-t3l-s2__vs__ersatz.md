# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2 vs tool:ersatz:default:ersatz-1.0.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 89.71 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 90.79 |
| difference A-B (points) | -1.08 |
| percentile 95% CI (points) | [-1.45, -0.71] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.20 | 86.91 | -1.72 | [-3.22, -0.50] |
| en | ersatz,opus100,ud | 90.95 | 92.48 | -1.53 | [-2.24, -0.79] |
| es | ersatz,opus100,ud | 93.59 | 94.45 | -0.85 | [-1.42, -0.29] |
| fr | ersatz,opus100,ud | 92.45 | 92.78 | -0.32 | [-1.12, +0.45] |
| it | opus100,ud | 90.41 | 91.24 | -0.83 | [-2.17, +0.46] |
| pl | ersatz,opus100,ud | 90.98 | 93.03 | -2.05 | [-2.94, -1.14] |
| ru | ersatz,opus100,ud | 82.02 | 79.62 | +2.40 | [+0.88, +4.00] |
| tr | ersatz,opus100,ud | 92.12 | 95.84 | -3.73 | [-4.30, -3.16] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 42.66 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 0.39 |
| difference A-B (points) | +42.27 |
| percentile 95% CI (points) | [+41.71, +42.82] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.50 | 0.34 | +43.16 | [+41.81, +44.52] |
| en | ersatz,opus100,ud | 43.56 | 0.04 | +43.52 | [+42.41, +44.63] |
| es | ersatz,opus100,ud | 39.24 | 0.84 | +38.40 | [+37.34, +39.47] |
| fr | ersatz,opus100,ud | 42.14 | 0.64 | +41.50 | [+39.79, +43.20] |
| it | opus100,ud | 36.17 | 0.66 | +35.51 | [+32.67, +38.42] |
| pl | ersatz,opus100,ud | 35.84 | 0.14 | +35.69 | [+34.54, +36.82] |
| ru | ersatz,opus100,ud | 38.26 | 0.23 | +38.02 | [+36.76, +39.34] |
| tr | ersatz,opus100,ud | 62.60 | 0.26 | +62.34 | [+61.01, +63.63] |
