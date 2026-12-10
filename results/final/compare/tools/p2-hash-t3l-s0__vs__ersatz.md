# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:ersatz:default:ersatz-1.0.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 2.3s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 89.87 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 90.79 |
| difference A-B (points) | -0.92 |
| percentile 95% CI (points) | [-1.28, -0.56] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.43 | 86.91 | -1.48 | [-2.94, -0.28] |
| en | ersatz,opus100,ud | 91.61 | 92.48 | -0.87 | [-1.53, -0.18] |
| es | ersatz,opus100,ud | 93.22 | 94.45 | -1.22 | [-1.80, -0.65] |
| fr | ersatz,opus100,ud | 92.84 | 92.78 | +0.07 | [-0.80, +0.86] |
| it | opus100,ud | 90.22 | 91.24 | -1.02 | [-2.48, +0.43] |
| pl | ersatz,opus100,ud | 91.58 | 93.03 | -1.45 | [-2.33, -0.56] |
| ru | ersatz,opus100,ud | 81.82 | 79.62 | +2.20 | [+0.74, +3.71] |
| tr | ersatz,opus100,ud | 92.25 | 95.84 | -3.59 | [-4.16, -3.00] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 43.28 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 0.39 |
| difference A-B (points) | +42.89 |
| percentile 95% CI (points) | [+42.33, +43.46] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.42 | 0.34 | +43.07 | [+41.64, +44.55] |
| en | ersatz,opus100,ud | 43.86 | 0.04 | +43.82 | [+42.72, +44.94] |
| es | ersatz,opus100,ud | 40.68 | 0.84 | +39.84 | [+38.79, +40.92] |
| fr | ersatz,opus100,ud | 42.45 | 0.64 | +41.81 | [+40.22, +43.36] |
| it | opus100,ud | 37.10 | 0.66 | +36.44 | [+33.53, +39.38] |
| pl | ersatz,opus100,ud | 37.19 | 0.14 | +37.04 | [+35.83, +38.24] |
| ru | ersatz,opus100,ud | 37.84 | 0.23 | +37.60 | [+36.34, +38.91] |
| tr | ersatz,opus100,ud | 63.73 | 0.26 | +63.47 | [+62.19, +64.76] |
