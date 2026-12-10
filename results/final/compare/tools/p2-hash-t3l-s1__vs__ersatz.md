# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1 vs tool:ersatz:default:ersatz-1.0.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 3.0s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 89.01 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 90.79 |
| difference A-B (points) | -1.78 |
| percentile 95% CI (points) | [-2.17, -1.39] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 84.65 | 86.91 | -2.26 | [-3.79, -1.03] |
| en | ersatz,opus100,ud | 90.65 | 92.48 | -1.83 | [-2.55, -1.09] |
| es | ersatz,opus100,ud | 93.31 | 94.45 | -1.14 | [-1.71, -0.56] |
| fr | ersatz,opus100,ud | 91.81 | 92.78 | -0.97 | [-1.80, -0.18] |
| it | opus100,ud | 89.67 | 91.24 | -1.57 | [-3.16, -0.05] |
| pl | ersatz,opus100,ud | 90.36 | 93.03 | -2.67 | [-3.64, -1.67] |
| ru | ersatz,opus100,ud | 80.12 | 79.62 | +0.50 | [-1.05, +2.11] |
| tr | ersatz,opus100,ud | 91.53 | 95.84 | -4.31 | [-4.93, -3.69] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 42.36 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 0.39 |
| difference A-B (points) | +41.96 |
| percentile 95% CI (points) | [+41.46, +42.49] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.33 | 0.34 | +40.99 | [+39.78, +42.25] |
| en | ersatz,opus100,ud | 43.63 | 0.04 | +43.59 | [+42.51, +44.70] |
| es | ersatz,opus100,ud | 39.74 | 0.84 | +38.90 | [+37.89, +39.88] |
| fr | ersatz,opus100,ud | 40.87 | 0.64 | +40.23 | [+38.68, +41.78] |
| it | opus100,ud | 36.39 | 0.66 | +35.74 | [+33.32, +38.44] |
| pl | ersatz,opus100,ud | 37.21 | 0.14 | +37.06 | [+35.97, +38.18] |
| ru | ersatz,opus100,ud | 37.16 | 0.23 | +36.93 | [+35.70, +38.24] |
| tr | ersatz,opus100,ud | 62.52 | 0.26 | +62.26 | [+60.94, +63.56] |
