# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:stanza:tokenize:stanza-1.15.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 2.3s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 89.87 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 92.63 |
| difference A-B (points) | -2.76 |
| percentile 95% CI (points) | [-3.08, -2.45] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.43 | 88.14 | -2.70 | [-4.13, -1.55] |
| en | ersatz,opus100,ud | 91.61 | 94.84 | -3.23 | [-3.83, -2.61] |
| es | ersatz,opus100,ud | 93.22 | 95.46 | -2.24 | [-2.81, -1.68] |
| fr | ersatz,opus100,ud | 92.84 | 94.73 | -1.89 | [-2.68, -1.14] |
| it | opus100,ud | 90.22 | 93.17 | -2.95 | [-4.05, -1.96] |
| pl | ersatz,opus100,ud | 91.58 | 96.46 | -4.88 | [-5.56, -4.22] |
| ru | ersatz,opus100,ud | 81.82 | 85.27 | -3.45 | [-4.68, -2.17] |
| tr | ersatz,opus100,ud | 92.25 | 93.00 | -0.74 | [-1.37, -0.14] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 43.28 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 2.31 |
| difference A-B (points) | +40.97 |
| percentile 95% CI (points) | [+40.36, +41.58] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.42 | 1.32 | +42.10 | [+40.61, +43.61] |
| en | ersatz,opus100,ud | 43.86 | 0.52 | +43.34 | [+42.21, +44.46] |
| es | ersatz,opus100,ud | 40.68 | 0.38 | +40.30 | [+39.23, +41.38] |
| fr | ersatz,opus100,ud | 42.45 | 0.82 | +41.64 | [+39.89, +43.29] |
| it | opus100,ud | 37.10 | 2.69 | +34.40 | [+31.46, +37.37] |
| pl | ersatz,opus100,ud | 37.19 | 0.04 | +37.15 | [+35.93, +38.35] |
| ru | ersatz,opus100,ud | 37.84 | 2.68 | +35.16 | [+33.80, +36.58] |
| tr | ersatz,opus100,ud | 63.73 | 10.07 | +53.66 | [+51.79, +55.56] |
