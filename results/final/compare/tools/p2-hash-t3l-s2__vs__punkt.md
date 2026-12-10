# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2 vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.8s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 90.18 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.36 |
| difference A-B (points) | -1.18 |
| percentile 95% CI (points) | [-1.41, -0.94] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 88.95 | 90.75 | -1.80 | [-2.47, -1.16] |
| da | opus100,ud | 91.20 | 92.21 | -1.01 | [-2.20, +0.23] |
| de | ersatz,opus100,ud | 85.20 | 87.00 | -1.80 | [-3.31, -0.60] |
| el | opus100,ud | 92.23 | 88.84 | +3.38 | [+2.00, +4.79] |
| en | ersatz,opus100,ud | 90.95 | 92.44 | -1.49 | [-2.16, -0.79] |
| es | ersatz,opus100,ud | 93.59 | 94.92 | -1.33 | [-1.87, -0.80] |
| et | ersatz,opus100,ud | 87.89 | 92.06 | -4.18 | [-5.13, -3.16] |
| fi | ersatz,opus100,ud | 90.96 | 94.02 | -3.06 | [-3.77, -2.33] |
| fr | ersatz,opus100,ud | 92.45 | 91.15 | +1.31 | [+0.35, +2.28] |
| it | opus100,ud | 90.41 | 91.35 | -0.94 | [-2.17, +0.20] |
| ml | opus100 | 81.29 | 80.15 | +1.14 | [-0.11, +2.41] |
| nl | opus100,ud | 91.21 | 94.54 | -3.33 | [-4.55, -1.97] |
| no | opus100,ud | 95.48 | 95.20 | +0.29 | [-0.28, +0.86] |
| pl | ersatz,opus100,ud | 90.98 | 94.57 | -3.59 | [-4.37, -2.81] |
| pt | opus100,ud | 91.58 | 92.50 | -0.92 | [-1.97, +0.09] |
| ru | ersatz,opus100,ud | 82.02 | 82.88 | -0.86 | [-2.34, +0.70] |
| sl | opus100,ud | 92.59 | 94.97 | -2.39 | [-3.44, -1.08] |
| sv | opus100,ud | 92.31 | 93.17 | -0.86 | [-1.64, -0.07] |
| tr | ersatz,opus100,ud | 92.12 | 93.09 | -0.97 | [-1.62, -0.32] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 44.03 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.30 |
| difference A-B (points) | +43.73 |
| percentile 95% CI (points) | [+43.36, +44.09] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 39.40 | 0.52 | +38.88 | [+37.84, +39.89] |
| da | opus100,ud | 47.71 | 0.11 | +47.60 | [+45.52, +49.72] |
| de | ersatz,opus100,ud | 43.50 | 0.27 | +43.23 | [+41.91, +44.54] |
| el | opus100,ud | 48.82 | 0.35 | +48.47 | [+46.42, +50.61] |
| en | ersatz,opus100,ud | 43.56 | 0.07 | +43.48 | [+42.36, +44.59] |
| es | ersatz,opus100,ud | 39.24 | 0.30 | +38.94 | [+37.87, +40.04] |
| et | ersatz,opus100,ud | 33.11 | 0.22 | +32.88 | [+31.82, +33.95] |
| fi | ersatz,opus100,ud | 40.10 | 0.11 | +39.99 | [+38.85, +41.12] |
| fr | ersatz,opus100,ud | 42.14 | 0.22 | +41.93 | [+40.32, +43.55] |
| it | opus100,ud | 36.17 | 0.28 | +35.89 | [+33.06, +38.79] |
| ml | opus100 | 56.50 | 0.22 | +56.28 | [+54.16, +58.34] |
| nl | opus100,ud | 48.84 | 0.19 | +48.65 | [+46.66, +50.71] |
| no | opus100,ud | 53.79 | 0.62 | +53.16 | [+51.75, +54.60] |
| pl | ersatz,opus100,ud | 35.84 | 0.15 | +35.69 | [+34.55, +36.81] |
| pt | opus100,ud | 38.06 | 0.26 | +37.80 | [+36.33, +39.28] |
| ru | ersatz,opus100,ud | 38.26 | 1.12 | +37.14 | [+35.77, +38.53] |
| sl | opus100,ud | 39.00 | 0.39 | +38.61 | [+37.00, +40.23] |
| sv | opus100,ud | 49.95 | 0.38 | +49.57 | [+47.86, +51.28] |
| tr | ersatz,opus100,ud | 62.60 | 0.00 | +62.60 | [+61.29, +63.88] |
