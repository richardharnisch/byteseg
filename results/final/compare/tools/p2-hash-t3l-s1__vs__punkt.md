# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1 vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 6.0s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 89.62 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.36 |
| difference A-B (points) | -1.74 |
| percentile 95% CI (points) | [-1.98, -1.49] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 88.62 | 90.75 | -2.14 | [-2.84, -1.48] |
| da | opus100,ud | 89.90 | 92.21 | -2.31 | [-3.51, -1.05] |
| de | ersatz,opus100,ud | 84.65 | 87.00 | -2.34 | [-3.87, -1.11] |
| el | opus100,ud | 91.79 | 88.84 | +2.95 | [+1.64, +4.31] |
| en | ersatz,opus100,ud | 90.65 | 92.44 | -1.79 | [-2.49, -1.08] |
| es | ersatz,opus100,ud | 93.31 | 94.92 | -1.61 | [-2.16, -1.07] |
| et | ersatz,opus100,ud | 87.56 | 92.06 | -4.51 | [-5.53, -3.44] |
| fi | ersatz,opus100,ud | 90.67 | 94.02 | -3.35 | [-4.13, -2.56] |
| fr | ersatz,opus100,ud | 91.81 | 91.15 | +0.66 | [-0.30, +1.63] |
| it | opus100,ud | 89.67 | 91.35 | -1.68 | [-3.22, -0.19] |
| ml | opus100 | 80.66 | 80.15 | +0.50 | [-0.76, +1.81] |
| nl | opus100,ud | 91.19 | 94.54 | -3.35 | [-4.67, -1.95] |
| no | opus100,ud | 95.06 | 95.20 | -0.14 | [-0.75, +0.47] |
| pl | ersatz,opus100,ud | 90.36 | 94.57 | -4.21 | [-5.02, -3.38] |
| pt | opus100,ud | 91.14 | 92.50 | -1.36 | [-2.39, -0.36] |
| ru | ersatz,opus100,ud | 80.12 | 82.88 | -2.76 | [-4.27, -1.18] |
| sl | opus100,ud | 92.30 | 94.97 | -2.68 | [-3.67, -1.54] |
| sv | opus100,ud | 91.81 | 93.17 | -1.36 | [-2.16, -0.53] |
| tr | ersatz,opus100,ud | 91.53 | 93.09 | -1.56 | [-2.24, -0.87] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 43.79 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.30 |
| difference A-B (points) | +43.49 |
| percentile 95% CI (points) | [+43.16, +43.83] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 39.89 | 0.52 | +39.37 | [+38.45, +40.32] |
| da | opus100,ud | 47.39 | 0.11 | +47.28 | [+45.43, +49.20] |
| de | ersatz,opus100,ud | 41.33 | 0.27 | +41.07 | [+39.90, +42.28] |
| el | opus100,ud | 47.55 | 0.35 | +47.20 | [+45.33, +49.09] |
| en | ersatz,opus100,ud | 43.63 | 0.07 | +43.55 | [+42.46, +44.67] |
| es | ersatz,opus100,ud | 39.74 | 0.30 | +39.44 | [+38.46, +40.40] |
| et | ersatz,opus100,ud | 33.59 | 0.22 | +33.36 | [+32.41, +34.32] |
| fi | ersatz,opus100,ud | 39.66 | 0.11 | +39.55 | [+38.48, +40.62] |
| fr | ersatz,opus100,ud | 40.87 | 0.22 | +40.66 | [+39.17, +42.13] |
| it | opus100,ud | 36.39 | 0.28 | +36.12 | [+33.67, +38.77] |
| ml | opus100 | 57.36 | 0.22 | +57.14 | [+55.17, +59.12] |
| nl | opus100,ud | 48.19 | 0.19 | +48.01 | [+46.29, +49.71] |
| no | opus100,ud | 52.92 | 0.62 | +52.30 | [+50.94, +53.65] |
| pl | ersatz,opus100,ud | 37.21 | 0.15 | +37.06 | [+35.98, +38.18] |
| pt | opus100,ud | 38.14 | 0.26 | +37.88 | [+36.45, +39.30] |
| ru | ersatz,opus100,ud | 37.16 | 1.12 | +36.04 | [+34.69, +37.41] |
| sl | opus100,ud | 38.85 | 0.39 | +38.46 | [+37.03, +39.90] |
| sv | opus100,ud | 49.67 | 0.38 | +49.28 | [+47.80, +50.74] |
| tr | ersatz,opus100,ud | 62.52 | 0.00 | +62.52 | [+61.19, +63.82] |
