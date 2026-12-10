# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 4.7s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 90.39 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.36 |
| difference A-B (points) | -0.97 |
| percentile 95% CI (points) | [-1.20, -0.73] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 88.90 | 90.75 | -1.86 | [-2.61, -1.16] |
| da | opus100,ud | 91.39 | 92.21 | -0.82 | [-1.99, +0.31] |
| de | ersatz,opus100,ud | 85.43 | 87.00 | -1.56 | [-3.04, -0.37] |
| el | opus100,ud | 92.61 | 88.84 | +3.77 | [+2.42, +5.16] |
| en | ersatz,opus100,ud | 91.61 | 92.44 | -0.83 | [-1.45, -0.19] |
| es | ersatz,opus100,ud | 93.22 | 94.92 | -1.70 | [-2.25, -1.16] |
| et | ersatz,opus100,ud | 88.30 | 92.06 | -3.76 | [-4.68, -2.79] |
| fi | ersatz,opus100,ud | 90.52 | 94.02 | -3.49 | [-4.27, -2.72] |
| fr | ersatz,opus100,ud | 92.84 | 91.15 | +1.70 | [+0.78, +2.59] |
| it | opus100,ud | 90.22 | 91.35 | -1.13 | [-2.49, +0.19] |
| ml | opus100 | 80.70 | 80.15 | +0.54 | [-0.68, +1.78] |
| nl | opus100,ud | 92.06 | 94.54 | -2.48 | [-3.76, -1.14] |
| no | opus100,ud | 95.85 | 95.20 | +0.65 | [+0.10, +1.21] |
| pl | ersatz,opus100,ud | 91.58 | 94.57 | -2.99 | [-3.66, -2.31] |
| pt | opus100,ud | 92.01 | 92.50 | -0.49 | [-1.52, +0.49] |
| ru | ersatz,opus100,ud | 81.82 | 82.88 | -1.07 | [-2.43, +0.41] |
| sl | opus100,ud | 93.53 | 94.97 | -1.44 | [-2.44, -0.17] |
| sv | opus100,ud | 92.60 | 93.17 | -0.57 | [-1.42, +0.38] |
| tr | ersatz,opus100,ud | 92.25 | 93.09 | -0.84 | [-1.47, -0.18] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 44.20 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.30 |
| difference A-B (points) | +43.90 |
| percentile 95% CI (points) | [+43.54, +44.26] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 40.12 | 0.52 | +39.60 | [+38.58, +40.59] |
| da | opus100,ud | 47.91 | 0.11 | +47.80 | [+45.77, +49.90] |
| de | ersatz,opus100,ud | 43.42 | 0.27 | +43.15 | [+41.73, +44.59] |
| el | opus100,ud | 47.03 | 0.35 | +46.68 | [+44.63, +48.72] |
| en | ersatz,opus100,ud | 43.86 | 0.07 | +43.79 | [+42.68, +44.91] |
| es | ersatz,opus100,ud | 40.68 | 0.30 | +40.38 | [+39.31, +41.46] |
| et | ersatz,opus100,ud | 33.74 | 0.22 | +33.51 | [+32.48, +34.54] |
| fi | ersatz,opus100,ud | 39.98 | 0.11 | +39.87 | [+38.71, +41.03] |
| fr | ersatz,opus100,ud | 42.45 | 0.22 | +42.24 | [+40.69, +43.74] |
| it | opus100,ud | 37.10 | 0.28 | +36.82 | [+33.89, +39.79] |
| ml | opus100 | 54.55 | 0.22 | +54.32 | [+52.36, +56.27] |
| nl | opus100,ud | 49.65 | 0.19 | +49.46 | [+47.54, +51.38] |
| no | opus100,ud | 53.79 | 0.62 | +53.17 | [+51.78, +54.56] |
| pl | ersatz,opus100,ud | 37.19 | 0.15 | +37.04 | [+35.81, +38.24] |
| pt | opus100,ud | 37.15 | 0.26 | +36.89 | [+35.35, +38.41] |
| ru | ersatz,opus100,ud | 37.84 | 1.12 | +36.72 | [+35.37, +38.08] |
| sl | opus100,ud | 38.96 | 0.39 | +38.57 | [+36.95, +40.21] |
| sv | opus100,ud | 50.69 | 0.38 | +50.31 | [+48.60, +52.01] |
| tr | ersatz,opus100,ud | 63.73 | 0.00 | +63.73 | [+62.43, +65.02] |
