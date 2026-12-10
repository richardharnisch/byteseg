# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:spacy:xx_sent_ud:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 5.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 83.45 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 69.91 |
| difference A-B (points) | +13.54 |
| percentile 95% CI (points) | [+13.21, +14.02] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.61 | 69.80 | -6.19 | [-6.74, -2.84] |
| de | opus100,ud | 84.69 | 83.79 | +0.90 | [-0.29, +2.12] |
| el | opus100,ud | 92.86 | 91.45 | +1.41 | [-0.09, +2.93] |
| en | opus100,ud | 92.61 | 91.55 | +1.06 | [+0.29, +1.81] |
| es | opus100,ud | 90.96 | 93.99 | -3.02 | [-3.92, -2.17] |
| fa | opus100,ud | 77.84 | 77.26 | +0.58 | [-0.24, +1.42] |
| fi | opus100,ud | 90.90 | 93.12 | -2.22 | [-3.19, -1.24] |
| fr | ud | 96.32 | 97.43 | -1.11 | [-2.00, -0.22] |
| he | opus100,ud | 89.57 | 91.88 | -2.31 | [-3.90, -0.90] |
| hi | ersatz,opus100,ud | 79.42 | 26.83 | +52.59 | [+51.49, +53.71] |
| it | opus100,ud | 90.06 | 88.02 | +2.04 | [+0.75, +3.38] |
| ja | ersatz,opus100,ud | 78.87 | 0.05 | +78.83 | [+77.92, +79.70] |
| ko | opus100,ud | 86.88 | 76.36 | +10.52 | [+9.42, +11.65] |
| pl | ersatz,opus100,ud | 88.89 | 92.29 | -3.40 | [-3.96, -2.81] |
| ru | ud | 57.80 | 59.51 | -1.71 | [-6.30, +3.06] |
| ta | ersatz,opus100,ud | 76.64 | 54.71 | +21.93 | [+18.51, +25.65] |
| th | opus100 | 67.14 | 21.68 | +45.46 | [+42.75, +48.16] |
| tr | opus100,ud | 93.54 | 95.10 | -1.56 | [-2.26, -0.89] |
| vi | opus100,ud | 87.89 | 93.31 | -5.42 | [-6.57, -4.34] |
| zh | opus100,ud | 82.45 | 0.00 | +82.45 | [+81.27, +83.61] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 48.71 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 1.60 |
| difference A-B (points) | +47.11 |
| percentile 95% CI (points) | [+46.70, +47.91] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.31 | 3.60 | +30.72 | [+28.22, +41.49] |
| de | opus100,ud | 46.86 | 0.06 | +46.80 | [+45.14, +48.45] |
| el | opus100,ud | 47.14 | 2.26 | +44.88 | [+42.56, +47.22] |
| en | opus100,ud | 48.96 | 0.00 | +48.96 | [+47.25, +50.74] |
| es | opus100,ud | 39.18 | 0.00 | +39.18 | [+37.80, +40.54] |
| fa | opus100,ud | 62.28 | 2.48 | +59.80 | [+58.29, +61.31] |
| fi | opus100,ud | 40.99 | 0.00 | +40.99 | [+39.37, +42.63] |
| fr | ud | 45.09 | 0.00 | +45.09 | [+42.89, +47.26] |
| he | opus100,ud | 41.89 | 1.77 | +40.13 | [+38.13, +42.18] |
| hi | ersatz,opus100,ud | 69.29 | 1.58 | +67.71 | [+66.77, +68.70] |
| it | opus100,ud | 36.94 | 0.06 | +36.89 | [+34.68, +39.12] |
| ja | ersatz,opus100,ud | 57.35 | 0.00 | +57.35 | [+55.81, +58.90] |
| ko | opus100,ud | 81.82 | 7.83 | +73.99 | [+72.49, +75.51] |
| pl | ersatz,opus100,ud | 37.19 | 0.05 | +37.14 | [+36.12, +38.11] |
| ru | ud | 35.66 | 1.85 | +33.81 | [+31.05, +36.64] |
| ta | ersatz,opus100,ud | 65.91 | 4.46 | +61.45 | [+58.15, +65.12] |
| th | opus100 | 63.17 | 4.24 | +58.92 | [+56.74, +61.14] |
| tr | opus100,ud | 56.36 | 0.00 | +56.36 | [+54.47, +58.31] |
| vi | opus100,ud | 34.93 | 1.82 | +33.12 | [+31.43, +34.77] |
| zh | opus100,ud | 28.86 | 0.00 | +28.86 | [+26.74, +30.93] |
