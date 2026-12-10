# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:blingfire:default:blingfire-0.1.8

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.6s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 83.45 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 77.18 |
| difference A-B (points) | +6.27 |
| percentile 95% CI (points) | [+5.93, +6.81] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.61 | 71.45 | -7.84 | [-8.41, -3.09] |
| de | opus100,ud | 84.69 | 79.52 | +5.17 | [+3.78, +6.63] |
| el | opus100,ud | 92.86 | 89.38 | +3.49 | [+1.94, +5.06] |
| en | opus100,ud | 92.61 | 91.66 | +0.94 | [+0.08, +1.80] |
| es | opus100,ud | 90.96 | 92.95 | -1.99 | [-3.04, -0.96] |
| fa | opus100,ud | 77.84 | 76.92 | +0.91 | [+0.03, +1.83] |
| fi | opus100,ud | 90.90 | 91.57 | -0.67 | [-1.81, +0.44] |
| fr | ud | 96.32 | 96.52 | -0.20 | [-1.06, +0.67] |
| he | opus100,ud | 89.57 | 91.73 | -2.16 | [-3.72, -0.82] |
| hi | ersatz,opus100,ud | 79.42 | 25.75 | +53.67 | [+52.59, +54.76] |
| it | opus100,ud | 90.06 | 87.47 | +2.59 | [+0.82, +4.36] |
| ja | ersatz,opus100,ud | 78.87 | 67.63 | +11.24 | [+10.22, +12.29] |
| ko | opus100,ud | 86.88 | 74.96 | +11.92 | [+10.78, +13.06] |
| pl | ersatz,opus100,ud | 88.89 | 92.03 | -3.13 | [-3.73, -2.51] |
| ru | ud | 57.80 | 43.87 | +13.93 | [+8.35, +19.77] |
| ta | ersatz,opus100,ud | 76.64 | 77.54 | -0.89 | [-2.17, +0.34] |
| th | opus100 | 67.14 | 26.37 | +40.77 | [+37.88, +43.65] |
| tr | opus100,ud | 93.54 | 93.23 | +0.32 | [-0.61, +1.23] |
| vi | opus100,ud | 87.89 | 92.16 | -4.27 | [-5.48, -3.09] |
| zh | opus100,ud | 82.45 | 80.93 | +1.53 | [+0.49, +2.57] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 48.71 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 1.27 |
| difference A-B (points) | +47.44 |
| percentile 95% CI (points) | [+47.04, +48.25] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.31 | 3.66 | +30.65 | [+28.14, +41.43] |
| de | opus100,ud | 46.86 | 0.06 | +46.80 | [+45.15, +48.45] |
| el | opus100,ud | 47.14 | 0.00 | +47.14 | [+44.89, +49.37] |
| en | opus100,ud | 48.96 | 0.00 | +48.96 | [+47.25, +50.74] |
| es | opus100,ud | 39.18 | 0.06 | +39.12 | [+37.74, +40.48] |
| fa | opus100,ud | 62.28 | 2.47 | +59.81 | [+58.28, +61.31] |
| fi | opus100,ud | 40.99 | 0.00 | +40.99 | [+39.37, +42.63] |
| fr | ud | 45.09 | 0.00 | +45.09 | [+42.89, +47.26] |
| he | opus100,ud | 41.89 | 1.83 | +40.06 | [+38.08, +42.11] |
| hi | ersatz,opus100,ud | 69.29 | 1.73 | +67.57 | [+66.62, +68.54] |
| it | opus100,ud | 36.94 | 0.00 | +36.94 | [+34.74, +39.17] |
| ja | ersatz,opus100,ud | 57.35 | 0.00 | +57.35 | [+55.81, +58.90] |
| ko | opus100,ud | 81.82 | 4.46 | +77.36 | [+76.08, +78.62] |
| pl | ersatz,opus100,ud | 37.19 | 0.00 | +37.19 | [+36.17, +38.16] |
| ru | ud | 35.66 | 0.00 | +35.66 | [+33.06, +38.33] |
| ta | ersatz,opus100,ud | 65.91 | 4.23 | +61.68 | [+58.09, +65.58] |
| th | opus100 | 63.17 | 6.86 | +56.30 | [+54.15, +58.49] |
| tr | opus100,ud | 56.36 | 0.00 | +56.36 | [+54.47, +58.31] |
| vi | opus100,ud | 34.93 | 0.00 | +34.93 | [+33.28, +36.59] |
| zh | opus100,ud | 28.86 | 0.00 | +28.86 | [+26.74, +30.93] |
