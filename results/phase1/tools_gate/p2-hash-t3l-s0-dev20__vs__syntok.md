# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:syntok:default:syntok-1.4.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 5.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 83.45 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 69.93 |
| difference A-B (points) | +13.52 |
| percentile 95% CI (points) | [+13.17, +14.09] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.61 | 67.71 | -4.10 | [-5.08, +1.97] |
| de | opus100,ud | 84.69 | 83.32 | +1.37 | [+0.29, +2.52] |
| el | opus100,ud | 92.86 | 93.93 | -1.06 | [-2.45, +0.37] |
| en | opus100,ud | 92.61 | 90.84 | +1.77 | [+0.95, +2.62] |
| es | opus100,ud | 90.96 | 93.14 | -2.18 | [-3.12, -1.29] |
| fa | opus100,ud | 77.84 | 70.27 | +7.57 | [+6.33, +8.89] |
| fi | opus100,ud | 90.90 | 92.59 | -1.69 | [-2.92, -0.46] |
| fr | ud | 96.32 | 97.01 | -0.69 | [-1.55, +0.16] |
| he | opus100,ud | 89.57 | 91.34 | -1.77 | [-3.36, -0.39] |
| hi | ersatz,opus100,ud | 79.42 | 26.05 | +53.36 | [+52.28, +54.47] |
| it | opus100,ud | 90.06 | 87.93 | +2.13 | [+0.54, +3.83] |
| ja | ersatz,opus100,ud | 78.87 | 0.00 | +78.87 | [+77.98, +79.76] |
| ko | opus100,ud | 86.88 | 74.80 | +12.08 | [+10.96, +13.23] |
| pl | ersatz,opus100,ud | 88.89 | 92.27 | -3.38 | [-3.94, -2.79] |
| ru | ud | 57.80 | 46.64 | +11.16 | [+5.92, +16.78] |
| ta | ersatz,opus100,ud | 76.64 | 76.06 | +0.58 | [-1.01, +2.25] |
| th | opus100 | 67.14 | 27.10 | +40.04 | [+37.10, +42.92] |
| tr | opus100,ud | 93.54 | 95.06 | -1.52 | [-2.32, -0.77] |
| vi | opus100,ud | 87.89 | 92.47 | -4.59 | [-5.66, -3.52] |
| zh | opus100,ud | 82.45 | 0.09 | +82.36 | [+81.17, +83.54] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 48.71 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 1.15 |
| difference A-B (points) | +47.56 |
| percentile 95% CI (points) | [+47.16, +48.36] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.31 | 3.64 | +30.67 | [+28.14, +41.44] |
| de | opus100,ud | 46.86 | 0.17 | +46.68 | [+45.01, +48.35] |
| el | opus100,ud | 47.14 | 0.00 | +47.14 | [+44.89, +49.37] |
| en | opus100,ud | 48.96 | 0.00 | +48.96 | [+47.25, +50.74] |
| es | opus100,ud | 39.18 | 0.00 | +39.18 | [+37.80, +40.54] |
| fa | opus100,ud | 62.28 | 2.52 | +59.75 | [+58.22, +61.27] |
| fi | opus100,ud | 40.99 | 0.00 | +40.99 | [+39.37, +42.63] |
| fr | ud | 45.09 | 0.00 | +45.09 | [+42.89, +47.26] |
| he | opus100,ud | 41.89 | 1.73 | +40.16 | [+38.19, +42.20] |
| hi | ersatz,opus100,ud | 69.29 | 1.61 | +67.69 | [+66.74, +68.68] |
| it | opus100,ud | 36.94 | 0.11 | +36.83 | [+34.62, +39.07] |
| ja | ersatz,opus100,ud | 57.35 | 0.00 | +57.35 | [+55.81, +58.90] |
| ko | opus100,ud | 81.82 | 3.94 | +77.88 | [+76.62, +79.10] |
| pl | ersatz,opus100,ud | 37.19 | 0.02 | +37.16 | [+36.15, +38.13] |
| ru | ud | 35.66 | 0.00 | +35.66 | [+33.06, +38.33] |
| ta | ersatz,opus100,ud | 65.91 | 4.81 | +61.10 | [+57.53, +64.99] |
| th | opus100 | 63.17 | 4.18 | +58.98 | [+57.05, +60.96] |
| tr | opus100,ud | 56.36 | 0.16 | +56.20 | [+54.29, +58.17] |
| vi | opus100,ud | 34.93 | 0.06 | +34.87 | [+33.22, +36.52] |
| zh | opus100,ud | 28.86 | 0.00 | +28.86 | [+26.74, +30.93] |
