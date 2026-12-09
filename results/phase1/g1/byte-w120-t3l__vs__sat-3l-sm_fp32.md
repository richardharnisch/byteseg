# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 82.86 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -6.70 |
| percentile 95% CI (points) | [-7.09, -6.43] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.51 | 71.65 | -4.14 | [-7.54, -2.92] |
| de | opus100,ud | 87.50 | 93.11 | -5.61 | [-6.39, -4.86] |
| el | opus100,ud | 93.96 | 97.31 | -3.35 | [-4.36, -2.46] |
| en | opus100,ud | 91.34 | 95.69 | -4.35 | [-5.20, -3.55] |
| es | opus100,ud | 93.94 | 96.46 | -2.52 | [-3.12, -1.97] |
| fa | opus100,ud | 74.85 | 80.07 | -5.22 | [-6.06, -4.39] |
| fi | opus100,ud | 93.74 | 96.24 | -2.49 | [-3.19, -1.81] |
| fr | ud | 98.42 | 99.44 | -1.02 | [-1.49, -0.57] |
| he | opus100,ud | 92.40 | 93.05 | -0.65 | [-1.52, +0.17] |
| hi | ersatz,opus100,ud | 82.08 | 87.52 | -5.44 | [-6.02, -4.88] |
| it | opus100,ud | 93.26 | 94.97 | -1.71 | [-2.91, -0.17] |
| ja | ersatz,opus100,ud | 77.70 | 87.48 | -9.78 | [-10.74, -8.85] |
| ko | opus100,ud | 83.12 | 89.59 | -6.47 | [-7.32, -5.62] |
| pl | ersatz,opus100,ud | 92.09 | 96.16 | -4.07 | [-4.51, -3.64] |
| ru | ud | 58.84 | 70.18 | -11.34 | [-15.44, -7.45] |
| ta | ersatz,opus100,ud | 79.88 | 88.72 | -8.83 | [-10.11, -7.69] |
| th | opus100 | 21.61 | 73.98 | -52.37 | [-54.88, -49.91] |
| tr | opus100,ud | 94.49 | 96.39 | -1.90 | [-2.42, -1.40] |
| vi | opus100,ud | 93.73 | 95.93 | -2.20 | [-2.82, -1.58] |
| zh | opus100,ud | 86.66 | 87.21 | -0.55 | [-1.45, +0.43] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 18.06 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -46.53 |
| percentile 95% CI (points) | [-47.37, -46.02] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 2.46 | 51.81 | -49.35 | [-60.19, -44.95] |
| de | opus100,ud | 7.74 | 69.41 | -61.67 | [-63.82, -59.44] |
| el | opus100,ud | 6.80 | 65.27 | -58.47 | [-61.68, -54.96] |
| en | opus100,ud | 2.95 | 68.66 | -65.70 | [-67.32, -64.08] |
| es | opus100,ud | 2.80 | 61.43 | -58.64 | [-60.22, -57.04] |
| fa | opus100,ud | 33.39 | 71.72 | -38.33 | [-40.34, -36.38] |
| fi | opus100,ud | 4.51 | 65.55 | -61.04 | [-62.81, -59.27] |
| fr | ud | 4.07 | 67.79 | -63.72 | [-65.82, -61.64] |
| he | opus100,ud | 3.33 | 62.38 | -59.05 | [-61.30, -56.73] |
| hi | ersatz,opus100,ud | 63.99 | 77.56 | -13.57 | [-14.58, -12.58] |
| it | opus100,ud | 3.50 | 58.22 | -54.73 | [-57.58, -51.78] |
| ja | ersatz,opus100,ud | 37.63 | 75.56 | -37.93 | [-39.90, -35.99] |
| ko | opus100,ud | 74.39 | 86.25 | -11.86 | [-12.88, -10.87] |
| pl | ersatz,opus100,ud | 2.71 | 61.01 | -58.30 | [-59.39, -57.20] |
| ru | ud | 7.18 | 52.07 | -44.89 | [-48.75, -40.95] |
| ta | ersatz,opus100,ud | 60.43 | 78.78 | -18.35 | [-20.35, -16.32] |
| th | opus100 | 4.12 | 48.26 | -44.13 | [-46.62, -41.58] |
| tr | opus100,ud | 29.43 | 64.60 | -35.17 | [-37.53, -32.89] |
| vi | opus100,ud | 8.20 | 50.81 | -42.61 | [-44.67, -40.65] |
| zh | opus100,ud | 1.50 | 54.67 | -53.17 | [-55.17, -51.18] |
