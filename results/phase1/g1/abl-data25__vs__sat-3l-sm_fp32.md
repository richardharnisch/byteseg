# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25/export) | 83.85 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -5.70 |
| percentile 95% CI (points) | [-5.96, -5.42] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.00 | 71.65 | -6.65 | [-7.49, -5.27] |
| de | opus100,ud | 86.51 | 93.11 | -6.60 | [-7.45, -5.75] |
| el | opus100,ud | 94.93 | 97.31 | -2.37 | [-3.12, -1.70] |
| en | opus100,ud | 92.56 | 95.69 | -3.13 | [-3.85, -2.45] |
| es | opus100,ud | 92.14 | 96.46 | -4.31 | [-4.95, -3.70] |
| fa | opus100,ud | 78.01 | 80.07 | -2.06 | [-2.72, -1.39] |
| fi | opus100,ud | 92.58 | 96.24 | -3.66 | [-4.50, -2.90] |
| fr | ud | 95.32 | 99.44 | -4.11 | [-4.86, -3.36] |
| he | opus100,ud | 89.74 | 93.05 | -3.31 | [-4.69, -2.04] |
| hi | ersatz,opus100,ud | 79.67 | 87.52 | -7.85 | [-8.53, -7.17] |
| it | opus100,ud | 89.63 | 94.97 | -5.33 | [-6.45, -4.25] |
| ja | ersatz,opus100,ud | 77.70 | 87.48 | -9.78 | [-10.70, -8.88] |
| ko | opus100,ud | 84.17 | 89.59 | -5.42 | [-6.25, -4.62] |
| pl | ersatz,opus100,ud | 89.79 | 96.16 | -6.38 | [-6.90, -5.86] |
| ru | ud | 60.43 | 70.18 | -9.75 | [-13.21, -6.43] |
| ta | ersatz,opus100,ud | 77.32 | 88.72 | -11.39 | [-13.02, -9.80] |
| th | opus100 | 67.73 | 73.98 | -6.25 | [-7.55, -4.96] |
| tr | opus100,ud | 94.04 | 96.39 | -2.35 | [-2.90, -1.82] |
| vi | opus100,ud | 87.30 | 95.93 | -8.63 | [-9.56, -7.73] |
| zh | opus100,ud | 82.50 | 87.21 | -4.71 | [-5.79, -3.59] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-data25/export) | 20.03 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -44.56 |
| percentile 95% CI (points) | [-45.26, -44.05] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 12.28 | 51.81 | -39.53 | [-46.83, -36.12] |
| de | opus100,ud | 7.77 | 69.41 | -61.64 | [-63.55, -59.69] |
| el | opus100,ud | 6.55 | 65.27 | -58.72 | [-61.41, -55.99] |
| en | opus100,ud | 4.15 | 68.66 | -64.51 | [-66.19, -62.80] |
| es | opus100,ud | 3.42 | 61.43 | -58.02 | [-59.70, -56.36] |
| fa | opus100,ud | 35.76 | 71.72 | -35.96 | [-37.90, -34.00] |
| fi | opus100,ud | 4.33 | 65.55 | -61.22 | [-62.97, -59.43] |
| fr | ud | 3.71 | 67.79 | -64.09 | [-66.19, -61.94] |
| he | opus100,ud | 20.94 | 62.38 | -41.45 | [-44.46, -38.44] |
| hi | ersatz,opus100,ud | 48.06 | 77.56 | -29.51 | [-30.74, -28.28] |
| it | opus100,ud | 5.78 | 58.22 | -52.45 | [-55.40, -49.38] |
| ja | ersatz,opus100,ud | 33.32 | 75.56 | -42.24 | [-44.13, -40.41] |
| ko | opus100,ud | 71.86 | 86.25 | -14.39 | [-15.42, -13.34] |
| pl | ersatz,opus100,ud | 7.17 | 61.01 | -53.84 | [-55.14, -52.55] |
| ru | ud | 19.87 | 52.07 | -32.20 | [-35.73, -28.72] |
| ta | ersatz,opus100,ud | 52.05 | 78.78 | -26.73 | [-30.80, -23.14] |
| th | opus100 | 24.97 | 48.26 | -23.28 | [-25.50, -20.99] |
| tr | opus100,ud | 21.52 | 64.60 | -43.08 | [-45.89, -40.26] |
| vi | opus100,ud | 6.42 | 50.81 | -44.40 | [-46.37, -42.42] |
| zh | opus100,ud | 10.68 | 54.67 | -43.99 | [-46.24, -41.64] |
