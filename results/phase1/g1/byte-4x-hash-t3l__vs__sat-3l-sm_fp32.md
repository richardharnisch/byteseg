# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 85.38 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -4.18 |
| percentile 95% CI (points) | [-4.48, -3.93] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.88 | 71.65 | -4.76 | [-6.70, -3.78] |
| de | opus100,ud | 89.92 | 93.11 | -3.19 | [-3.86, -2.52] |
| el | opus100,ud | 95.88 | 97.31 | -1.43 | [-2.00, -0.85] |
| en | opus100,ud | 92.81 | 95.69 | -2.88 | [-3.64, -2.15] |
| es | opus100,ud | 94.31 | 96.46 | -2.15 | [-2.65, -1.67] |
| fa | opus100,ud | 76.72 | 80.07 | -3.35 | [-4.05, -2.68] |
| fi | opus100,ud | 94.01 | 96.24 | -2.22 | [-3.01, -1.52] |
| fr | ud | 98.73 | 99.44 | -0.71 | [-1.12, -0.33] |
| he | opus100,ud | 92.61 | 93.05 | -0.45 | [-1.42, +0.44] |
| hi | ersatz,opus100,ud | 82.83 | 87.52 | -4.69 | [-5.24, -4.14] |
| it | opus100,ud | 93.78 | 94.97 | -1.19 | [-2.33, +0.35] |
| ja | ersatz,opus100,ud | 80.77 | 87.48 | -6.71 | [-7.54, -5.89] |
| ko | opus100,ud | 86.57 | 89.59 | -3.02 | [-3.73, -2.33] |
| pl | ersatz,opus100,ud | 93.69 | 96.16 | -2.47 | [-2.83, -2.12] |
| ru | ud | 63.59 | 70.18 | -6.59 | [-10.15, -3.13] |
| ta | ersatz,opus100,ud | 80.09 | 88.72 | -8.63 | [-9.81, -7.52] |
| th | opus100 | 48.72 | 73.98 | -25.26 | [-27.57, -22.96] |
| tr | opus100,ud | 94.92 | 96.39 | -1.47 | [-1.95, -1.03] |
| vi | opus100,ud | 94.43 | 95.93 | -1.50 | [-2.08, -0.89] |
| zh | opus100,ud | 86.32 | 87.21 | -0.89 | [-1.81, +0.11] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 40.63 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -23.96 |
| percentile 95% CI (points) | [-24.71, -23.45] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.44 | 51.81 | -27.37 | [-35.22, -23.90] |
| de | opus100,ud | 46.71 | 69.41 | -22.70 | [-24.94, -20.49] |
| el | opus100,ud | 35.26 | 65.27 | -30.01 | [-33.25, -26.88] |
| en | opus100,ud | 35.15 | 68.66 | -33.51 | [-35.71, -31.39] |
| es | opus100,ud | 26.16 | 61.43 | -35.28 | [-37.17, -33.40] |
| fa | opus100,ud | 54.00 | 71.72 | -17.72 | [-19.34, -16.15] |
| fi | opus100,ud | 34.66 | 65.55 | -30.90 | [-33.09, -28.72] |
| fr | ud | 40.79 | 67.79 | -27.00 | [-29.82, -24.23] |
| he | opus100,ud | 32.83 | 62.38 | -29.55 | [-32.77, -26.40] |
| hi | ersatz,opus100,ud | 71.27 | 77.56 | -6.30 | [-7.23, -5.38] |
| it | opus100,ud | 26.08 | 58.22 | -32.14 | [-35.40, -28.93] |
| ja | ersatz,opus100,ud | 54.23 | 75.56 | -21.33 | [-23.04, -19.67] |
| ko | opus100,ud | 80.95 | 86.25 | -5.30 | [-6.12, -4.46] |
| pl | ersatz,opus100,ud | 26.79 | 61.01 | -34.22 | [-35.77, -32.72] |
| ru | ud | 25.75 | 52.07 | -26.32 | [-30.27, -22.32] |
| ta | ersatz,opus100,ud | 64.60 | 78.78 | -14.18 | [-15.67, -12.70] |
| th | opus100 | 38.95 | 48.26 | -9.30 | [-12.04, -6.59] |
| tr | opus100,ud | 47.87 | 64.60 | -16.73 | [-18.63, -14.93] |
| vi | opus100,ud | 24.37 | 50.81 | -26.44 | [-28.59, -24.33] |
| zh | opus100,ud | 21.77 | 54.67 | -32.91 | [-35.83, -29.95] |
