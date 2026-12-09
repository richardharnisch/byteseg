# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs fastsat:sat-3l-sm:s256:int8pc

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 82.86 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 89.55 |
| difference A-B (points) | -6.69 |
| percentile 95% CI (points) | [-7.08, -6.41] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.51 | 71.62 | -4.12 | [-7.31, -2.95] |
| de | opus100,ud | 87.50 | 93.07 | -5.57 | [-6.33, -4.82] |
| el | opus100,ud | 93.96 | 97.48 | -3.52 | [-4.53, -2.63] |
| en | opus100,ud | 91.34 | 95.73 | -4.39 | [-5.26, -3.59] |
| es | opus100,ud | 93.94 | 96.52 | -2.58 | [-3.18, -2.01] |
| fa | opus100,ud | 74.85 | 80.12 | -5.27 | [-6.08, -4.46] |
| fi | opus100,ud | 93.74 | 96.25 | -2.51 | [-3.23, -1.81] |
| fr | ud | 98.42 | 99.55 | -1.13 | [-1.59, -0.68] |
| he | opus100,ud | 92.40 | 92.76 | -0.36 | [-1.17, +0.44] |
| hi | ersatz,opus100,ud | 82.08 | 87.39 | -5.31 | [-5.88, -4.75] |
| it | opus100,ud | 93.26 | 95.00 | -1.74 | [-2.95, -0.21] |
| ja | ersatz,opus100,ud | 77.70 | 87.36 | -9.66 | [-10.62, -8.72] |
| ko | opus100,ud | 83.12 | 89.61 | -6.49 | [-7.33, -5.64] |
| pl | ersatz,opus100,ud | 92.09 | 96.13 | -4.04 | [-4.48, -3.61] |
| ru | ud | 58.84 | 70.08 | -11.24 | [-15.54, -7.10] |
| ta | ersatz,opus100,ud | 79.88 | 89.00 | -9.12 | [-10.39, -7.98] |
| th | opus100 | 21.61 | 73.96 | -52.35 | [-54.85, -49.92] |
| tr | opus100,ud | 94.49 | 96.37 | -1.89 | [-2.41, -1.38] |
| vi | opus100,ud | 93.73 | 96.02 | -2.29 | [-2.89, -1.70] |
| zh | opus100,ud | 86.66 | 86.96 | -0.30 | [-1.19, +0.67] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 18.06 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 64.40 |
| difference A-B (points) | -46.34 |
| percentile 95% CI (points) | [-47.17, -45.83] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 2.46 | 51.42 | -48.96 | [-59.57, -44.67] |
| de | opus100,ud | 7.74 | 68.97 | -61.23 | [-63.33, -59.03] |
| el | opus100,ud | 6.80 | 65.69 | -58.88 | [-62.18, -55.33] |
| en | opus100,ud | 2.95 | 68.53 | -65.58 | [-67.20, -63.98] |
| es | opus100,ud | 2.80 | 60.90 | -58.11 | [-59.71, -56.52] |
| fa | opus100,ud | 33.39 | 71.66 | -38.27 | [-40.27, -36.32] |
| fi | opus100,ud | 4.51 | 64.72 | -60.21 | [-61.96, -58.42] |
| fr | ud | 4.07 | 67.56 | -63.49 | [-65.70, -61.30] |
| he | opus100,ud | 3.33 | 62.14 | -58.81 | [-61.03, -56.40] |
| hi | ersatz,opus100,ud | 63.99 | 77.58 | -13.59 | [-14.59, -12.60] |
| it | opus100,ud | 3.50 | 57.62 | -54.12 | [-56.99, -51.20] |
| ja | ersatz,opus100,ud | 37.63 | 75.39 | -37.76 | [-39.71, -35.86] |
| ko | opus100,ud | 74.39 | 86.29 | -11.90 | [-12.93, -10.89] |
| pl | ersatz,opus100,ud | 2.71 | 60.81 | -58.10 | [-59.18, -57.03] |
| ru | ud | 7.18 | 51.74 | -44.56 | [-48.39, -40.67] |
| ta | ersatz,opus100,ud | 60.43 | 78.94 | -18.51 | [-20.56, -16.48] |
| th | opus100 | 4.12 | 48.23 | -44.10 | [-46.64, -41.55] |
| tr | opus100,ud | 29.43 | 64.31 | -34.88 | [-37.26, -32.60] |
| vi | opus100,ud | 8.20 | 50.58 | -42.38 | [-44.48, -40.42] |
| zh | opus100,ud | 1.50 | 54.83 | -53.33 | [-55.37, -51.31] |
