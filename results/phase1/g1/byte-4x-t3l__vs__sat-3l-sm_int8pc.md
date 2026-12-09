# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs fastsat:sat-3l-sm:s256:int8pc

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 82.74 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 89.55 |
| difference A-B (points) | -6.81 |
| percentile 95% CI (points) | [-7.19, -6.53] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.65 | 71.62 | -3.98 | [-7.07, -2.75] |
| de | opus100,ud | 87.14 | 93.07 | -5.93 | [-6.74, -5.15] |
| el | opus100,ud | 93.18 | 97.48 | -4.31 | [-5.42, -3.28] |
| en | opus100,ud | 91.03 | 95.73 | -4.69 | [-5.58, -3.85] |
| es | opus100,ud | 93.79 | 96.52 | -2.72 | [-3.32, -2.15] |
| fa | opus100,ud | 74.09 | 80.12 | -6.02 | [-6.88, -5.18] |
| fi | opus100,ud | 93.61 | 96.25 | -2.64 | [-3.42, -1.93] |
| fr | ud | 98.53 | 99.55 | -1.02 | [-1.40, -0.65] |
| he | opus100,ud | 91.63 | 92.76 | -1.13 | [-2.16, -0.18] |
| hi | ersatz,opus100,ud | 81.61 | 87.39 | -5.78 | [-6.34, -5.23] |
| it | opus100,ud | 92.27 | 95.00 | -2.74 | [-4.04, -1.23] |
| ja | ersatz,opus100,ud | 77.83 | 87.36 | -9.53 | [-10.46, -8.61] |
| ko | opus100,ud | 83.05 | 89.61 | -6.56 | [-7.37, -5.75] |
| pl | ersatz,opus100,ud | 92.27 | 96.13 | -3.86 | [-4.29, -3.43] |
| ru | ud | 58.60 | 70.08 | -11.47 | [-15.73, -7.43] |
| ta | ersatz,opus100,ud | 79.98 | 89.00 | -9.02 | [-10.25, -7.91] |
| th | opus100 | 23.97 | 73.96 | -49.99 | [-52.39, -47.67] |
| tr | opus100,ud | 94.34 | 96.37 | -2.04 | [-2.49, -1.58] |
| vi | opus100,ud | 93.58 | 96.02 | -2.44 | [-3.00, -1.92] |
| zh | opus100,ud | 86.62 | 86.96 | -0.34 | [-1.16, +0.53] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 18.47 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 64.40 |
| difference A-B (points) | -45.93 |
| percentile 95% CI (points) | [-46.74, -45.43] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.07 | 51.42 | -48.35 | [-59.01, -44.04] |
| de | opus100,ud | 6.81 | 68.97 | -62.16 | [-64.20, -60.14] |
| el | opus100,ud | 7.07 | 65.69 | -58.62 | [-61.42, -55.75] |
| en | opus100,ud | 2.75 | 68.53 | -65.78 | [-67.35, -64.21] |
| es | opus100,ud | 3.84 | 60.90 | -57.06 | [-58.71, -55.39] |
| fa | opus100,ud | 39.31 | 71.66 | -32.35 | [-34.15, -30.58] |
| fi | opus100,ud | 4.16 | 64.72 | -60.56 | [-62.25, -58.81] |
| fr | ud | 2.36 | 67.56 | -65.20 | [-67.34, -63.06] |
| he | opus100,ud | 3.08 | 62.14 | -59.06 | [-61.26, -56.70] |
| hi | ersatz,opus100,ud | 64.68 | 77.58 | -12.90 | [-13.89, -11.94] |
| it | opus100,ud | 4.05 | 57.62 | -53.56 | [-56.52, -50.50] |
| ja | ersatz,opus100,ud | 40.98 | 75.39 | -34.42 | [-36.22, -32.63] |
| ko | opus100,ud | 73.33 | 86.29 | -12.96 | [-14.02, -11.93] |
| pl | ersatz,opus100,ud | 3.54 | 60.81 | -57.26 | [-58.40, -56.13] |
| ru | ud | 6.95 | 51.74 | -44.79 | [-48.60, -40.95] |
| ta | ersatz,opus100,ud | 61.28 | 78.94 | -17.66 | [-19.32, -15.99] |
| th | opus100 | 3.89 | 48.23 | -44.34 | [-46.85, -41.76] |
| tr | opus100,ud | 27.35 | 64.31 | -36.96 | [-39.20, -34.75] |
| vi | opus100,ud | 9.45 | 50.58 | -41.13 | [-43.28, -39.09] |
| zh | opus100,ud | 1.36 | 54.83 | -53.47 | [-55.45, -51.50] |
