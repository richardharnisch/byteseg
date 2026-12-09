# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 82.74 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -6.82 |
| percentile 95% CI (points) | [-7.20, -6.55] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.65 | 71.65 | -4.00 | [-7.29, -2.71] |
| de | opus100,ud | 87.14 | 93.11 | -5.98 | [-6.81, -5.16] |
| el | opus100,ud | 93.18 | 97.31 | -4.13 | [-5.21, -3.11] |
| en | opus100,ud | 91.03 | 95.69 | -4.65 | [-5.53, -3.80] |
| es | opus100,ud | 93.79 | 96.46 | -2.66 | [-3.25, -2.11] |
| fa | opus100,ud | 74.09 | 80.07 | -5.98 | [-6.86, -5.12] |
| fi | opus100,ud | 93.61 | 96.24 | -2.63 | [-3.37, -1.92] |
| fr | ud | 98.53 | 99.44 | -0.91 | [-1.32, -0.53] |
| he | opus100,ud | 91.63 | 93.05 | -1.42 | [-2.55, -0.38] |
| hi | ersatz,opus100,ud | 81.61 | 87.52 | -5.91 | [-6.47, -5.37] |
| it | opus100,ud | 92.27 | 94.97 | -2.70 | [-4.00, -1.21] |
| ja | ersatz,opus100,ud | 77.83 | 87.48 | -9.65 | [-10.57, -8.74] |
| ko | opus100,ud | 83.05 | 89.59 | -6.55 | [-7.37, -5.73] |
| pl | ersatz,opus100,ud | 92.27 | 96.16 | -3.89 | [-4.31, -3.46] |
| ru | ud | 58.60 | 70.18 | -11.57 | [-15.63, -7.76] |
| ta | ersatz,opus100,ud | 79.98 | 88.72 | -8.74 | [-9.97, -7.64] |
| th | opus100 | 23.97 | 73.98 | -50.01 | [-52.42, -47.67] |
| tr | opus100,ud | 94.34 | 96.39 | -2.05 | [-2.51, -1.60] |
| vi | opus100,ud | 93.58 | 95.93 | -2.35 | [-2.92, -1.81] |
| zh | opus100,ud | 86.62 | 87.21 | -0.59 | [-1.42, +0.29] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 18.47 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -46.12 |
| percentile 95% CI (points) | [-46.94, -45.63] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.07 | 51.81 | -48.73 | [-59.61, -44.34] |
| de | opus100,ud | 6.81 | 69.41 | -62.60 | [-64.59, -60.58] |
| el | opus100,ud | 7.07 | 65.27 | -58.20 | [-60.90, -55.41] |
| en | opus100,ud | 2.75 | 68.66 | -65.90 | [-67.48, -64.32] |
| es | opus100,ud | 3.84 | 61.43 | -57.59 | [-59.21, -55.93] |
| fa | opus100,ud | 39.31 | 71.72 | -32.40 | [-34.21, -30.63] |
| fi | opus100,ud | 4.16 | 65.55 | -61.39 | [-63.10, -59.62] |
| fr | ud | 2.36 | 67.79 | -65.43 | [-67.46, -63.39] |
| he | opus100,ud | 3.08 | 62.38 | -59.30 | [-61.51, -56.99] |
| hi | ersatz,opus100,ud | 64.68 | 77.56 | -12.88 | [-13.88, -11.91] |
| it | opus100,ud | 4.05 | 58.22 | -54.17 | [-57.10, -51.11] |
| ja | ersatz,opus100,ud | 40.98 | 75.56 | -34.58 | [-36.40, -32.76] |
| ko | opus100,ud | 73.33 | 86.25 | -12.92 | [-13.95, -11.91] |
| pl | ersatz,opus100,ud | 3.54 | 61.01 | -57.47 | [-58.59, -56.31] |
| ru | ud | 6.95 | 52.07 | -45.12 | [-48.89, -41.28] |
| ta | ersatz,opus100,ud | 61.28 | 78.78 | -17.50 | [-19.15, -15.82] |
| th | opus100 | 3.89 | 48.26 | -44.37 | [-46.89, -41.78] |
| tr | opus100,ud | 27.35 | 64.60 | -37.25 | [-39.49, -35.03] |
| vi | opus100,ud | 9.45 | 50.81 | -41.36 | [-43.49, -39.32] |
| zh | opus100,ud | 1.36 | 54.67 | -53.31 | [-55.25, -51.35] |
