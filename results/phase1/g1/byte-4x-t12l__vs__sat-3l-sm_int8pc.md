# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs fastsat:sat-3l-sm:s256:int8pc

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.9s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 82.53 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 89.55 |
| difference A-B (points) | -7.02 |
| percentile 95% CI (points) | [-7.39, -6.75] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 68.29 | 71.62 | -3.33 | [-6.15, -2.30] |
| de | opus100,ud | 86.72 | 93.07 | -6.35 | [-7.19, -5.51] |
| el | opus100,ud | 93.31 | 97.48 | -4.17 | [-5.33, -3.11] |
| en | opus100,ud | 90.53 | 95.73 | -5.20 | [-6.15, -4.30] |
| es | opus100,ud | 93.60 | 96.52 | -2.91 | [-3.51, -2.35] |
| fa | opus100,ud | 74.24 | 80.12 | -5.87 | [-6.72, -5.05] |
| fi | opus100,ud | 93.64 | 96.25 | -2.61 | [-3.37, -1.89] |
| fr | ud | 98.29 | 99.55 | -1.26 | [-1.69, -0.84] |
| he | opus100,ud | 91.94 | 92.76 | -0.82 | [-1.60, -0.06] |
| hi | ersatz,opus100,ud | 81.83 | 87.39 | -5.56 | [-6.13, -4.97] |
| it | opus100,ud | 92.37 | 95.00 | -2.63 | [-3.82, -1.21] |
| ja | ersatz,opus100,ud | 77.10 | 87.36 | -10.26 | [-11.20, -9.33] |
| ko | opus100,ud | 81.56 | 89.61 | -8.05 | [-8.91, -7.18] |
| pl | ersatz,opus100,ud | 92.13 | 96.13 | -4.00 | [-4.45, -3.57] |
| ru | ud | 58.57 | 70.08 | -11.51 | [-15.76, -7.43] |
| ta | ersatz,opus100,ud | 79.58 | 89.00 | -9.42 | [-10.68, -8.26] |
| th | opus100 | 22.32 | 73.96 | -51.64 | [-54.12, -49.18] |
| tr | opus100,ud | 94.27 | 96.37 | -2.10 | [-2.55, -1.66] |
| vi | opus100,ud | 93.58 | 96.02 | -2.44 | [-3.03, -1.88] |
| zh | opus100,ud | 86.64 | 86.96 | -0.32 | [-1.16, +0.57] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 17.28 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 64.40 |
| difference A-B (points) | -47.12 |
| percentile 95% CI (points) | [-47.92, -46.62] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.46 | 51.42 | -47.96 | [-58.69, -43.69] |
| de | opus100,ud | 4.14 | 68.97 | -64.84 | [-66.58, -63.07] |
| el | opus100,ud | 5.32 | 65.69 | -60.36 | [-62.98, -57.75] |
| en | opus100,ud | 2.23 | 68.53 | -66.30 | [-67.85, -64.76] |
| es | opus100,ud | 2.82 | 60.90 | -58.08 | [-59.68, -56.47] |
| fa | opus100,ud | 36.87 | 71.66 | -34.79 | [-36.67, -32.94] |
| fi | opus100,ud | 3.50 | 64.72 | -61.22 | [-62.87, -59.53] |
| fr | ud | 1.34 | 67.56 | -66.22 | [-68.29, -64.07] |
| he | opus100,ud | 2.08 | 62.14 | -60.06 | [-62.24, -57.77] |
| hi | ersatz,opus100,ud | 62.80 | 77.58 | -14.78 | [-15.87, -13.74] |
| it | opus100,ud | 3.01 | 57.62 | -54.61 | [-57.43, -51.75] |
| ja | ersatz,opus100,ud | 40.12 | 75.39 | -35.27 | [-37.13, -33.46] |
| ko | opus100,ud | 72.23 | 86.29 | -14.06 | [-15.10, -13.03] |
| pl | ersatz,opus100,ud | 2.73 | 60.81 | -58.08 | [-59.18, -56.99] |
| ru | ud | 6.42 | 51.74 | -45.32 | [-49.22, -41.40] |
| ta | ersatz,opus100,ud | 59.13 | 78.94 | -19.81 | [-21.49, -18.22] |
| th | opus100 | 6.53 | 48.23 | -41.70 | [-44.33, -39.00] |
| tr | opus100,ud | 24.16 | 64.31 | -40.16 | [-42.56, -37.80] |
| vi | opus100,ud | 6.17 | 50.58 | -44.41 | [-46.43, -42.48] |
| zh | opus100,ud | 0.54 | 54.83 | -54.29 | [-56.24, -52.29] |
