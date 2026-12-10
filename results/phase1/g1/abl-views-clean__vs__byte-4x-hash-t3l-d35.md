# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-views-clean/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-views-clean/export) | 84.60 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| difference A-B (points) | -0.44 |
| percentile 95% CI (points) | [-0.68, -0.25] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.04 | 66.09 | +0.95 | [-0.60, +1.57] |
| de | opus100,ud | 86.00 | 87.74 | -1.75 | [-2.50, -0.98] |
| el | opus100,ud | 94.40 | 94.64 | -0.25 | [-1.17, +0.66] |
| en | opus100,ud | 92.52 | 92.76 | -0.24 | [-0.73, +0.25] |
| es | opus100,ud | 93.14 | 92.69 | +0.45 | [-0.03, +0.95] |
| fa | opus100,ud | 78.89 | 78.81 | +0.08 | [-0.60, +0.79] |
| fi | opus100,ud | 93.21 | 92.58 | +0.62 | [+0.05, +1.18] |
| fr | ud | 97.88 | 97.21 | +0.68 | [+0.10, +1.26] |
| he | opus100,ud | 90.22 | 91.06 | -0.85 | [-1.64, -0.03] |
| hi | ersatz,opus100,ud | 81.48 | 81.38 | +0.10 | [-0.46, +0.66] |
| it | opus100,ud | 90.86 | 92.05 | -1.19 | [-2.25, -0.32] |
| ja | ersatz,opus100,ud | 78.73 | 81.12 | -2.39 | [-3.15, -1.62] |
| ko | opus100,ud | 84.85 | 87.58 | -2.72 | [-3.44, -2.02] |
| pl | ersatz,opus100,ud | 90.75 | 90.63 | +0.11 | [-0.31, +0.54] |
| ru | ud | 61.76 | 58.60 | +3.16 | [+0.57, +5.70] |
| ta | ersatz,opus100,ud | 78.17 | 79.94 | -1.77 | [-3.02, -0.53] |
| th | opus100 | 67.44 | 67.99 | -0.55 | [-1.78, +0.66] |
| tr | opus100,ud | 93.33 | 93.80 | -0.47 | [-1.08, +0.09] |
| vi | opus100,ud | 90.30 | 90.03 | +0.27 | [-0.60, +1.11] |
| zh | opus100,ud | 81.03 | 84.16 | -3.14 | [-4.06, -2.20] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-views-clean/export) | 20.62 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| difference A-B (points) | -32.30 |
| percentile 95% CI (points) | [-33.06, -31.84] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 9.47 | 38.65 | -29.18 | [-37.96, -27.27] |
| de | opus100,ud | 6.24 | 54.58 | -48.34 | [-50.40, -46.30] |
| el | opus100,ud | 6.34 | 52.40 | -46.06 | [-48.78, -43.32] |
| en | opus100,ud | 3.20 | 53.73 | -50.53 | [-52.42, -48.65] |
| es | opus100,ud | 2.44 | 44.22 | -41.79 | [-43.42, -40.19] |
| fa | opus100,ud | 42.85 | 63.97 | -21.11 | [-22.92, -19.33] |
| fi | opus100,ud | 2.91 | 48.55 | -45.63 | [-47.45, -43.78] |
| fr | ud | 1.32 | 54.03 | -52.71 | [-54.98, -50.41] |
| he | opus100,ud | 20.20 | 46.39 | -26.18 | [-29.64, -22.84] |
| hi | ersatz,opus100,ud | 52.89 | 72.79 | -19.90 | [-21.10, -18.73] |
| it | opus100,ud | 3.75 | 41.93 | -38.18 | [-41.06, -35.42] |
| ja | ersatz,opus100,ud | 37.60 | 59.89 | -22.29 | [-23.69, -20.91] |
| ko | opus100,ud | 72.20 | 83.27 | -11.07 | [-12.22, -9.97] |
| pl | ersatz,opus100,ud | 5.08 | 42.38 | -37.30 | [-38.62, -35.96] |
| ru | ud | 18.25 | 38.75 | -20.50 | [-24.58, -16.69] |
| ta | ersatz,opus100,ud | 51.39 | 70.48 | -19.09 | [-22.41, -15.96] |
| th | opus100 | 25.89 | 63.34 | -37.45 | [-39.05, -35.85] |
| tr | opus100,ud | 27.15 | 58.15 | -31.00 | [-33.72, -28.28] |
| vi | opus100,ud | 4.87 | 38.20 | -33.33 | [-35.25, -31.44] |
| zh | opus100,ud | 18.40 | 32.74 | -14.34 | [-16.85, -11.72] |
