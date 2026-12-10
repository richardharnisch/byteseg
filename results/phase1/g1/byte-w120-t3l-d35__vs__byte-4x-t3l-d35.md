# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-w120-t3l-d35 vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 17.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-w120-t3l-d35) | 80.86 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 81.08 |
| difference A-B (points) | -0.22 |
| percentile 95% CI (points) | [-0.41, -0.03] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 59.34 | 57.78 | +1.56 | [+0.94, +2.37] |
| de | opus100,ud | 80.74 | 81.09 | -0.35 | [-1.08, +0.37] |
| el | opus100,ud | 88.47 | 87.69 | +0.78 | [-0.73, +2.13] |
| en | opus100,ud | 90.74 | 91.04 | -0.30 | [-0.88, +0.27] |
| es | opus100,ud | 87.49 | 88.98 | -1.49 | [-2.10, -0.89] |
| fa | opus100,ud | 73.68 | 72.60 | +1.09 | [+0.46, +1.72] |
| fi | opus100,ud | 88.52 | 89.68 | -1.16 | [-1.83, -0.48] |
| fr | ud | 93.37 | 94.44 | -1.07 | [-1.79, -0.34] |
| he | opus100,ud | 87.91 | 88.04 | -0.13 | [-0.89, +0.58] |
| hi | ersatz,opus100,ud | 77.64 | 76.13 | +1.51 | [+1.02, +1.99] |
| it | opus100,ud | 88.21 | 89.07 | -0.86 | [-1.74, +0.20] |
| ja | ersatz,opus100,ud | 77.17 | 75.87 | +1.30 | [+0.68, +1.89] |
| ko | opus100,ud | 84.12 | 84.01 | +0.10 | [-0.44, +0.65] |
| pl | ersatz,opus100,ud | 82.12 | 84.62 | -2.49 | [-2.92, -2.08] |
| ru | ud | 52.18 | 56.04 | -3.86 | [-5.96, -1.82] |
| ta | ersatz,opus100,ud | 75.93 | 72.44 | +3.48 | [+2.37, +4.50] |
| th | opus100 | 66.16 | 66.65 | -0.49 | [-1.43, +0.46] |
| tr | opus100,ud | 93.01 | 93.66 | -0.65 | [-1.10, -0.22] |
| vi | opus100,ud | 86.93 | 88.09 | -1.16 | [-1.83, -0.49] |
| zh | opus100,ud | 83.51 | 83.66 | -0.15 | [-0.69, +0.41] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-w120-t3l-d35) | 39.00 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 36.58 |
| difference A-B (points) | +2.42 |
| percentile 95% CI (points) | [+2.10, +2.74] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.99 | 22.99 | +2.01 | [+0.88, +3.04] |
| de | opus100,ud | 35.84 | 34.04 | +1.79 | [+0.40, +3.21] |
| el | opus100,ud | 33.43 | 31.10 | +2.33 | [+0.38, +4.29] |
| en | opus100,ud | 32.98 | 27.20 | +5.78 | [+4.26, +7.32] |
| es | opus100,ud | 27.77 | 24.39 | +3.38 | [+2.06, +4.73] |
| fa | opus100,ud | 52.80 | 51.20 | +1.60 | [+0.66, +2.55] |
| fi | opus100,ud | 28.04 | 24.79 | +3.25 | [+1.94, +4.57] |
| fr | ud | 33.94 | 32.18 | +1.76 | [-0.13, +3.65] |
| he | opus100,ud | 27.29 | 25.44 | +1.86 | [-0.36, +3.94] |
| hi | ersatz,opus100,ud | 65.99 | 64.13 | +1.86 | [+1.33, +2.40] |
| it | opus100,ud | 28.06 | 24.14 | +3.92 | [+2.43, +5.50] |
| ja | ersatz,opus100,ud | 48.89 | 47.09 | +1.80 | [+0.87, +2.74] |
| ko | opus100,ud | 74.85 | 74.87 | -0.02 | [-0.90, +0.85] |
| pl | ersatz,opus100,ud | 22.89 | 19.61 | +3.28 | [+2.35, +4.19] |
| ru | ud | 28.68 | 27.90 | +0.78 | [-1.23, +2.80] |
| ta | ersatz,opus100,ud | 62.97 | 57.00 | +5.97 | [+4.65, +7.30] |
| th | opus100 | 60.69 | 60.55 | +0.14 | [-0.85, +1.10] |
| tr | opus100,ud | 48.02 | 46.89 | +1.13 | [+0.02, +2.25] |
| vi | opus100,ud | 21.06 | 18.14 | +2.92 | [+1.45, +4.40] |
| zh | opus100,ud | 20.86 | 17.99 | +2.87 | [+0.78, +4.97] |
