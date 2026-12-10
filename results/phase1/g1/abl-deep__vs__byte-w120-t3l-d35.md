# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-deep/export vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-w120-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-deep/export) | 82.89 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-w120-t3l-d35) | 80.86 |
| difference A-B (points) | +2.03 |
| percentile 95% CI (points) | [+1.82, +2.24] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 61.66 | 59.34 | +2.31 | [+1.50, +3.28] |
| de | opus100,ud | 85.38 | 80.74 | +4.63 | [+3.79, +5.48] |
| el | opus100,ud | 89.99 | 88.47 | +1.52 | [+0.32, +2.77] |
| en | opus100,ud | 91.34 | 90.74 | +0.59 | [-0.03, +1.22] |
| es | opus100,ud | 91.06 | 87.49 | +3.56 | [+2.94, +4.17] |
| fa | opus100,ud | 75.03 | 73.68 | +1.35 | [+0.74, +1.95] |
| fi | opus100,ud | 91.55 | 88.52 | +3.02 | [+2.31, +3.75] |
| fr | ud | 96.36 | 93.37 | +2.99 | [+2.28, +3.72] |
| he | opus100,ud | 89.14 | 87.91 | +1.23 | [+0.36, +2.24] |
| hi | ersatz,opus100,ud | 78.79 | 77.64 | +1.15 | [+0.66, +1.66] |
| it | opus100,ud | 91.12 | 88.21 | +2.91 | [+1.97, +3.87] |
| ja | ersatz,opus100,ud | 76.01 | 77.17 | -1.16 | [-1.76, -0.57] |
| ko | opus100,ud | 84.69 | 84.12 | +0.57 | [+0.03, +1.13] |
| pl | ersatz,opus100,ud | 88.12 | 82.12 | +6.00 | [+5.47, +6.51] |
| ru | ud | 57.58 | 52.18 | +5.40 | [+3.21, +7.50] |
| ta | ersatz,opus100,ud | 75.33 | 75.93 | -0.60 | [-1.91, +0.65] |
| th | opus100 | 66.30 | 66.16 | +0.14 | [-1.05, +1.31] |
| tr | opus100,ud | 94.06 | 93.01 | +1.05 | [+0.55, +1.57] |
| vi | opus100,ud | 90.01 | 86.93 | +3.08 | [+2.41, +3.75] |
| zh | opus100,ud | 84.39 | 83.51 | +0.88 | [+0.35, +1.42] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-deep/export) | 39.37 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-w120-t3l-d35) | 39.00 |
| difference A-B (points) | +0.37 |
| percentile 95% CI (points) | [+0.03, +0.72] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 28.91 | 24.99 | +3.92 | [+2.83, +5.50] |
| de | opus100,ud | 38.62 | 35.84 | +2.78 | [+1.45, +4.19] |
| el | opus100,ud | 36.86 | 33.43 | +3.43 | [+1.44, +5.50] |
| en | opus100,ud | 29.02 | 32.98 | -3.96 | [-5.77, -2.20] |
| es | opus100,ud | 27.91 | 27.77 | +0.14 | [-1.38, +1.61] |
| fa | opus100,ud | 54.92 | 52.80 | +2.12 | [+1.14, +3.10] |
| fi | opus100,ud | 26.27 | 28.04 | -1.77 | [-3.12, -0.42] |
| fr | ud | 36.03 | 33.94 | +2.10 | [+0.10, +4.03] |
| he | opus100,ud | 27.95 | 27.29 | +0.65 | [-1.56, +2.88] |
| hi | ersatz,opus100,ud | 68.09 | 65.99 | +2.10 | [+1.55, +2.66] |
| it | opus100,ud | 27.37 | 28.06 | -0.69 | [-2.41, +1.00] |
| ja | ersatz,opus100,ud | 46.33 | 48.89 | -2.56 | [-3.64, -1.48] |
| ko | opus100,ud | 77.02 | 74.85 | +2.17 | [+1.35, +3.03] |
| pl | ersatz,opus100,ud | 19.67 | 22.89 | -3.22 | [-4.31, -2.13] |
| ru | ud | 33.56 | 28.68 | +4.88 | [+2.61, +7.02] |
| ta | ersatz,opus100,ud | 62.59 | 62.97 | -0.38 | [-1.73, +1.03] |
| th | opus100 | 59.38 | 60.69 | -1.31 | [-2.55, -0.09] |
| tr | opus100,ud | 47.63 | 48.02 | -0.40 | [-1.66, +0.89] |
| vi | opus100,ud | 21.99 | 21.06 | +0.93 | [-0.50, +2.32] |
| zh | opus100,ud | 17.28 | 20.86 | -3.59 | [-5.43, -1.77] |
