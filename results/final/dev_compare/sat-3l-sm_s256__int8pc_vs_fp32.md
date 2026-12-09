# Non-inferiority comparison: fastsat:sat-3l-sm:s256:int8pc vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 35.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (fastsat:sat-3l-sm:s256:int8pc) | 89.55 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -0.01 |
| percentile 95% CI (points) | [-0.07, +0.04] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 71.62 | 71.65 | -0.02 | [-0.37, +0.12] |
| de | opus100,ud | 93.07 | 93.11 | -0.04 | [-0.24, +0.15] |
| el | opus100,ud | 97.48 | 97.31 | +0.18 | [-0.03, +0.43] |
| en | opus100,ud | 95.73 | 95.69 | +0.04 | [-0.07, +0.16] |
| es | opus100,ud | 96.52 | 96.46 | +0.06 | [-0.08, +0.20] |
| fa | opus100,ud | 80.12 | 80.07 | +0.05 | [-0.19, +0.27] |
| fi | opus100,ud | 96.25 | 96.24 | +0.02 | [-0.10, +0.14] |
| fr | ud | 99.55 | 99.44 | +0.11 | [+0.00, +0.26] |
| he | opus100,ud | 92.76 | 93.05 | -0.29 | [-0.62, -0.03] |
| hi | ersatz,opus100,ud | 87.39 | 87.52 | -0.13 | [-0.29, +0.02] |
| it | opus100,ud | 95.00 | 94.97 | +0.04 | [-0.05, +0.13] |
| ja | ersatz,opus100,ud | 87.36 | 87.48 | -0.12 | [-0.29, +0.05] |
| ko | opus100,ud | 89.61 | 89.59 | +0.02 | [-0.11, +0.15] |
| pl | ersatz,opus100,ud | 96.13 | 96.16 | -0.03 | [-0.11, +0.05] |
| ru | ud | 70.08 | 70.18 | -0.10 | [-0.85, +0.63] |
| ta | ersatz,opus100,ud | 89.00 | 88.72 | +0.29 | [+0.12, +0.46] |
| th | opus100 | 73.96 | 73.98 | -0.02 | [-0.33, +0.29] |
| tr | opus100,ud | 96.37 | 96.39 | -0.01 | [-0.10, +0.07] |
| vi | opus100,ud | 96.02 | 95.93 | +0.09 | [-0.06, +0.25] |
| zh | opus100,ud | 86.96 | 87.21 | -0.25 | [-0.45, -0.05] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (fastsat:sat-3l-sm:s256:int8pc) | 64.40 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -0.19 |
| percentile 95% CI (points) | [-0.32, -0.07] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 51.42 | 51.81 | -0.39 | [-1.03, +0.07] |
| de | opus100,ud | 68.97 | 69.41 | -0.44 | [-1.00, +0.13] |
| el | opus100,ud | 65.69 | 65.27 | +0.42 | [-0.35, +1.18] |
| en | opus100,ud | 68.53 | 68.66 | -0.12 | [-0.54, +0.30] |
| es | opus100,ud | 60.90 | 61.43 | -0.53 | [-0.99, -0.06] |
| fa | opus100,ud | 71.66 | 71.72 | -0.05 | [-0.40, +0.29] |
| fi | opus100,ud | 64.72 | 65.55 | -0.84 | [-1.28, -0.38] |
| fr | ud | 67.56 | 67.79 | -0.23 | [-0.96, +0.49] |
| he | opus100,ud | 62.14 | 62.38 | -0.24 | [-1.17, +0.69] |
| hi | ersatz,opus100,ud | 77.58 | 77.56 | +0.02 | [-0.20, +0.23] |
| it | opus100,ud | 57.62 | 58.22 | -0.60 | [-1.12, -0.07] |
| ja | ersatz,opus100,ud | 75.39 | 75.56 | -0.17 | [-0.57, +0.25] |
| ko | opus100,ud | 86.29 | 86.25 | +0.04 | [-0.18, +0.25] |
| pl | ersatz,opus100,ud | 60.81 | 61.01 | -0.20 | [-0.54, +0.14] |
| ru | ud | 51.74 | 52.07 | -0.33 | [-1.20, +0.54] |
| ta | ersatz,opus100,ud | 78.94 | 78.78 | +0.16 | [-0.05, +0.40] |
| th | opus100 | 48.23 | 48.26 | -0.03 | [-0.82, +0.76] |
| tr | opus100,ud | 64.31 | 64.60 | -0.29 | [-0.78, +0.22] |
| vi | opus100,ud | 50.58 | 50.81 | -0.23 | [-0.75, +0.28] |
| zh | opus100,ud | 54.83 | 54.67 | +0.16 | [-0.64, +0.99] |
