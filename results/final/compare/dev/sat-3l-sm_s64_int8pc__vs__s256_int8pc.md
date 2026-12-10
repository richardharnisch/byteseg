# Non-inferiority comparison: fastsat:sat-3l-sm:s64:int8pc vs fastsat:sat-3l-sm:s256:int8pc

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.6s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (fastsat:sat-3l-sm:s64:int8pc) | 89.62 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 89.55 |
| difference A-B (points) | +0.07 |
| percentile 95% CI (points) | [-0.01, +0.14] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 71.79 | 71.62 | +0.16 | [-0.02, +0.45] |
| de | opus100,ud | 93.26 | 93.07 | +0.19 | [-0.04, +0.42] |
| el | opus100,ud | 97.28 | 97.48 | -0.20 | [-0.46, +0.00] |
| en | opus100,ud | 95.77 | 95.73 | +0.05 | [-0.16, +0.25] |
| es | opus100,ud | 96.54 | 96.52 | +0.03 | [-0.12, +0.18] |
| fa | opus100,ud | 79.98 | 80.12 | -0.14 | [-0.44, +0.17] |
| fi | opus100,ud | 96.36 | 96.25 | +0.11 | [-0.04, +0.26] |
| fr | ud | 99.40 | 99.55 | -0.15 | [-0.30, -0.04] |
| he | opus100,ud | 92.82 | 92.76 | +0.06 | [-0.23, +0.37] |
| hi | ersatz,opus100,ud | 87.52 | 87.39 | +0.14 | [-0.11, +0.38] |
| it | opus100,ud | 94.92 | 95.00 | -0.08 | [-0.25, +0.06] |
| ja | ersatz,opus100,ud | 87.54 | 87.36 | +0.18 | [-0.04, +0.40] |
| ko | opus100,ud | 89.69 | 89.61 | +0.08 | [-0.15, +0.31] |
| pl | ersatz,opus100,ud | 96.24 | 96.13 | +0.10 | [+0.00, +0.20] |
| ru | ud | 71.16 | 70.08 | +1.08 | [-0.04, +2.15] |
| ta | ersatz,opus100,ud | 88.75 | 89.00 | -0.25 | [-0.53, +0.03] |
| th | opus100 | 74.13 | 73.96 | +0.17 | [-0.35, +0.69] |
| tr | opus100,ud | 96.23 | 96.37 | -0.15 | [-0.30, -0.00] |
| vi | opus100,ud | 95.90 | 96.02 | -0.12 | [-0.33, +0.08] |
| zh | opus100,ud | 87.03 | 86.96 | +0.06 | [-0.23, +0.36] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (fastsat:sat-3l-sm:s64:int8pc) | 65.37 |
| macro F1 B (fastsat:sat-3l-sm:s256:int8pc) | 64.40 |
| difference A-B (points) | +0.97 |
| percentile 95% CI (points) | [+0.78, +1.16] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 52.98 | 51.42 | +1.56 | [+0.69, +2.36] |
| de | opus100,ud | 70.02 | 68.97 | +1.04 | [+0.25, +1.82] |
| el | opus100,ud | 67.26 | 65.69 | +1.58 | [+0.32, +2.84] |
| en | opus100,ud | 69.44 | 68.53 | +0.90 | [+0.36, +1.45] |
| es | opus100,ud | 63.10 | 60.90 | +2.19 | [+1.41, +2.95] |
| fa | opus100,ud | 72.03 | 71.66 | +0.37 | [-0.19, +0.91] |
| fi | opus100,ud | 66.48 | 64.72 | +1.76 | [+1.13, +2.39] |
| fr | ud | 69.49 | 67.56 | +1.93 | [+0.80, +3.08] |
| he | opus100,ud | 63.48 | 62.14 | +1.34 | [+0.20, +2.49] |
| hi | ersatz,opus100,ud | 77.94 | 77.58 | +0.36 | [+0.05, +0.67] |
| it | opus100,ud | 59.32 | 57.62 | +1.70 | [+0.81, +2.55] |
| ja | ersatz,opus100,ud | 75.46 | 75.39 | +0.07 | [-0.51, +0.63] |
| ko | opus100,ud | 86.49 | 86.29 | +0.20 | [-0.09, +0.48] |
| pl | ersatz,opus100,ud | 62.34 | 60.81 | +1.54 | [+1.06, +2.01] |
| ru | ud | 53.23 | 51.74 | +1.49 | [+0.29, +2.69] |
| ta | ersatz,opus100,ud | 78.94 | 78.94 | -0.00 | [-0.65, +0.47] |
| th | opus100 | 48.10 | 48.23 | -0.12 | [-1.32, +1.11] |
| tr | opus100,ud | 65.03 | 64.31 | +0.71 | [-0.02, +1.43] |
| vi | opus100,ud | 51.44 | 50.58 | +0.86 | [+0.07, +1.62] |
| zh | opus100,ud | 54.75 | 54.83 | -0.08 | [-1.40, +1.19] |
