# Non-inferiority comparison: fastsat:sat-12l-sm:s256:fp32 vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 35.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (fastsat:sat-12l-sm:s256:fp32) | 92.32 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | +2.76 |
| percentile 95% CI (points) | [+2.57, +3.02] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 74.83 | 71.65 | +3.18 | [+1.28, +6.48] |
| de | opus100,ud | 95.44 | 93.11 | +2.33 | [+1.84, +2.84] |
| el | opus100,ud | 97.70 | 97.31 | +0.40 | [-0.05, +0.84] |
| en | opus100,ud | 96.89 | 95.69 | +1.21 | [+0.78, +1.64] |
| es | opus100,ud | 97.22 | 96.46 | +0.76 | [+0.18, +1.28] |
| fa | opus100,ud | 88.86 | 80.07 | +8.79 | [+7.97, +9.61] |
| fi | opus100,ud | 97.39 | 96.24 | +1.15 | [+0.78, +1.56] |
| fr | ud | 99.59 | 99.44 | +0.15 | [-0.15, +0.46] |
| he | opus100,ud | 94.84 | 93.05 | +1.78 | [+1.04, +2.55] |
| hi | ersatz,opus100,ud | 91.73 | 87.52 | +4.21 | [+3.65, +4.79] |
| it | opus100,ud | 95.39 | 94.97 | +0.43 | [-0.01, +0.83] |
| ja | ersatz,opus100,ud | 92.39 | 87.48 | +4.91 | [+4.39, +5.43] |
| ko | opus100,ud | 92.20 | 89.59 | +2.60 | [+2.07, +3.15] |
| pl | ersatz,opus100,ud | 97.21 | 96.16 | +1.04 | [+0.79, +1.30] |
| ru | ud | 75.22 | 70.18 | +5.05 | [+2.99, +7.11] |
| ta | ersatz,opus100,ud | 92.87 | 88.72 | +4.16 | [+3.50, +4.84] |
| th | opus100 | 79.28 | 73.98 | +5.30 | [+4.09, +6.51] |
| tr | opus100,ud | 97.04 | 96.39 | +0.65 | [+0.39, +0.92] |
| vi | opus100,ud | 97.34 | 95.93 | +1.40 | [+0.85, +2.04] |
| zh | opus100,ud | 92.90 | 87.21 | +5.69 | [+4.87, +6.53] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (fastsat:sat-12l-sm:s256:fp32) | 79.30 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | +14.71 |
| percentile 95% CI (points) | [+14.34, +15.19] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.19 | 51.81 | +13.38 | [+11.38, +18.38] |
| de | opus100,ud | 85.28 | 69.41 | +15.87 | [+14.40, +17.35] |
| el | opus100,ud | 82.97 | 65.27 | +17.70 | [+15.52, +19.93] |
| en | opus100,ud | 82.80 | 68.66 | +14.15 | [+12.74, +15.57] |
| es | opus100,ud | 79.33 | 61.43 | +17.90 | [+16.44, +19.34] |
| fa | opus100,ud | 82.21 | 71.72 | +10.49 | [+9.45, +11.57] |
| fi | opus100,ud | 83.18 | 65.55 | +17.63 | [+16.31, +18.96] |
| fr | ud | 88.08 | 67.79 | +20.29 | [+18.36, +22.27] |
| he | opus100,ud | 79.18 | 62.38 | +16.80 | [+14.71, +18.92] |
| hi | ersatz,opus100,ud | 85.30 | 77.56 | +7.74 | [+6.98, +8.50] |
| it | opus100,ud | 75.71 | 58.22 | +17.48 | [+15.27, +19.64] |
| ja | ersatz,opus100,ud | 87.74 | 75.56 | +12.18 | [+11.24, +13.16] |
| ko | opus100,ud | 88.60 | 86.25 | +2.35 | [+1.71, +3.02] |
| pl | ersatz,opus100,ud | 80.89 | 61.01 | +19.89 | [+18.92, +20.84] |
| ru | ud | 64.57 | 52.07 | +12.50 | [+10.10, +15.07] |
| ta | ersatz,opus100,ud | 87.03 | 78.78 | +8.25 | [+6.33, +10.10] |
| th | opus100 | 65.15 | 48.26 | +16.90 | [+14.74, +19.05] |
| tr | opus100,ud | 74.73 | 64.60 | +10.12 | [+8.71, +11.51] |
| vi | opus100,ud | 69.93 | 50.81 | +19.12 | [+17.72, +20.57] |
| zh | opus100,ud | 78.07 | 54.67 | +23.39 | [+21.48, +25.34] |
