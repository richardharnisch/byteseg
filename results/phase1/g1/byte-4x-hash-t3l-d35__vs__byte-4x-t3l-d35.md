# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35 vs bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 17.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 85.04 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 81.08 |
| difference A-B (points) | +3.96 |
| percentile 95% CI (points) | [+3.70, +4.22] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.09 | 57.78 | +8.31 | [+6.97, +10.00] |
| de | opus100,ud | 87.74 | 81.09 | +6.65 | [+5.72, +7.56] |
| el | opus100,ud | 94.64 | 87.69 | +6.95 | [+5.48, +8.41] |
| en | opus100,ud | 92.76 | 91.04 | +1.72 | [+1.05, +2.42] |
| es | opus100,ud | 92.69 | 88.98 | +3.71 | [+2.99, +4.44] |
| fa | opus100,ud | 78.81 | 72.60 | +6.21 | [+5.26, +7.16] |
| fi | opus100,ud | 92.58 | 89.68 | +2.90 | [+2.11, +3.72] |
| fr | ud | 97.21 | 94.44 | +2.77 | [+1.94, +3.60] |
| he | opus100,ud | 91.06 | 88.04 | +3.02 | [+1.48, +4.58] |
| hi | ersatz,opus100,ud | 81.38 | 76.13 | +5.25 | [+4.63, +5.84] |
| it | opus100,ud | 92.05 | 89.07 | +2.98 | [+2.01, +4.14] |
| ja | ersatz,opus100,ud | 81.12 | 75.87 | +5.24 | [+4.49, +5.98] |
| ko | opus100,ud | 87.58 | 84.01 | +3.57 | [+2.87, +4.26] |
| pl | ersatz,opus100,ud | 90.63 | 84.62 | +6.02 | [+5.44, +6.60] |
| ru | ud | 58.60 | 56.04 | +2.56 | [-0.09, +5.24] |
| ta | ersatz,opus100,ud | 79.94 | 72.44 | +7.50 | [+6.02, +8.74] |
| th | opus100 | 67.99 | 66.65 | +1.34 | [-0.08, +2.80] |
| tr | opus100,ud | 93.80 | 93.66 | +0.14 | [-0.45, +0.76] |
| vi | opus100,ud | 90.03 | 88.09 | +1.94 | [+1.02, +2.85] |
| zh | opus100,ud | 84.16 | 83.66 | +0.51 | [-0.35, +1.36] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-hash-t3l-d35) | 52.92 |
| macro F1 B (bytestudent:/home/richard/sat-cascade/results/phase1/diag/exports/byte-4x-t3l-d35) | 36.58 |
| difference A-B (points) | +16.34 |
| percentile 95% CI (points) | [+15.92, +16.87] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 38.65 | 22.99 | +15.67 | [+13.87, +20.08] |
| de | opus100,ud | 54.58 | 34.04 | +20.54 | [+18.58, +22.54] |
| el | opus100,ud | 52.40 | 31.10 | +21.30 | [+18.77, +23.84] |
| en | opus100,ud | 53.73 | 27.20 | +26.53 | [+24.50, +28.60] |
| es | opus100,ud | 44.22 | 24.39 | +19.84 | [+18.10, +21.63] |
| fa | opus100,ud | 63.97 | 51.20 | +12.77 | [+11.45, +14.05] |
| fi | opus100,ud | 48.55 | 24.79 | +23.76 | [+21.89, +25.62] |
| fr | ud | 54.03 | 32.18 | +21.85 | [+19.56, +24.20] |
| he | opus100,ud | 46.39 | 25.44 | +20.95 | [+17.99, +24.03] |
| hi | ersatz,opus100,ud | 72.79 | 64.13 | +8.66 | [+7.94, +9.39] |
| it | opus100,ud | 41.93 | 24.14 | +17.79 | [+15.30, +20.34] |
| ja | ersatz,opus100,ud | 59.89 | 47.09 | +12.80 | [+11.50, +14.10] |
| ko | opus100,ud | 83.27 | 74.87 | +8.40 | [+7.44, +9.38] |
| pl | ersatz,opus100,ud | 42.38 | 19.61 | +22.77 | [+21.44, +24.07] |
| ru | ud | 38.75 | 27.90 | +10.85 | [+7.92, +13.95] |
| ta | ersatz,opus100,ud | 70.48 | 57.00 | +13.48 | [+11.64, +15.34] |
| th | opus100 | 63.34 | 60.55 | +2.79 | [+1.38, +4.19] |
| tr | opus100,ud | 58.15 | 46.89 | +11.26 | [+9.63, +12.90] |
| vi | opus100,ud | 38.20 | 18.14 | +20.06 | [+18.07, +22.13] |
| zh | opus100,ud | 32.74 | 17.99 | +14.75 | [+11.81, +17.77] |
