# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s2/export vs bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s2/export

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 4.6s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s2/export) | 84.97 |
| macro F1 B (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s2/export) | 81.26 |
| difference A-B (points) | +3.71 |
| percentile 95% CI (points) | [+3.45, +3.98] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.60 | 61.17 | +4.43 | [+3.20, +5.99] |
| de | opus100,ud | 87.56 | 81.60 | +5.95 | [+4.98, +6.96] |
| el | opus100,ud | 94.20 | 88.51 | +5.69 | [+4.37, +7.03] |
| en | opus100,ud | 93.19 | 91.10 | +2.09 | [+1.36, +2.85] |
| es | opus100,ud | 92.37 | 87.97 | +4.40 | [+3.60, +5.20] |
| fa | opus100,ud | 78.56 | 74.29 | +4.27 | [+3.43, +5.11] |
| fi | opus100,ud | 93.02 | 90.38 | +2.63 | [+1.86, +3.45] |
| fr | ud | 96.63 | 94.93 | +1.71 | [+0.89, +2.55] |
| he | opus100,ud | 90.75 | 88.25 | +2.50 | [+1.25, +3.76] |
| hi | ersatz,opus100,ud | 81.54 | 77.01 | +4.54 | [+3.93, +5.16] |
| it | opus100,ud | 91.32 | 89.12 | +2.19 | [+1.13, +3.39] |
| ja | ersatz,opus100,ud | 81.50 | 75.82 | +5.68 | [+4.89, +6.47] |
| ko | opus100,ud | 87.64 | 84.11 | +3.53 | [+2.90, +4.17] |
| pl | ersatz,opus100,ud | 91.40 | 86.30 | +5.11 | [+4.54, +5.69] |
| ru | ud | 58.99 | 53.15 | +5.84 | [+2.90, +8.71] |
| ta | ersatz,opus100,ud | 79.93 | 74.55 | +5.39 | [+3.49, +6.96] |
| th | opus100 | 68.02 | 64.96 | +3.06 | [+1.57, +4.55] |
| tr | opus100,ud | 94.20 | 93.95 | +0.25 | [-0.33, +0.84] |
| vi | opus100,ud | 88.44 | 85.06 | +3.39 | [+2.37, +4.39] |
| zh | opus100,ud | 84.56 | 82.93 | +1.63 | [+0.86, +2.41] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s2/export) | 52.76 |
| macro F1 B (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s2/export) | 36.04 |
| difference A-B (points) | +16.72 |
| percentile 95% CI (points) | [+16.29, +17.33] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 39.58 | 24.26 | +15.32 | [+13.35, +21.56] |
| de | opus100,ud | 54.01 | 30.74 | +23.28 | [+21.06, +25.47] |
| el | opus100,ud | 51.28 | 29.71 | +21.58 | [+19.07, +24.05] |
| en | opus100,ud | 54.01 | 25.01 | +29.00 | [+27.06, +31.04] |
| es | opus100,ud | 43.48 | 23.26 | +20.22 | [+18.50, +21.95] |
| fa | opus100,ud | 64.57 | 50.62 | +13.96 | [+12.57, +15.36] |
| fi | opus100,ud | 49.06 | 23.91 | +25.15 | [+23.44, +26.85] |
| fr | ud | 51.51 | 32.38 | +19.13 | [+16.71, +21.61] |
| he | opus100,ud | 45.71 | 24.77 | +20.94 | [+17.69, +24.01] |
| hi | ersatz,opus100,ud | 72.76 | 65.00 | +7.76 | [+7.02, +8.53] |
| it | opus100,ud | 40.55 | 25.77 | +14.79 | [+12.14, +17.52] |
| ja | ersatz,opus100,ud | 60.27 | 44.63 | +15.65 | [+14.26, +17.01] |
| ko | opus100,ud | 83.04 | 75.84 | +7.20 | [+6.32, +8.10] |
| pl | ersatz,opus100,ud | 42.71 | 18.31 | +24.40 | [+23.09, +25.69] |
| ru | ud | 40.74 | 24.90 | +15.84 | [+12.37, +19.36] |
| ta | ersatz,opus100,ud | 70.17 | 60.25 | +9.91 | [+7.62, +11.95] |
| th | opus100 | 63.06 | 60.05 | +3.01 | [+1.46, +4.53] |
| tr | opus100,ud | 58.94 | 47.79 | +11.15 | [+9.59, +12.69] |
| vi | opus100,ud | 37.83 | 17.20 | +20.63 | [+18.69, +22.60] |
| zh | opus100,ud | 32.00 | 16.40 | +15.59 | [+13.08, +18.11] |
