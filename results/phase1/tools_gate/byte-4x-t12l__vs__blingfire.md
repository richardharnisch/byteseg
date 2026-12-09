# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs tool:blingfire:default:blingfire-0.1.8

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 5.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 82.53 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 77.18 |
| difference A-B (points) | +5.34 |
| percentile 95% CI (points) | [+5.10, +5.64] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 68.29 | 71.45 | -3.17 | [-3.51, -1.89] |
| de | opus100,ud | 86.72 | 79.52 | +7.20 | [+6.01, +8.46] |
| el | opus100,ud | 93.31 | 89.38 | +3.93 | [+2.90, +4.95] |
| en | opus100,ud | 90.53 | 91.66 | -1.13 | [-1.87, -0.42] |
| es | opus100,ud | 93.60 | 92.95 | +0.66 | [-0.04, +1.34] |
| fa | opus100,ud | 74.24 | 76.92 | -2.68 | [-3.51, -1.89] |
| fi | opus100,ud | 93.64 | 91.57 | +2.06 | [+1.34, +2.85] |
| fr | ud | 98.29 | 96.52 | +1.77 | [+1.20, +2.37] |
| he | opus100,ud | 91.94 | 91.73 | +0.21 | [-0.22, +0.63] |
| hi | ersatz,opus100,ud | 81.83 | 25.75 | +56.08 | [+55.11, +57.07] |
| it | opus100,ud | 92.37 | 87.47 | +4.90 | [+3.54, +6.36] |
| ja | ersatz,opus100,ud | 77.10 | 67.63 | +9.47 | [+8.56, +10.40] |
| ko | opus100,ud | 81.56 | 74.96 | +6.60 | [+5.58, +7.62] |
| pl | ersatz,opus100,ud | 92.13 | 92.03 | +0.11 | [-0.27, +0.50] |
| ru | ud | 58.57 | 43.87 | +14.70 | [+11.59, +17.98] |
| ta | ersatz,opus100,ud | 79.58 | 77.54 | +2.04 | [+0.35, +3.85] |
| th | opus100 | 22.32 | 26.37 | -4.05 | [-5.91, -2.18] |
| tr | opus100,ud | 94.27 | 93.23 | +1.05 | [+0.42, +1.69] |
| vi | opus100,ud | 93.58 | 92.16 | +1.42 | [+0.78, +2.05] |
| zh | opus100,ud | 86.64 | 80.93 | +5.71 | [+5.04, +6.42] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 17.28 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 1.27 |
| difference A-B (points) | +16.01 |
| percentile 95% CI (points) | [+15.68, +16.35] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.46 | 3.66 | -0.21 | [-0.82, +0.62] |
| de | opus100,ud | 4.14 | 0.06 | +4.08 | [+2.96, +5.25] |
| el | opus100,ud | 5.32 | 0.00 | +5.32 | [+3.95, +6.82] |
| en | opus100,ud | 2.23 | 0.00 | +2.23 | [+1.54, +2.99] |
| es | opus100,ud | 2.82 | 0.06 | +2.76 | [+2.05, +3.53] |
| fa | opus100,ud | 36.87 | 2.47 | +34.40 | [+32.63, +36.18] |
| fi | opus100,ud | 3.50 | 0.00 | +3.50 | [+2.63, +4.45] |
| fr | ud | 1.34 | 0.00 | +1.34 | [+0.45, +2.36] |
| he | opus100,ud | 2.08 | 1.83 | +0.25 | [+0.05, +0.50] |
| hi | ersatz,opus100,ud | 62.80 | 1.73 | +61.07 | [+59.88, +62.27] |
| it | opus100,ud | 3.01 | 0.00 | +3.01 | [+2.15, +3.98] |
| ja | ersatz,opus100,ud | 40.12 | 0.00 | +40.12 | [+38.34, +41.87] |
| ko | opus100,ud | 72.23 | 4.46 | +67.77 | [+66.38, +69.11] |
| pl | ersatz,opus100,ud | 2.73 | 0.00 | +2.73 | [+2.17, +3.31] |
| ru | ud | 6.42 | 0.00 | +6.42 | [+3.58, +9.73] |
| ta | ersatz,opus100,ud | 59.13 | 4.23 | +54.90 | [+51.94, +57.72] |
| th | opus100 | 6.53 | 6.86 | -0.33 | [-2.49, +1.75] |
| tr | opus100,ud | 24.16 | 0.00 | +24.16 | [+21.99, +26.42] |
| vi | opus100,ud | 6.17 | 0.00 | +6.17 | [+4.97, +7.34] |
| zh | opus100,ud | 0.54 | 0.00 | +0.54 | [+0.22, +0.87] |
