# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs tool:segtok:default:segtok-1.5.11

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 5.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 82.74 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 67.71 |
| difference A-B (points) | +15.02 |
| percentile 95% CI (points) | [+14.74, +15.35] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.65 | 66.85 | +0.79 | [+0.14, +2.82] |
| de | opus100,ud | 87.14 | 84.59 | +2.55 | [+1.86, +3.25] |
| el | opus100,ud | 93.18 | 88.71 | +4.46 | [+3.50, +5.43] |
| en | opus100,ud | 91.03 | 90.81 | +0.22 | [-0.50, +0.92] |
| es | opus100,ud | 93.79 | 93.41 | +0.39 | [-0.22, +0.93] |
| fa | opus100,ud | 74.09 | 67.77 | +6.32 | [+5.30, +7.41] |
| fi | opus100,ud | 93.61 | 92.96 | +0.65 | [+0.09, +1.24] |
| fr | ud | 98.53 | 95.78 | +2.75 | [+2.01, +3.49] |
| he | opus100,ud | 91.63 | 91.60 | +0.03 | [-0.67, +0.62] |
| hi | ersatz,opus100,ud | 81.61 | 25.74 | +55.87 | [+54.89, +56.86] |
| it | opus100,ud | 92.27 | 90.40 | +1.87 | [+0.88, +2.92] |
| ja | ersatz,opus100,ud | 77.83 | 0.00 | +77.83 | [+76.97, +78.68] |
| ko | opus100,ud | 83.05 | 75.94 | +7.11 | [+6.20, +8.08] |
| pl | ersatz,opus100,ud | 92.27 | 91.39 | +0.88 | [+0.54, +1.24] |
| ru | ud | 58.60 | 51.15 | +7.45 | [+4.68, +10.44] |
| ta | ersatz,opus100,ud | 79.98 | 76.30 | +3.68 | [+0.95, +7.26] |
| th | opus100 | 23.97 | 25.84 | -1.87 | [-3.71, -0.00] |
| tr | opus100,ud | 94.34 | 95.11 | -0.78 | [-1.32, -0.29] |
| vi | opus100,ud | 93.58 | 49.95 | +43.63 | [+42.28, +44.97] |
| zh | opus100,ud | 86.62 | 0.00 | +86.62 | [+85.67, +87.54] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 18.47 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 3.74 |
| difference A-B (points) | +14.73 |
| percentile 95% CI (points) | [+14.43, +15.05] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.07 | 3.77 | -0.70 | [-1.40, +0.25] |
| de | opus100,ud | 6.81 | 2.43 | +4.38 | [+2.97, +5.88] |
| el | opus100,ud | 7.07 | 4.13 | +2.94 | [+1.01, +5.08] |
| en | opus100,ud | 2.75 | 2.45 | +0.31 | [-0.17, +0.83] |
| es | opus100,ud | 3.84 | 3.38 | +0.46 | [+0.01, +0.94] |
| fa | opus100,ud | 39.31 | 2.72 | +36.59 | [+34.82, +38.35] |
| fi | opus100,ud | 4.16 | 2.54 | +1.62 | [+0.82, +2.51] |
| fr | ud | 2.36 | 1.19 | +1.17 | [+0.44, +2.03] |
| he | opus100,ud | 3.08 | 1.93 | +1.15 | [+0.74, +1.61] |
| hi | ersatz,opus100,ud | 64.68 | 1.78 | +62.90 | [+61.79, +64.00] |
| it | opus100,ud | 4.05 | 3.25 | +0.80 | [-0.23, +2.02] |
| ja | ersatz,opus100,ud | 40.98 | 0.00 | +40.98 | [+39.21, +42.74] |
| ko | opus100,ud | 73.33 | 4.59 | +68.74 | [+67.36, +70.08] |
| pl | ersatz,opus100,ud | 3.54 | 3.83 | -0.29 | [-0.67, +0.09] |
| ru | ud | 6.95 | 5.84 | +1.11 | [+0.03, +2.32] |
| ta | ersatz,opus100,ud | 61.28 | 5.22 | +56.06 | [+53.25, +58.94] |
| th | opus100 | 3.89 | 6.97 | -3.08 | [-5.09, -1.16] |
| tr | opus100,ud | 27.35 | 8.66 | +18.69 | [+16.28, +21.14] |
| vi | opus100,ud | 9.45 | 10.05 | -0.61 | [-1.08, -0.18] |
| zh | opus100,ud | 1.36 | 0.00 | +1.36 | [+0.79, +2.04] |
