# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs tool:segtok:default:segtok-1.5.11

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 82.53 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 67.71 |
| difference A-B (points) | +14.81 |
| percentile 95% CI (points) | [+14.53, +15.15] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 68.29 | 66.85 | +1.44 | [+0.62, +3.71] |
| de | opus100,ud | 86.72 | 84.59 | +2.13 | [+1.46, +2.81] |
| el | opus100,ud | 93.31 | 88.71 | +4.60 | [+3.74, +5.48] |
| en | opus100,ud | 90.53 | 90.81 | -0.28 | [-1.08, +0.48] |
| es | opus100,ud | 93.60 | 93.41 | +0.20 | [-0.40, +0.71] |
| fa | opus100,ud | 74.24 | 67.77 | +6.48 | [+5.39, +7.58] |
| fi | opus100,ud | 93.64 | 92.96 | +0.68 | [+0.14, +1.29] |
| fr | ud | 98.29 | 95.78 | +2.51 | [+1.80, +3.23] |
| he | opus100,ud | 91.94 | 91.60 | +0.34 | [-0.09, +0.75] |
| hi | ersatz,opus100,ud | 81.83 | 25.74 | +56.09 | [+55.12, +57.09] |
| it | opus100,ud | 92.37 | 90.40 | +1.97 | [+1.06, +2.94] |
| ja | ersatz,opus100,ud | 77.10 | 0.00 | +77.10 | [+76.22, +77.96] |
| ko | opus100,ud | 81.56 | 75.94 | +5.62 | [+4.63, +6.63] |
| pl | ersatz,opus100,ud | 92.13 | 91.39 | +0.74 | [+0.40, +1.10] |
| ru | ud | 58.57 | 51.15 | +7.42 | [+4.77, +10.26] |
| ta | ersatz,opus100,ud | 79.58 | 76.30 | +3.28 | [+0.36, +6.96] |
| th | opus100 | 22.32 | 25.84 | -3.52 | [-5.38, -1.65] |
| tr | opus100,ud | 94.27 | 95.11 | -0.84 | [-1.37, -0.35] |
| vi | opus100,ud | 93.58 | 49.95 | +43.63 | [+42.19, +45.03] |
| zh | opus100,ud | 86.64 | 0.00 | +86.64 | [+85.69, +87.56] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 17.28 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 3.74 |
| difference A-B (points) | +13.54 |
| percentile 95% CI (points) | [+13.26, +13.85] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.46 | 3.77 | -0.31 | [-0.94, +0.51] |
| de | opus100,ud | 4.14 | 2.43 | +1.71 | [+0.61, +2.86] |
| el | opus100,ud | 5.32 | 4.13 | +1.20 | [-0.04, +2.55] |
| en | opus100,ud | 2.23 | 2.45 | -0.21 | [-0.74, +0.31] |
| es | opus100,ud | 2.82 | 3.38 | -0.56 | [-1.06, -0.07] |
| fa | opus100,ud | 36.87 | 2.72 | +34.15 | [+32.38, +35.93] |
| fi | opus100,ud | 3.50 | 2.54 | +0.96 | [+0.29, +1.66] |
| fr | ud | 1.34 | 1.19 | +0.14 | [-0.45, +0.85] |
| he | opus100,ud | 2.08 | 1.93 | +0.15 | [-0.00, +0.35] |
| hi | ersatz,opus100,ud | 62.80 | 1.78 | +61.02 | [+59.83, +62.20] |
| it | opus100,ud | 3.01 | 3.25 | -0.24 | [-1.04, +0.58] |
| ja | ersatz,opus100,ud | 40.12 | 0.00 | +40.12 | [+38.34, +41.87] |
| ko | opus100,ud | 72.23 | 4.59 | +67.64 | [+66.27, +69.00] |
| pl | ersatz,opus100,ud | 2.73 | 3.83 | -1.10 | [-1.55, -0.68] |
| ru | ud | 6.42 | 5.84 | +0.59 | [-0.29, +1.61] |
| ta | ersatz,opus100,ud | 59.13 | 5.22 | +53.91 | [+50.96, +56.70] |
| th | opus100 | 6.53 | 6.97 | -0.44 | [-2.60, +1.65] |
| tr | opus100,ud | 24.16 | 8.66 | +15.50 | [+13.04, +18.04] |
| vi | opus100,ud | 6.17 | 10.05 | -3.89 | [-5.04, -2.79] |
| zh | opus100,ud | 0.54 | 0.00 | +0.54 | [+0.22, +0.87] |
