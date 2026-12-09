# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs tool:segtok:default:segtok-1.5.11

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 82.86 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 67.71 |
| difference A-B (points) | +15.14 |
| percentile 95% CI (points) | [+14.84, +15.48] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.51 | 66.85 | +0.66 | [-0.08, +2.61] |
| de | opus100,ud | 87.50 | 84.59 | +2.91 | [+2.22, +3.61] |
| el | opus100,ud | 93.96 | 88.71 | +5.25 | [+4.35, +6.18] |
| en | opus100,ud | 91.34 | 90.81 | +0.53 | [-0.30, +1.35] |
| es | opus100,ud | 93.94 | 93.41 | +0.53 | [-0.22, +1.17] |
| fa | opus100,ud | 74.85 | 67.77 | +7.08 | [+5.92, +8.25] |
| fi | opus100,ud | 93.74 | 92.96 | +0.79 | [+0.18, +1.44] |
| fr | ud | 98.42 | 95.78 | +2.64 | [+1.88, +3.41] |
| he | opus100,ud | 92.40 | 91.60 | +0.80 | [+0.37, +1.24] |
| hi | ersatz,opus100,ud | 82.08 | 25.74 | +56.34 | [+55.37, +57.33] |
| it | opus100,ud | 93.26 | 90.40 | +2.86 | [+1.83, +3.91] |
| ja | ersatz,opus100,ud | 77.70 | 0.00 | +77.70 | [+76.80, +78.59] |
| ko | opus100,ud | 83.12 | 75.94 | +7.19 | [+6.25, +8.15] |
| pl | ersatz,opus100,ud | 92.09 | 91.39 | +0.70 | [+0.31, +1.10] |
| ru | ud | 58.84 | 51.15 | +7.69 | [+4.71, +10.88] |
| ta | ersatz,opus100,ud | 79.88 | 76.30 | +3.58 | [+0.52, +7.28] |
| th | opus100 | 21.61 | 25.84 | -4.23 | [-6.31, -2.17] |
| tr | opus100,ud | 94.49 | 95.11 | -0.62 | [-1.14, -0.14] |
| vi | opus100,ud | 93.73 | 49.95 | +43.79 | [+42.36, +45.17] |
| zh | opus100,ud | 86.66 | 0.00 | +86.66 | [+85.66, +87.64] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 18.06 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 3.74 |
| difference A-B (points) | +14.32 |
| percentile 95% CI (points) | [+13.97, +14.69] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 2.46 | 3.77 | -1.31 | [-2.21, -0.23] |
| de | opus100,ud | 7.74 | 2.43 | +5.31 | [+3.59, +7.09] |
| el | opus100,ud | 6.80 | 4.13 | +2.68 | [+0.31, +5.37] |
| en | opus100,ud | 2.95 | 2.45 | +0.51 | [-0.11, +1.22] |
| es | opus100,ud | 2.80 | 3.38 | -0.58 | [-1.29, +0.13] |
| fa | opus100,ud | 33.39 | 2.72 | +30.67 | [+28.76, +32.47] |
| fi | opus100,ud | 4.51 | 2.54 | +1.97 | [+1.01, +2.96] |
| fr | ud | 4.07 | 1.19 | +2.88 | [+1.45, +4.32] |
| he | opus100,ud | 3.33 | 1.93 | +1.40 | [+0.89, +1.96] |
| hi | ersatz,opus100,ud | 63.99 | 1.78 | +62.21 | [+61.13, +63.32] |
| it | opus100,ud | 3.50 | 3.25 | +0.25 | [-0.56, +1.18] |
| ja | ersatz,opus100,ud | 37.63 | 0.00 | +37.63 | [+35.72, +39.48] |
| ko | opus100,ud | 74.39 | 4.59 | +69.80 | [+68.42, +71.15] |
| pl | ersatz,opus100,ud | 2.71 | 3.83 | -1.12 | [-1.62, -0.64] |
| ru | ud | 7.18 | 5.84 | +1.35 | [-0.04, +2.91] |
| ta | ersatz,opus100,ud | 60.43 | 5.22 | +55.21 | [+51.88, +58.48] |
| th | opus100 | 4.12 | 6.97 | -2.84 | [-4.71, -1.01] |
| tr | opus100,ud | 29.43 | 8.66 | +20.77 | [+18.01, +23.61] |
| vi | opus100,ud | 8.20 | 10.05 | -1.85 | [-2.76, -1.02] |
| zh | opus100,ud | 1.50 | 0.00 | +1.50 | [+0.80, +2.32] |
