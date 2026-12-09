# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs tool:syntok:default:syntok-1.4.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 82.74 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 69.93 |
| difference A-B (points) | +12.81 |
| percentile 95% CI (points) | [+12.56, +13.12] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.65 | 67.71 | -0.06 | [-0.57, +1.78] |
| de | opus100,ud | 87.14 | 83.32 | +3.82 | [+3.03, +4.61] |
| el | opus100,ud | 93.18 | 93.93 | -0.75 | [-1.52, +0.05] |
| en | opus100,ud | 91.03 | 90.84 | +0.20 | [-0.54, +0.92] |
| es | opus100,ud | 93.79 | 93.14 | +0.66 | [+0.01, +1.26] |
| fa | opus100,ud | 74.09 | 70.27 | +3.82 | [+2.98, +4.73] |
| fi | opus100,ud | 93.61 | 92.59 | +1.02 | [+0.38, +1.68] |
| fr | ud | 98.53 | 97.01 | +1.52 | [+0.86, +2.22] |
| he | opus100,ud | 91.63 | 91.34 | +0.29 | [-0.54, +1.11] |
| hi | ersatz,opus100,ud | 81.61 | 26.05 | +55.56 | [+54.58, +56.55] |
| it | opus100,ud | 92.27 | 87.93 | +4.34 | [+2.77, +6.08] |
| ja | ersatz,opus100,ud | 77.83 | 0.00 | +77.83 | [+76.97, +78.68] |
| ko | opus100,ud | 83.05 | 74.80 | +8.24 | [+7.30, +9.21] |
| pl | ersatz,opus100,ud | 92.27 | 92.27 | +0.00 | [-0.35, +0.36] |
| ru | ud | 58.60 | 46.64 | +11.96 | [+8.75, +15.33] |
| ta | ersatz,opus100,ud | 79.98 | 76.06 | +3.92 | [+1.98, +6.21] |
| th | opus100 | 23.97 | 27.10 | -3.13 | [-4.93, -1.32] |
| tr | opus100,ud | 94.34 | 95.06 | -0.72 | [-1.27, -0.17] |
| vi | opus100,ud | 93.58 | 92.47 | +1.10 | [+0.38, +1.83] |
| zh | opus100,ud | 86.62 | 0.09 | +86.53 | [+85.55, +87.47] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 18.47 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 1.15 |
| difference A-B (points) | +17.32 |
| percentile 95% CI (points) | [+16.97, +17.68] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.07 | 3.64 | -0.57 | [-1.27, +0.37] |
| de | opus100,ud | 6.81 | 0.17 | +6.64 | [+5.09, +8.25] |
| el | opus100,ud | 7.07 | 0.00 | +7.07 | [+5.04, +9.31] |
| en | opus100,ud | 2.75 | 0.00 | +2.75 | [+1.97, +3.61] |
| es | opus100,ud | 3.84 | 0.00 | +3.84 | [+3.00, +4.74] |
| fa | opus100,ud | 39.31 | 2.52 | +36.79 | [+35.02, +38.53] |
| fi | opus100,ud | 4.16 | 0.00 | +4.16 | [+3.17, +5.22] |
| fr | ud | 2.36 | 0.00 | +2.36 | [+1.32, +3.53] |
| he | opus100,ud | 3.08 | 1.73 | +1.35 | [+0.85, +1.90] |
| hi | ersatz,opus100,ud | 64.68 | 1.61 | +63.07 | [+61.96, +64.17] |
| it | opus100,ud | 4.05 | 0.11 | +3.94 | [+2.81, +5.26] |
| ja | ersatz,opus100,ud | 40.98 | 0.00 | +40.98 | [+39.21, +42.74] |
| ko | opus100,ud | 73.33 | 3.94 | +69.39 | [+68.01, +70.68] |
| pl | ersatz,opus100,ud | 3.54 | 0.02 | +3.52 | [+2.88, +4.17] |
| ru | ud | 6.95 | 0.00 | +6.95 | [+4.01, +10.15] |
| ta | ersatz,opus100,ud | 61.28 | 4.81 | +56.47 | [+53.66, +59.35] |
| th | opus100 | 3.89 | 4.18 | -0.30 | [-2.13, +1.52] |
| tr | opus100,ud | 27.35 | 0.16 | +27.19 | [+25.07, +29.38] |
| vi | opus100,ud | 9.45 | 0.06 | +9.39 | [+7.82, +10.97] |
| zh | opus100,ud | 1.36 | 0.00 | +1.36 | [+0.79, +2.04] |
