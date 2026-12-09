# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs tool:syntok:default:syntok-1.4.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 5.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 82.53 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 69.93 |
| difference A-B (points) | +12.60 |
| percentile 95% CI (points) | [+12.34, +12.91] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 68.29 | 67.71 | +0.58 | [-0.07, +2.69] |
| de | opus100,ud | 86.72 | 83.32 | +3.40 | [+2.59, +4.24] |
| el | opus100,ud | 93.31 | 93.93 | -0.62 | [-1.47, +0.20] |
| en | opus100,ud | 90.53 | 90.84 | -0.30 | [-1.11, +0.47] |
| es | opus100,ud | 93.60 | 93.14 | +0.47 | [-0.13, +1.01] |
| fa | opus100,ud | 74.24 | 70.27 | +3.98 | [+3.10, +4.89] |
| fi | opus100,ud | 93.64 | 92.59 | +1.05 | [+0.43, +1.72] |
| fr | ud | 98.29 | 97.01 | +1.28 | [+0.63, +1.98] |
| he | opus100,ud | 91.94 | 91.34 | +0.60 | [+0.01, +1.27] |
| hi | ersatz,opus100,ud | 81.83 | 26.05 | +55.78 | [+54.81, +56.77] |
| it | opus100,ud | 92.37 | 87.93 | +4.45 | [+2.75, +6.33] |
| ja | ersatz,opus100,ud | 77.10 | 0.00 | +77.10 | [+76.22, +77.96] |
| ko | opus100,ud | 81.56 | 74.80 | +6.75 | [+5.81, +7.72] |
| pl | ersatz,opus100,ud | 92.13 | 92.27 | -0.14 | [-0.48, +0.22] |
| ru | ud | 58.57 | 46.64 | +11.93 | [+9.03, +15.10] |
| ta | ersatz,opus100,ud | 79.58 | 76.06 | +3.52 | [+1.38, +5.90] |
| th | opus100 | 22.32 | 27.10 | -4.78 | [-6.63, -2.92] |
| tr | opus100,ud | 94.27 | 95.06 | -0.79 | [-1.30, -0.29] |
| vi | opus100,ud | 93.58 | 92.47 | +1.11 | [+0.35, +1.87] |
| zh | opus100,ud | 86.64 | 0.09 | +86.55 | [+85.57, +87.50] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 17.28 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 1.15 |
| difference A-B (points) | +16.13 |
| percentile 95% CI (points) | [+15.80, +16.47] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.46 | 3.64 | -0.18 | [-0.81, +0.65] |
| de | opus100,ud | 4.14 | 0.17 | +3.96 | [+2.85, +5.13] |
| el | opus100,ud | 5.32 | 0.00 | +5.32 | [+3.95, +6.82] |
| en | opus100,ud | 2.23 | 0.00 | +2.23 | [+1.54, +2.99] |
| es | opus100,ud | 2.82 | 0.00 | +2.82 | [+2.10, +3.59] |
| fa | opus100,ud | 36.87 | 2.52 | +34.35 | [+32.59, +36.11] |
| fi | opus100,ud | 3.50 | 0.00 | +3.50 | [+2.63, +4.45] |
| fr | ud | 1.34 | 0.00 | +1.34 | [+0.45, +2.36] |
| he | opus100,ud | 2.08 | 1.73 | +0.35 | [+0.10, +0.65] |
| hi | ersatz,opus100,ud | 62.80 | 1.61 | +61.19 | [+60.01, +62.38] |
| it | opus100,ud | 3.01 | 0.11 | +2.90 | [+2.03, +3.86] |
| ja | ersatz,opus100,ud | 40.12 | 0.00 | +40.12 | [+38.34, +41.87] |
| ko | opus100,ud | 72.23 | 3.94 | +68.29 | [+66.92, +69.62] |
| pl | ersatz,opus100,ud | 2.73 | 0.02 | +2.70 | [+2.15, +3.29] |
| ru | ud | 6.42 | 0.00 | +6.42 | [+3.58, +9.73] |
| ta | ersatz,opus100,ud | 59.13 | 4.81 | +54.32 | [+51.36, +57.16] |
| th | opus100 | 6.53 | 4.18 | +2.35 | [+0.40, +4.28] |
| tr | opus100,ud | 24.16 | 0.16 | +24.00 | [+21.80, +26.31] |
| vi | opus100,ud | 6.17 | 0.06 | +6.11 | [+4.91, +7.27] |
| zh | opus100,ud | 0.54 | 0.00 | +0.54 | [+0.22, +0.87] |
