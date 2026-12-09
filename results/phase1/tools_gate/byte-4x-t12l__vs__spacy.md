# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs tool:spacy:xx_sent_ud:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 5.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 82.53 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 69.91 |
| difference A-B (points) | +12.62 |
| percentile 95% CI (points) | [+12.30, +12.92] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 68.29 | 69.80 | -1.51 | [-2.89, -0.80] |
| de | opus100,ud | 86.72 | 83.79 | +2.93 | [+1.98, +3.90] |
| el | opus100,ud | 93.31 | 91.45 | +1.86 | [+0.98, +2.73] |
| en | opus100,ud | 90.53 | 91.55 | -1.02 | [-1.74, -0.38] |
| es | opus100,ud | 93.60 | 93.99 | -0.38 | [-0.88, +0.11] |
| fa | opus100,ud | 74.24 | 77.26 | -3.01 | [-3.85, -2.21] |
| fi | opus100,ud | 93.64 | 93.12 | +0.52 | [-0.13, +1.19] |
| fr | ud | 98.29 | 97.43 | +0.86 | [+0.25, +1.51] |
| he | opus100,ud | 91.94 | 91.88 | +0.07 | [-0.49, +0.64] |
| hi | ersatz,opus100,ud | 81.83 | 26.83 | +55.00 | [+54.00, +56.00] |
| it | opus100,ud | 92.37 | 88.02 | +4.35 | [+3.15, +5.69] |
| ja | ersatz,opus100,ud | 77.10 | 0.05 | +77.06 | [+76.17, +77.91] |
| ko | opus100,ud | 81.56 | 76.36 | +5.20 | [+4.22, +6.18] |
| pl | ersatz,opus100,ud | 92.13 | 92.29 | -0.16 | [-0.53, +0.24] |
| ru | ud | 58.57 | 59.51 | -0.94 | [-4.16, +2.45] |
| ta | ersatz,opus100,ud | 79.58 | 54.71 | +24.87 | [+21.29, +28.33] |
| th | opus100 | 22.32 | 21.68 | +0.64 | [-1.28, +2.59] |
| tr | opus100,ud | 94.27 | 95.10 | -0.83 | [-1.33, -0.33] |
| vi | opus100,ud | 93.58 | 93.31 | +0.27 | [-0.29, +0.81] |
| zh | opus100,ud | 86.64 | 0.00 | +86.64 | [+85.69, +87.56] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 17.28 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 1.60 |
| difference A-B (points) | +15.68 |
| percentile 95% CI (points) | [+15.35, +16.02] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.46 | 3.60 | -0.14 | [-0.74, +0.67] |
| de | opus100,ud | 4.14 | 0.06 | +4.08 | [+2.95, +5.24] |
| el | opus100,ud | 5.32 | 2.26 | +3.06 | [+1.76, +4.52] |
| en | opus100,ud | 2.23 | 0.00 | +2.23 | [+1.54, +2.99] |
| es | opus100,ud | 2.82 | 0.00 | +2.82 | [+2.10, +3.59] |
| fa | opus100,ud | 36.87 | 2.48 | +34.40 | [+32.64, +36.16] |
| fi | opus100,ud | 3.50 | 0.00 | +3.50 | [+2.63, +4.45] |
| fr | ud | 1.34 | 0.00 | +1.34 | [+0.45, +2.36] |
| he | opus100,ud | 2.08 | 1.77 | +0.31 | [+0.07, +0.59] |
| hi | ersatz,opus100,ud | 62.80 | 1.58 | +61.21 | [+60.02, +62.42] |
| it | opus100,ud | 3.01 | 0.06 | +2.96 | [+2.08, +3.92] |
| ja | ersatz,opus100,ud | 40.12 | 0.00 | +40.12 | [+38.34, +41.87] |
| ko | opus100,ud | 72.23 | 7.83 | +64.40 | [+62.86, +65.94] |
| pl | ersatz,opus100,ud | 2.73 | 0.05 | +2.68 | [+2.11, +3.26] |
| ru | ud | 6.42 | 1.85 | +4.58 | [+1.50, +8.00] |
| ta | ersatz,opus100,ud | 59.13 | 4.46 | +54.67 | [+52.09, +57.20] |
| th | opus100 | 6.53 | 4.24 | +2.29 | [+0.18, +4.41] |
| tr | opus100,ud | 24.16 | 0.00 | +24.16 | [+21.99, +26.42] |
| vi | opus100,ud | 6.17 | 1.82 | +4.35 | [+3.19, +5.52] |
| zh | opus100,ud | 0.54 | 0.00 | +0.54 | [+0.22, +0.87] |
