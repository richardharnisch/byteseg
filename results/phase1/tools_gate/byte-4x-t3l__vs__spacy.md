# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs tool:spacy:xx_sent_ud:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 5.0s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 82.74 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 69.91 |
| difference A-B (points) | +12.83 |
| percentile 95% CI (points) | [+12.50, +13.14] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.65 | 69.80 | -2.16 | [-3.84, -1.24] |
| de | opus100,ud | 87.14 | 83.79 | +3.35 | [+2.38, +4.35] |
| el | opus100,ud | 93.18 | 91.45 | +1.72 | [+0.76, +2.66] |
| en | opus100,ud | 91.03 | 91.55 | -0.52 | [-1.16, +0.07] |
| es | opus100,ud | 93.79 | 93.99 | -0.19 | [-0.72, +0.34] |
| fa | opus100,ud | 74.09 | 77.26 | -3.17 | [-4.00, -2.34] |
| fi | opus100,ud | 93.61 | 93.12 | +0.49 | [-0.11, +1.11] |
| fr | ud | 98.53 | 97.43 | +1.10 | [+0.50, +1.73] |
| he | opus100,ud | 91.63 | 91.88 | -0.25 | [-1.07, +0.50] |
| hi | ersatz,opus100,ud | 81.61 | 26.83 | +54.78 | [+53.77, +55.79] |
| it | opus100,ud | 92.27 | 88.02 | +4.24 | [+3.13, +5.45] |
| ja | ersatz,opus100,ud | 77.83 | 0.05 | +77.78 | [+76.92, +78.63] |
| ko | opus100,ud | 83.05 | 76.36 | +6.69 | [+5.77, +7.63] |
| pl | ersatz,opus100,ud | 92.27 | 92.29 | -0.02 | [-0.40, +0.38] |
| ru | ud | 58.60 | 59.51 | -0.91 | [-4.29, +2.75] |
| ta | ersatz,opus100,ud | 79.98 | 54.71 | +25.27 | [+21.77, +28.60] |
| th | opus100 | 23.97 | 21.68 | +2.29 | [+0.40, +4.21] |
| tr | opus100,ud | 94.34 | 95.10 | -0.76 | [-1.29, -0.22] |
| vi | opus100,ud | 93.58 | 93.31 | +0.27 | [-0.27, +0.80] |
| zh | opus100,ud | 86.62 | 0.00 | +86.62 | [+85.67, +87.54] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 18.47 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 1.60 |
| difference A-B (points) | +16.86 |
| percentile 95% CI (points) | [+16.51, +17.23] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.07 | 3.60 | -0.53 | [-1.19, +0.41] |
| de | opus100,ud | 6.81 | 0.06 | +6.75 | [+5.21, +8.36] |
| el | opus100,ud | 7.07 | 2.26 | +4.81 | [+2.79, +6.98] |
| en | opus100,ud | 2.75 | 0.00 | +2.75 | [+1.97, +3.61] |
| es | opus100,ud | 3.84 | 0.00 | +3.84 | [+3.00, +4.74] |
| fa | opus100,ud | 39.31 | 2.48 | +36.84 | [+35.07, +38.59] |
| fi | opus100,ud | 4.16 | 0.00 | +4.16 | [+3.17, +5.22] |
| fr | ud | 2.36 | 0.00 | +2.36 | [+1.32, +3.53] |
| he | opus100,ud | 3.08 | 1.77 | +1.31 | [+0.83, +1.84] |
| hi | ersatz,opus100,ud | 64.68 | 1.58 | +63.09 | [+61.98, +64.20] |
| it | opus100,ud | 4.05 | 0.06 | +4.00 | [+2.85, +5.32] |
| ja | ersatz,opus100,ud | 40.98 | 0.00 | +40.98 | [+39.21, +42.74] |
| ko | opus100,ud | 73.33 | 7.83 | +65.50 | [+63.99, +66.99] |
| pl | ersatz,opus100,ud | 3.54 | 0.05 | +3.49 | [+2.86, +4.15] |
| ru | ud | 6.95 | 1.85 | +5.10 | [+1.96, +8.42] |
| ta | ersatz,opus100,ud | 61.28 | 4.46 | +56.82 | [+54.35, +59.57] |
| th | opus100 | 3.89 | 4.24 | -0.35 | [-2.20, +1.48] |
| tr | opus100,ud | 27.35 | 0.00 | +27.35 | [+25.28, +29.52] |
| vi | opus100,ud | 9.45 | 1.82 | +7.63 | [+6.25, +9.04] |
| zh | opus100,ud | 1.36 | 0.00 | +1.36 | [+0.79, +2.04] |
