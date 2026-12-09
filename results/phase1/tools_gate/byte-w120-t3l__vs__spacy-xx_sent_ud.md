# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs tool:spacy:xx_sent_ud:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.6s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 82.86 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 69.91 |
| difference A-B (points) | +12.95 |
| percentile 95% CI (points) | [+12.61, +13.26] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.51 | 69.80 | -2.30 | [-4.08, -1.43] |
| de | opus100,ud | 87.50 | 83.79 | +3.71 | [+2.78, +4.69] |
| el | opus100,ud | 93.96 | 91.45 | +2.50 | [+1.71, +3.31] |
| en | opus100,ud | 91.34 | 91.55 | -0.21 | [-0.95, +0.47] |
| es | opus100,ud | 93.94 | 93.99 | -0.05 | [-0.62, +0.52] |
| fa | opus100,ud | 74.85 | 77.26 | -2.41 | [-3.12, -1.69] |
| fi | opus100,ud | 93.74 | 93.12 | +0.62 | [+0.04, +1.22] |
| fr | ud | 98.42 | 97.43 | +0.99 | [+0.28, +1.70] |
| he | opus100,ud | 92.40 | 91.88 | +0.52 | [-0.07, +1.17] |
| hi | ersatz,opus100,ud | 82.08 | 26.83 | +55.25 | [+54.24, +56.25] |
| it | opus100,ud | 93.26 | 88.02 | +5.24 | [+3.94, +6.71] |
| ja | ersatz,opus100,ud | 77.70 | 0.05 | +77.65 | [+76.75, +78.54] |
| ko | opus100,ud | 83.12 | 76.36 | +6.77 | [+5.83, +7.72] |
| pl | ersatz,opus100,ud | 92.09 | 92.29 | -0.19 | [-0.61, +0.23] |
| ru | ud | 58.84 | 59.51 | -0.67 | [-4.04, +2.92] |
| ta | ersatz,opus100,ud | 79.88 | 54.71 | +25.17 | [+21.55, +28.73] |
| th | opus100 | 21.61 | 21.68 | -0.07 | [-2.03, +1.86] |
| tr | opus100,ud | 94.49 | 95.10 | -0.61 | [-1.16, -0.06] |
| vi | opus100,ud | 93.73 | 93.31 | +0.42 | [-0.18, +1.02] |
| zh | opus100,ud | 86.66 | 0.00 | +86.66 | [+85.66, +87.64] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 18.06 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 1.60 |
| difference A-B (points) | +16.46 |
| percentile 95% CI (points) | [+16.08, +16.85] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 2.46 | 3.60 | -1.14 | [-2.03, -0.07] |
| de | opus100,ud | 7.74 | 0.06 | +7.69 | [+6.03, +9.39] |
| el | opus100,ud | 6.80 | 2.26 | +4.54 | [+2.21, +7.21] |
| en | opus100,ud | 2.95 | 0.00 | +2.95 | [+2.08, +3.92] |
| es | opus100,ud | 2.80 | 0.00 | +2.80 | [+2.06, +3.57] |
| fa | opus100,ud | 33.39 | 2.48 | +30.91 | [+29.01, +32.70] |
| fi | opus100,ud | 4.51 | 0.00 | +4.51 | [+3.43, +5.66] |
| fr | ud | 4.07 | 0.00 | +4.07 | [+2.64, +5.54] |
| he | opus100,ud | 3.33 | 1.77 | +1.56 | [+1.05, +2.13] |
| hi | ersatz,opus100,ud | 63.99 | 1.58 | +62.41 | [+61.31, +63.50] |
| it | opus100,ud | 3.50 | 0.06 | +3.44 | [+2.42, +4.56] |
| ja | ersatz,opus100,ud | 37.63 | 0.00 | +37.63 | [+35.72, +39.48] |
| ko | opus100,ud | 74.39 | 7.83 | +66.56 | [+65.00, +68.10] |
| pl | ersatz,opus100,ud | 2.71 | 0.05 | +2.66 | [+2.09, +3.24] |
| ru | ud | 7.18 | 1.85 | +5.34 | [+2.24, +8.69] |
| ta | ersatz,opus100,ud | 60.43 | 4.46 | +55.97 | [+53.00, +59.12] |
| th | opus100 | 4.12 | 4.24 | -0.12 | [-1.92, +1.69] |
| tr | opus100,ud | 29.43 | 0.00 | +29.43 | [+27.21, +31.65] |
| vi | opus100,ud | 8.20 | 1.82 | +6.39 | [+4.94, +7.81] |
| zh | opus100,ud | 1.50 | 0.00 | +1.50 | [+0.80, +2.32] |
