# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs tool:spacy:xx_sent_ud:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 85.33 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 69.91 |
| difference A-B (points) | +15.42 |
| percentile 95% CI (points) | [+15.09, +15.74] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 69.80 | -4.38 | [-5.30, -3.53] |
| de | opus100,ud | 90.13 | 83.79 | +6.34 | [+5.36, +7.35] |
| el | opus100,ud | 95.96 | 91.45 | +4.51 | [+3.41, +5.69] |
| en | opus100,ud | 92.64 | 91.55 | +1.09 | [+0.53, +1.65] |
| es | opus100,ud | 94.53 | 93.99 | +0.54 | [+0.05, +1.06] |
| fa | opus100,ud | 77.03 | 77.26 | -0.23 | [-0.83, +0.37] |
| fi | opus100,ud | 94.02 | 93.12 | +0.90 | [+0.25, +1.56] |
| fr | ud | 98.91 | 97.43 | +1.48 | [+0.80, +2.17] |
| he | opus100,ud | 92.51 | 91.88 | +0.63 | [-0.07, +1.35] |
| hi | ersatz,opus100,ud | 82.85 | 26.83 | +56.02 | [+55.02, +57.03] |
| it | opus100,ud | 93.56 | 88.02 | +5.53 | [+4.20, +7.03] |
| ja | ersatz,opus100,ud | 81.04 | 0.05 | +80.99 | [+80.20, +81.77] |
| ko | opus100,ud | 86.53 | 76.36 | +10.17 | [+9.16, +11.21] |
| pl | ersatz,opus100,ud | 93.92 | 92.29 | +1.63 | [+1.21, +2.06] |
| ru | ud | 65.83 | 59.51 | +6.32 | [+3.51, +9.33] |
| ta | ersatz,opus100,ud | 80.95 | 54.71 | +26.24 | [+22.41, +29.94] |
| th | opus100 | 44.80 | 21.68 | +23.12 | [+20.31, +25.84] |
| tr | opus100,ud | 95.32 | 95.10 | +0.22 | [-0.25, +0.70] |
| vi | opus100,ud | 94.40 | 93.31 | +1.09 | [+0.48, +1.71] |
| zh | opus100,ud | 86.17 | 0.00 | +86.17 | [+85.16, +87.16] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 38.43 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 1.60 |
| difference A-B (points) | +36.83 |
| percentile 95% CI (points) | [+36.30, +37.43] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.35 | 3.60 | +19.75 | [+17.13, +24.53] |
| de | opus100,ud | 44.49 | 0.06 | +44.43 | [+42.19, +46.57] |
| el | opus100,ud | 35.52 | 2.26 | +33.26 | [+30.55, +35.91] |
| en | opus100,ud | 30.74 | 0.00 | +30.74 | [+28.46, +33.02] |
| es | opus100,ud | 24.00 | 0.00 | +24.00 | [+22.26, +25.71] |
| fa | opus100,ud | 50.56 | 2.48 | +48.08 | [+46.40, +49.73] |
| fi | opus100,ud | 31.61 | 0.00 | +31.61 | [+29.44, +33.77] |
| fr | ud | 36.18 | 0.00 | +36.18 | [+32.75, +39.58] |
| he | opus100,ud | 33.84 | 1.77 | +32.07 | [+28.63, +35.44] |
| hi | ersatz,opus100,ud | 68.57 | 1.58 | +66.99 | [+65.92, +68.05] |
| it | opus100,ud | 23.41 | 0.06 | +23.36 | [+20.71, +26.11] |
| ja | ersatz,opus100,ud | 53.36 | 0.00 | +53.36 | [+51.59, +55.03] |
| ko | opus100,ud | 80.36 | 7.83 | +72.53 | [+70.99, +74.02] |
| pl | ersatz,opus100,ud | 23.64 | 0.05 | +23.59 | [+22.21, +24.95] |
| ru | ud | 27.78 | 1.85 | +25.94 | [+22.39, +29.60] |
| ta | ersatz,opus100,ud | 66.15 | 4.46 | +61.69 | [+59.56, +63.79] |
| th | opus100 | 34.08 | 4.24 | +29.84 | [+26.82, +32.86] |
| tr | opus100,ud | 42.49 | 0.00 | +42.49 | [+39.93, +45.07] |
| vi | opus100,ud | 20.43 | 1.82 | +18.62 | [+16.68, +20.53] |
| zh | opus100,ud | 18.01 | 0.00 | +18.01 | [+15.80, +20.20] |
