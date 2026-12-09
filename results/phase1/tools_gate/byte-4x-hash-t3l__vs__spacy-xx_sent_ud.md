# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs tool:spacy:xx_sent_ud:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 85.38 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 69.91 |
| difference A-B (points) | +15.47 |
| percentile 95% CI (points) | [+15.16, +15.80] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.88 | 69.80 | -2.92 | [-3.48, -2.07] |
| de | opus100,ud | 89.92 | 83.79 | +6.14 | [+5.15, +7.16] |
| el | opus100,ud | 95.88 | 91.45 | +4.42 | [+3.33, +5.60] |
| en | opus100,ud | 92.81 | 91.55 | +1.26 | [+0.71, +1.80] |
| es | opus100,ud | 94.31 | 93.99 | +0.33 | [-0.16, +0.83] |
| fa | opus100,ud | 76.72 | 77.26 | -0.53 | [-1.16, +0.09] |
| fi | opus100,ud | 94.01 | 93.12 | +0.89 | [+0.21, +1.60] |
| fr | ud | 98.73 | 97.43 | +1.30 | [+0.61, +2.01] |
| he | opus100,ud | 92.61 | 91.88 | +0.73 | [+0.00, +1.51] |
| hi | ersatz,opus100,ud | 82.83 | 26.83 | +56.01 | [+54.98, +57.01] |
| it | opus100,ud | 93.78 | 88.02 | +5.75 | [+4.35, +7.32] |
| ja | ersatz,opus100,ud | 80.77 | 0.05 | +80.72 | [+79.89, +81.54] |
| ko | opus100,ud | 86.57 | 76.36 | +10.22 | [+9.17, +11.27] |
| pl | ersatz,opus100,ud | 93.69 | 92.29 | +1.40 | [+0.97, +1.85] |
| ru | ud | 63.59 | 59.51 | +4.08 | [+0.93, +7.46] |
| ta | ersatz,opus100,ud | 80.09 | 54.71 | +25.37 | [+21.86, +28.81] |
| th | opus100 | 48.72 | 21.68 | +27.04 | [+24.41, +29.72] |
| tr | opus100,ud | 94.92 | 95.10 | -0.18 | [-0.69, +0.33] |
| vi | opus100,ud | 94.43 | 93.31 | +1.13 | [+0.46, +1.80] |
| zh | opus100,ud | 86.32 | 0.00 | +86.32 | [+85.33, +87.30] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 40.63 |
| macro F1 B (tool:spacy:xx_sent_ud:spacy-3.8.18) | 1.60 |
| difference A-B (points) | +39.03 |
| percentile 95% CI (points) | [+38.52, +39.63] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.44 | 3.60 | +20.84 | [+18.35, +25.85] |
| de | opus100,ud | 46.71 | 0.06 | +46.66 | [+44.39, +48.88] |
| el | opus100,ud | 35.26 | 2.26 | +33.00 | [+29.95, +36.09] |
| en | opus100,ud | 35.15 | 0.00 | +35.15 | [+33.10, +37.18] |
| es | opus100,ud | 26.16 | 0.00 | +26.16 | [+24.36, +27.98] |
| fa | opus100,ud | 54.00 | 2.48 | +51.52 | [+49.82, +53.18] |
| fi | opus100,ud | 34.66 | 0.00 | +34.66 | [+32.58, +36.78] |
| fr | ud | 40.79 | 0.00 | +40.79 | [+37.87, +43.66] |
| he | opus100,ud | 32.83 | 1.77 | +31.06 | [+27.75, +34.19] |
| hi | ersatz,opus100,ud | 71.27 | 1.58 | +69.68 | [+68.61, +70.78] |
| it | opus100,ud | 26.08 | 0.06 | +26.03 | [+23.08, +28.89] |
| ja | ersatz,opus100,ud | 54.23 | 0.00 | +54.23 | [+52.47, +55.97] |
| ko | opus100,ud | 80.95 | 7.83 | +73.12 | [+71.63, +74.59] |
| pl | ersatz,opus100,ud | 26.79 | 0.05 | +26.74 | [+25.31, +28.15] |
| ru | ud | 25.75 | 1.85 | +23.90 | [+20.47, +27.53] |
| ta | ersatz,opus100,ud | 64.60 | 4.46 | +60.14 | [+58.00, +62.57] |
| th | opus100 | 38.95 | 4.24 | +34.71 | [+31.97, +37.41] |
| tr | opus100,ud | 47.87 | 0.00 | +47.87 | [+45.52, +50.22] |
| vi | opus100,ud | 24.37 | 1.82 | +22.55 | [+20.62, +24.42] |
| zh | opus100,ud | 21.77 | 0.00 | +21.77 | [+19.24, +24.26] |
