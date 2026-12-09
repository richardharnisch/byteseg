# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs tool:spacy:sentencizer:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 16 languages compared. Computing time: 2.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 86.00 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 81.86 |
| difference A-B (points) | +4.14 |
| percentile 95% CI (points) | [+3.73, +4.61] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 68.29 | 62.71 | +5.58 | [+4.64, +7.87] |
| de | opus100,ud | 86.72 | 83.95 | +2.77 | [+2.01, +3.54] |
| el | opus100,ud | 93.31 | 88.59 | +4.72 | [+3.67, +5.75] |
| en | opus100,ud | 90.53 | 89.01 | +1.52 | [+0.56, +2.46] |
| es | opus100,ud | 93.60 | 83.16 | +10.45 | [+9.23, +11.68] |
| fa | opus100,ud | 74.24 | 75.03 | -0.79 | [-1.68, +0.08] |
| fi | opus100,ud | 93.64 | 91.30 | +2.34 | [+1.50, +3.25] |
| fr | ud | 98.29 | 97.59 | +0.70 | [+0.04, +1.39] |
| he | opus100,ud | 91.94 | 92.07 | -0.12 | [-0.94, +0.88] |
| hi | ersatz,opus100,ud | 81.83 | 79.41 | +2.42 | [+1.77, +3.08] |
| it | opus100,ud | 92.37 | 88.00 | +4.38 | [+3.13, +5.73] |
| pl | ersatz,opus100,ud | 92.13 | 87.04 | +5.10 | [+4.50, +5.70] |
| ru | ud | 58.57 | 48.26 | +10.31 | [+7.49, +13.25] |
| ta | ersatz,opus100,ud | 79.58 | 71.93 | +7.65 | [+3.28, +12.93] |
| tr | opus100,ud | 94.27 | 91.61 | +2.66 | [+1.87, +3.49] |
| zh | opus100,ud | 86.64 | 80.13 | +6.51 | [+5.51, +7.53] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 13.78 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 0.47 |
| difference A-B (points) | +13.32 |
| percentile 95% CI (points) | [+12.93, +13.70] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.46 | 0.08 | +3.38 | [+1.98, +5.24] |
| de | opus100,ud | 4.14 | 0.23 | +3.91 | [+2.78, +5.09] |
| el | opus100,ud | 5.32 | 0.50 | +4.82 | [+3.32, +6.40] |
| en | opus100,ud | 2.23 | 0.06 | +2.18 | [+1.48, +2.93] |
| es | opus100,ud | 2.82 | 0.28 | +2.54 | [+1.83, +3.29] |
| fa | opus100,ud | 36.87 | 0.00 | +36.87 | [+35.11, +38.59] |
| fi | opus100,ud | 3.50 | 0.00 | +3.50 | [+2.63, +4.45] |
| fr | ud | 1.34 | 0.60 | +0.74 | [-0.15, +1.76] |
| he | opus100,ud | 2.08 | 0.11 | +1.97 | [+1.41, +2.54] |
| hi | ersatz,opus100,ud | 62.80 | 0.08 | +62.71 | [+61.59, +63.85] |
| it | opus100,ud | 3.01 | 0.17 | +2.84 | [+1.97, +3.82] |
| pl | ersatz,opus100,ud | 2.73 | 3.98 | -1.25 | [-1.71, -0.82] |
| ru | ud | 6.42 | 0.70 | +5.72 | [+2.88, +8.99] |
| ta | ersatz,opus100,ud | 59.13 | 0.71 | +58.43 | [+55.39, +61.22] |
| tr | opus100,ud | 24.16 | 0.00 | +24.16 | [+21.99, +26.42] |
| zh | opus100,ud | 0.54 | 0.00 | +0.54 | [+0.22, +0.87] |
