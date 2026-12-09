# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs tool:spacy:sentencizer:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 16 languages compared. Computing time: 2.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 86.31 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 81.86 |
| difference A-B (points) | +4.45 |
| percentile 95% CI (points) | [+4.02, +4.92] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.51 | 62.71 | +4.79 | [+3.91, +6.72] |
| de | opus100,ud | 87.50 | 83.95 | +3.55 | [+2.76, +4.36] |
| el | opus100,ud | 93.96 | 88.59 | +5.36 | [+4.47, +6.29] |
| en | opus100,ud | 91.34 | 89.01 | +2.33 | [+1.36, +3.30] |
| es | opus100,ud | 93.94 | 83.16 | +10.78 | [+9.48, +12.07] |
| fa | opus100,ud | 74.85 | 75.03 | -0.18 | [-0.99, +0.62] |
| fi | opus100,ud | 93.74 | 91.30 | +2.44 | [+1.62, +3.30] |
| fr | ud | 98.42 | 97.59 | +0.83 | [+0.15, +1.50] |
| he | opus100,ud | 92.40 | 92.07 | +0.33 | [-0.48, +1.33] |
| hi | ersatz,opus100,ud | 82.08 | 79.41 | +2.67 | [+1.99, +3.35] |
| it | opus100,ud | 93.26 | 88.00 | +5.26 | [+3.85, +6.77] |
| pl | ersatz,opus100,ud | 92.09 | 87.04 | +5.06 | [+4.45, +5.66] |
| ru | ud | 58.84 | 48.26 | +10.58 | [+7.47, +13.87] |
| ta | ersatz,opus100,ud | 79.88 | 71.93 | +7.95 | [+3.42, +13.21] |
| tr | opus100,ud | 94.49 | 91.61 | +2.88 | [+2.08, +3.73] |
| zh | opus100,ud | 86.66 | 80.13 | +6.52 | [+5.47, +7.61] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 14.80 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 0.47 |
| difference A-B (points) | +14.33 |
| percentile 95% CI (points) | [+13.91, +14.76] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 2.46 | 0.08 | +2.38 | [+1.34, +3.75] |
| de | opus100,ud | 7.74 | 0.23 | +7.52 | [+5.87, +9.21] |
| el | opus100,ud | 6.80 | 0.50 | +6.30 | [+3.91, +9.07] |
| en | opus100,ud | 2.95 | 0.06 | +2.90 | [+2.03, +3.86] |
| es | opus100,ud | 2.80 | 0.28 | +2.52 | [+1.75, +3.29] |
| fa | opus100,ud | 33.39 | 0.00 | +33.39 | [+31.54, +35.13] |
| fi | opus100,ud | 4.51 | 0.00 | +4.51 | [+3.43, +5.66] |
| fr | ud | 4.07 | 0.60 | +3.47 | [+1.90, +5.03] |
| he | opus100,ud | 3.33 | 0.11 | +3.22 | [+2.47, +4.00] |
| hi | ersatz,opus100,ud | 63.99 | 0.08 | +63.91 | [+62.88, +64.94] |
| it | opus100,ud | 3.50 | 0.17 | +3.33 | [+2.28, +4.48] |
| pl | ersatz,opus100,ud | 2.71 | 3.98 | -1.27 | [-1.79, -0.77] |
| ru | ud | 7.18 | 0.70 | +6.48 | [+3.68, +9.62] |
| ta | ersatz,opus100,ud | 60.43 | 0.71 | +59.73 | [+56.35, +62.98] |
| tr | opus100,ud | 29.43 | 0.00 | +29.43 | [+27.21, +31.65] |
| zh | opus100,ud | 1.50 | 0.00 | +1.50 | [+0.80, +2.32] |
