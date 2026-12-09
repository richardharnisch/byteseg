# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs tool:spacy:sentencizer:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 16 languages compared. Computing time: 2.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 87.32 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 81.86 |
| difference A-B (points) | +5.46 |
| percentile 95% CI (points) | [+5.01, +6.02] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.88 | 62.71 | +4.17 | [+3.11, +7.58] |
| de | opus100,ud | 89.92 | 83.95 | +5.97 | [+5.14, +6.83] |
| el | opus100,ud | 95.88 | 88.59 | +7.28 | [+6.14, +8.48] |
| en | opus100,ud | 92.81 | 89.01 | +3.79 | [+2.97, +4.64] |
| es | opus100,ud | 94.31 | 83.16 | +11.15 | [+9.89, +12.45] |
| fa | opus100,ud | 76.72 | 75.03 | +1.69 | [+0.93, +2.48] |
| fi | opus100,ud | 94.01 | 91.30 | +2.71 | [+1.82, +3.65] |
| fr | ud | 98.73 | 97.59 | +1.13 | [+0.48, +1.80] |
| he | opus100,ud | 92.61 | 92.07 | +0.54 | [-0.42, +1.67] |
| hi | ersatz,opus100,ud | 82.83 | 79.41 | +3.43 | [+2.72, +4.13] |
| it | opus100,ud | 93.78 | 88.00 | +5.78 | [+4.35, +7.31] |
| pl | ersatz,opus100,ud | 93.69 | 87.04 | +6.66 | [+5.98, +7.33] |
| ru | ud | 63.59 | 48.26 | +15.33 | [+11.28, +19.71] |
| ta | ersatz,opus100,ud | 80.09 | 71.93 | +8.16 | [+3.76, +13.48] |
| tr | opus100,ud | 94.92 | 91.61 | +3.31 | [+2.48, +4.15] |
| zh | opus100,ud | 86.32 | 80.13 | +6.19 | [+5.15, +7.26] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 38.38 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 0.47 |
| difference A-B (points) | +37.91 |
| percentile 95% CI (points) | [+37.32, +38.61] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.44 | 0.08 | +24.36 | [+22.12, +29.18] |
| de | opus100,ud | 46.71 | 0.23 | +46.49 | [+44.18, +48.73] |
| el | opus100,ud | 35.26 | 0.50 | +34.76 | [+31.68, +37.87] |
| en | opus100,ud | 35.15 | 0.06 | +35.09 | [+33.04, +37.11] |
| es | opus100,ud | 26.16 | 0.28 | +25.88 | [+24.06, +27.71] |
| fa | opus100,ud | 54.00 | 0.00 | +54.00 | [+52.37, +55.60] |
| fi | opus100,ud | 34.66 | 0.00 | +34.66 | [+32.58, +36.78] |
| fr | ud | 40.79 | 0.60 | +40.19 | [+37.35, +43.02] |
| he | opus100,ud | 32.83 | 0.11 | +32.72 | [+29.42, +35.87] |
| hi | ersatz,opus100,ud | 71.27 | 0.08 | +71.18 | [+70.18, +72.20] |
| it | opus100,ud | 26.08 | 0.17 | +25.91 | [+22.96, +28.81] |
| pl | ersatz,opus100,ud | 26.79 | 3.98 | +22.81 | [+21.28, +24.32] |
| ru | ud | 25.75 | 0.70 | +25.04 | [+21.50, +28.65] |
| ta | ersatz,opus100,ud | 64.60 | 0.71 | +63.89 | [+61.45, +66.39] |
| tr | opus100,ud | 47.87 | 0.00 | +47.87 | [+45.52, +50.22] |
| zh | opus100,ud | 21.77 | 0.00 | +21.77 | [+19.24, +24.26] |
