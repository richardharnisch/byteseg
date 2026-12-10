# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:spacy:sentencizer:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 16 languages compared. Computing time: 3.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 84.26 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 81.86 |
| difference A-B (points) | +2.40 |
| percentile 95% CI (points) | [+1.94, +3.13] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.61 | 62.71 | +0.90 | [-0.20, +6.87] |
| de | opus100,ud | 84.69 | 83.95 | +0.74 | [-0.33, +1.90] |
| el | opus100,ud | 92.86 | 88.59 | +4.27 | [+2.69, +5.89] |
| en | opus100,ud | 92.61 | 89.01 | +3.59 | [+2.61, +4.59] |
| es | opus100,ud | 90.96 | 83.16 | +7.81 | [+6.35, +9.27] |
| fa | opus100,ud | 77.84 | 75.03 | +2.80 | [+1.83, +3.82] |
| fi | opus100,ud | 90.90 | 91.30 | -0.40 | [-1.54, +0.74] |
| fr | ud | 96.32 | 97.59 | -1.27 | [-2.14, -0.40] |
| he | opus100,ud | 89.57 | 92.07 | -2.50 | [-4.12, -1.07] |
| hi | ersatz,opus100,ud | 79.42 | 79.41 | +0.01 | [-0.91, +0.92] |
| it | opus100,ud | 90.06 | 88.00 | +2.07 | [+0.40, +3.80] |
| pl | ersatz,opus100,ud | 88.89 | 87.04 | +1.85 | [+1.16, +2.56] |
| ru | ud | 57.80 | 48.26 | +9.54 | [+4.56, +14.94] |
| ta | ersatz,opus100,ud | 76.64 | 71.93 | +4.71 | [+0.30, +9.49] |
| tr | opus100,ud | 93.54 | 91.61 | +1.93 | [+1.07, +2.84] |
| zh | opus100,ud | 82.45 | 80.13 | +2.32 | [+1.21, +3.46] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 46.06 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 0.47 |
| difference A-B (points) | +45.59 |
| percentile 95% CI (points) | [+45.11, +46.56] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.31 | 0.08 | +34.23 | [+32.05, +44.73] |
| de | opus100,ud | 46.86 | 0.23 | +46.63 | [+44.98, +48.31] |
| el | opus100,ud | 47.14 | 0.50 | +46.64 | [+44.24, +49.05] |
| en | opus100,ud | 48.96 | 0.06 | +48.90 | [+47.19, +50.68] |
| es | opus100,ud | 39.18 | 0.28 | +38.90 | [+37.49, +40.27] |
| fa | opus100,ud | 62.28 | 0.00 | +62.28 | [+60.88, +63.66] |
| fi | opus100,ud | 40.99 | 0.00 | +40.99 | [+39.37, +42.63] |
| fr | ud | 45.09 | 0.60 | +44.49 | [+42.15, +46.77] |
| he | opus100,ud | 41.89 | 0.11 | +41.78 | [+39.85, +43.81] |
| hi | ersatz,opus100,ud | 69.29 | 0.08 | +69.21 | [+68.33, +70.14] |
| it | opus100,ud | 36.94 | 0.17 | +36.77 | [+34.55, +39.01] |
| pl | ersatz,opus100,ud | 37.19 | 3.98 | +33.21 | [+32.04, +34.33] |
| ru | ud | 35.66 | 0.70 | +34.95 | [+32.23, +37.76] |
| ta | ersatz,opus100,ud | 65.91 | 0.71 | +65.20 | [+61.66, +69.01] |
| tr | opus100,ud | 56.36 | 0.00 | +56.36 | [+54.47, +58.31] |
| zh | opus100,ud | 28.86 | 0.00 | +28.86 | [+26.74, +30.93] |
