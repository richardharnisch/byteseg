# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs tool:spacy:sentencizer:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 16 languages compared. Computing time: 2.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 86.02 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 81.86 |
| difference A-B (points) | +4.16 |
| percentile 95% CI (points) | [+3.75, +4.63] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.65 | 62.71 | +4.93 | [+4.03, +6.98] |
| de | opus100,ud | 87.14 | 83.95 | +3.19 | [+2.41, +3.97] |
| el | opus100,ud | 93.18 | 88.59 | +4.58 | [+3.57, +5.63] |
| en | opus100,ud | 91.03 | 89.01 | +2.02 | [+1.13, +2.93] |
| es | opus100,ud | 93.79 | 83.16 | +10.64 | [+9.41, +11.89] |
| fa | opus100,ud | 74.09 | 75.03 | -0.94 | [-1.86, -0.03] |
| fi | opus100,ud | 93.61 | 91.30 | +2.31 | [+1.52, +3.17] |
| fr | ud | 98.53 | 97.59 | +0.94 | [+0.25, +1.63] |
| he | opus100,ud | 91.63 | 92.07 | -0.43 | [-1.44, +0.66] |
| hi | ersatz,opus100,ud | 81.61 | 79.41 | +2.20 | [+1.51, +2.90] |
| it | opus100,ud | 92.27 | 88.00 | +4.27 | [+2.96, +5.70] |
| pl | ersatz,opus100,ud | 92.27 | 87.04 | +5.23 | [+4.65, +5.83] |
| ru | ud | 58.60 | 48.26 | +10.35 | [+7.40, +13.44] |
| ta | ersatz,opus100,ud | 79.98 | 71.93 | +8.05 | [+3.81, +13.25] |
| tr | opus100,ud | 94.34 | 91.61 | +2.73 | [+1.95, +3.52] |
| zh | opus100,ud | 86.62 | 80.13 | +6.49 | [+5.51, +7.49] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 15.11 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 0.47 |
| difference A-B (points) | +14.64 |
| percentile 95% CI (points) | [+14.24, +15.05] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.07 | 0.08 | +2.99 | [+1.71, +4.73] |
| de | opus100,ud | 6.81 | 0.23 | +6.58 | [+5.05, +8.19] |
| el | opus100,ud | 7.07 | 0.50 | +6.57 | [+4.44, +8.85] |
| en | opus100,ud | 2.75 | 0.06 | +2.70 | [+1.92, +3.55] |
| es | opus100,ud | 3.84 | 0.28 | +3.57 | [+2.72, +4.46] |
| fa | opus100,ud | 39.31 | 0.00 | +39.31 | [+37.59, +41.00] |
| fi | opus100,ud | 4.16 | 0.00 | +4.16 | [+3.17, +5.22] |
| fr | ud | 2.36 | 0.60 | +1.76 | [+0.59, +2.94] |
| he | opus100,ud | 3.08 | 0.11 | +2.97 | [+2.28, +3.68] |
| hi | ersatz,opus100,ud | 64.68 | 0.08 | +64.59 | [+63.53, +65.64] |
| it | opus100,ud | 4.05 | 0.17 | +3.89 | [+2.75, +5.21] |
| pl | ersatz,opus100,ud | 3.54 | 3.98 | -0.44 | [-0.83, -0.06] |
| ru | ud | 6.95 | 0.70 | +6.25 | [+3.40, +9.40] |
| ta | ersatz,opus100,ud | 61.28 | 0.71 | +60.57 | [+57.73, +63.42] |
| tr | opus100,ud | 27.35 | 0.00 | +27.35 | [+25.28, +29.52] |
| zh | opus100,ud | 1.36 | 0.00 | +1.36 | [+0.79, +2.04] |
