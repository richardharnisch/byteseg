# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs tool:spacy:sentencizer:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 16 languages compared. Computing time: 2.0s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 87.48 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 81.86 |
| difference A-B (points) | +5.62 |
| percentile 95% CI (points) | [+5.15, +6.21] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 62.71 | +2.71 | [+1.60, +5.74] |
| de | opus100,ud | 90.13 | 83.95 | +6.18 | [+5.31, +7.08] |
| el | opus100,ud | 95.96 | 88.59 | +7.37 | [+6.23, +8.57] |
| en | opus100,ud | 92.64 | 89.01 | +3.62 | [+2.73, +4.54] |
| es | opus100,ud | 94.53 | 83.16 | +11.37 | [+10.08, +12.68] |
| fa | opus100,ud | 77.03 | 75.03 | +1.99 | [+1.29, +2.72] |
| fi | opus100,ud | 94.02 | 91.30 | +2.72 | [+1.81, +3.67] |
| fr | ud | 98.91 | 97.59 | +1.32 | [+0.66, +1.99] |
| he | opus100,ud | 92.51 | 92.07 | +0.45 | [-0.54, +1.57] |
| hi | ersatz,opus100,ud | 82.85 | 79.41 | +3.44 | [+2.76, +4.12] |
| it | opus100,ud | 93.56 | 88.00 | +5.56 | [+4.17, +7.01] |
| pl | ersatz,opus100,ud | 93.92 | 87.04 | +6.88 | [+6.20, +7.57] |
| ru | ud | 65.83 | 48.26 | +17.57 | [+13.58, +21.81] |
| ta | ersatz,opus100,ud | 80.95 | 71.93 | +9.03 | [+4.32, +15.11] |
| tr | opus100,ud | 95.32 | 91.61 | +3.71 | [+2.90, +4.55] |
| zh | opus100,ud | 86.17 | 80.13 | +6.04 | [+4.98, +7.15] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 36.27 |
| macro F1 B (tool:spacy:sentencizer:spacy-3.8.18) | 0.47 |
| difference A-B (points) | +35.80 |
| percentile 95% CI (points) | [+35.19, +36.49] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.35 | 0.08 | +23.27 | [+21.10, +27.70] |
| de | opus100,ud | 44.49 | 0.23 | +44.27 | [+42.01, +46.42] |
| el | opus100,ud | 35.52 | 0.50 | +35.02 | [+32.34, +37.72] |
| en | opus100,ud | 30.74 | 0.06 | +30.69 | [+28.39, +32.96] |
| es | opus100,ud | 24.00 | 0.28 | +23.72 | [+21.97, +25.46] |
| fa | opus100,ud | 50.56 | 0.00 | +50.56 | [+48.97, +52.13] |
| fi | opus100,ud | 31.61 | 0.00 | +31.61 | [+29.44, +33.77] |
| fr | ud | 36.18 | 0.60 | +35.58 | [+32.18, +38.95] |
| he | opus100,ud | 33.84 | 0.11 | +33.73 | [+30.25, +37.13] |
| hi | ersatz,opus100,ud | 68.57 | 0.08 | +68.49 | [+67.51, +69.46] |
| it | opus100,ud | 23.41 | 0.17 | +23.24 | [+20.59, +26.00] |
| pl | ersatz,opus100,ud | 23.64 | 3.98 | +19.66 | [+18.15, +21.12] |
| ru | ud | 27.78 | 0.70 | +27.08 | [+23.34, +30.90] |
| ta | ersatz,opus100,ud | 66.15 | 0.71 | +65.44 | [+63.01, +67.72] |
| tr | opus100,ud | 42.49 | 0.00 | +42.49 | [+39.93, +45.07] |
| zh | opus100,ud | 18.01 | 0.00 | +18.01 | [+15.80, +20.20] |
