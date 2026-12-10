# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 10 languages compared. Computing time: 1.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 91.48 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 87.53 |
| difference A-B (points) | +3.96 |
| percentile 95% CI (points) | [+3.52, +4.43] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 90.13 | 84.96 | +5.17 | [+4.47, +5.88] |
| el | opus100,ud | 95.96 | 90.23 | +5.73 | [+4.66, +6.83] |
| en | opus100,ud | 92.64 | 90.88 | +1.76 | [+1.05, +2.51] |
| es | opus100,ud | 94.53 | 93.54 | +0.99 | [+0.31, +1.62] |
| fi | opus100,ud | 94.02 | 92.49 | +1.53 | [+0.77, +2.33] |
| fr | ud | 98.91 | 97.46 | +1.45 | [+0.80, +2.14] |
| it | opus100,ud | 93.56 | 90.85 | +2.71 | [+1.74, +3.71] |
| pl | ersatz,opus100,ud | 93.92 | 92.49 | +1.43 | [+1.03, +1.83] |
| ru | ud | 65.83 | 48.52 | +17.31 | [+13.49, +21.37] |
| tr | opus100,ud | 95.32 | 93.83 | +1.49 | [+0.78, +2.21] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 31.99 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.24 |
| difference A-B (points) | +31.74 |
| percentile 95% CI (points) | [+30.91, +32.54] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 44.49 | 0.17 | +44.32 | [+42.07, +46.47] |
| el | opus100,ud | 35.52 | 0.56 | +34.96 | [+32.29, +37.66] |
| en | opus100,ud | 30.74 | 0.06 | +30.69 | [+28.39, +32.96] |
| es | opus100,ud | 24.00 | 0.17 | +23.83 | [+22.09, +25.54] |
| fi | opus100,ud | 31.61 | 0.00 | +31.61 | [+29.44, +33.77] |
| fr | ud | 36.18 | 0.60 | +35.59 | [+32.18, +38.95] |
| it | opus100,ud | 23.41 | 0.17 | +23.24 | [+20.59, +26.00] |
| pl | ersatz,opus100,ud | 23.64 | 0.25 | +23.38 | [+22.00, +24.75] |
| ru | ud | 27.78 | 0.47 | +27.31 | [+23.60, +31.07] |
| tr | opus100,ud | 42.49 | 0.00 | +42.49 | [+39.93, +45.07] |
