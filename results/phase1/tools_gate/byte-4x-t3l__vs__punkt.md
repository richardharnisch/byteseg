# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 10 languages compared. Computing time: 2.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 89.48 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 87.53 |
| difference A-B (points) | +1.95 |
| percentile 95% CI (points) | [+1.59, +2.32] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 87.14 | 84.96 | +2.17 | [+1.51, +2.85] |
| el | opus100,ud | 93.18 | 90.23 | +2.94 | [+2.06, +3.85] |
| en | opus100,ud | 91.03 | 90.88 | +0.15 | [-0.58, +0.88] |
| es | opus100,ud | 93.79 | 93.54 | +0.26 | [-0.34, +0.80] |
| fi | opus100,ud | 93.61 | 92.49 | +1.12 | [+0.50, +1.78] |
| fr | ud | 98.53 | 97.46 | +1.07 | [+0.39, +1.77] |
| it | opus100,ud | 92.27 | 90.85 | +1.42 | [+0.54, +2.37] |
| pl | ersatz,opus100,ud | 92.27 | 92.49 | -0.22 | [-0.55, +0.12] |
| ru | ud | 58.60 | 48.52 | +10.08 | [+7.27, +13.06] |
| tr | opus100,ud | 94.34 | 93.83 | +0.50 | [-0.17, +1.14] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 6.89 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.24 |
| difference A-B (points) | +6.64 |
| percentile 95% CI (points) | [+6.14, +7.17] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 6.81 | 0.17 | +6.64 | [+5.10, +8.24] |
| el | opus100,ud | 7.07 | 0.56 | +6.51 | [+4.37, +8.79] |
| en | opus100,ud | 2.75 | 0.06 | +2.70 | [+1.92, +3.55] |
| es | opus100,ud | 3.84 | 0.17 | +3.67 | [+2.84, +4.56] |
| fi | opus100,ud | 4.16 | 0.00 | +4.16 | [+3.17, +5.22] |
| fr | ud | 2.36 | 0.60 | +1.76 | [+0.59, +2.94] |
| it | opus100,ud | 4.05 | 0.17 | +3.89 | [+2.75, +5.21] |
| pl | ersatz,opus100,ud | 3.54 | 0.25 | +3.29 | [+2.67, +3.93] |
| ru | ud | 6.95 | 0.47 | +6.48 | [+3.70, +9.60] |
| tr | opus100,ud | 27.35 | 0.00 | +27.35 | [+25.28, +29.52] |
