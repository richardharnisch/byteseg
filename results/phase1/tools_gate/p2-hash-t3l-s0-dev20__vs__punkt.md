# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 10 languages compared. Computing time: 1.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 87.86 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 87.53 |
| difference A-B (points) | +0.34 |
| percentile 95% CI (points) | [-0.25, +0.97] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 84.69 | 84.96 | -0.27 | [-1.25, +0.74] |
| el | opus100,ud | 92.86 | 90.23 | +2.63 | [+1.08, +4.19] |
| en | opus100,ud | 92.61 | 90.88 | +1.72 | [+0.91, +2.57] |
| es | opus100,ud | 90.96 | 93.54 | -2.57 | [-3.49, -1.72] |
| fi | opus100,ud | 90.90 | 92.49 | -1.59 | [-2.66, -0.52] |
| fr | ud | 96.32 | 97.46 | -1.14 | [-1.99, -0.30] |
| it | opus100,ud | 90.06 | 90.85 | -0.79 | [-2.07, +0.42] |
| pl | ersatz,opus100,ud | 88.89 | 92.49 | -3.60 | [-4.17, -3.02] |
| ru | ud | 57.80 | 48.52 | +9.28 | [+4.30, +14.61] |
| tr | opus100,ud | 93.54 | 93.83 | -0.29 | [-1.00, +0.43] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 43.44 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.24 |
| difference A-B (points) | +43.19 |
| percentile 95% CI (points) | [+42.58, +43.82] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 46.86 | 0.17 | +46.69 | [+45.04, +48.36] |
| el | opus100,ud | 47.14 | 0.56 | +46.58 | [+44.17, +48.99] |
| en | opus100,ud | 48.96 | 0.06 | +48.90 | [+47.19, +50.68] |
| es | opus100,ud | 39.18 | 0.17 | +39.01 | [+37.60, +40.39] |
| fi | opus100,ud | 40.99 | 0.00 | +40.99 | [+39.37, +42.63] |
| fr | ud | 45.09 | 0.60 | +44.49 | [+42.15, +46.77] |
| it | opus100,ud | 36.94 | 0.17 | +36.77 | [+34.55, +39.01] |
| pl | ersatz,opus100,ud | 37.19 | 0.25 | +36.93 | [+35.92, +37.92] |
| ru | ud | 35.66 | 0.47 | +35.19 | [+32.55, +37.91] |
| tr | opus100,ud | 56.36 | 0.00 | +56.36 | [+54.47, +58.31] |
