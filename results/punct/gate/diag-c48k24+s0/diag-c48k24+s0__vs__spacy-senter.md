# Non-inferiority comparison: routed:/home/richard/sat-cascade-staging/p5_models/diag-c48k24+s0/routed vs tool:spacy:senter:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 7 languages compared. Computing time: 1.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/diag-c48k24+s0/routed) | 91.35 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 89.77 |
| difference A-B (points) | +1.58 |
| percentile 95% CI (points) | [+1.19, +1.98] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 90.20 | 88.54 | +1.66 | [+0.91, +2.42] |
| en | ersatz,opus100,ud | 94.87 | 92.20 | +2.67 | [+1.79, +3.63] |
| es | opus100,ud | 93.91 | 93.42 | +0.50 | [-0.41, +1.31] |
| fr | ersatz,opus100,ud | 93.06 | 92.50 | +0.55 | [-0.27, +1.33] |
| it | opus100,ud | 92.41 | 92.27 | +0.14 | [-0.93, +1.24] |
| pl | ersatz,opus100,ud | 92.74 | 93.28 | -0.54 | [-0.94, -0.14] |
| ru | ersatz,opus100,ud | 82.26 | 76.17 | +6.09 | [+4.27, +8.04] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/diag-c48k24+s0/routed) | 39.75 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 1.59 |
| difference A-B (points) | +38.17 |
| percentile 95% CI (points) | [+37.65, +38.68] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.88 | 1.05 | +40.83 | [+39.59, +42.08] |
| en | ersatz,opus100,ud | 46.09 | 0.92 | +45.17 | [+43.99, +46.36] |
| es | opus100,ud | 38.71 | 0.67 | +38.03 | [+36.74, +39.33] |
| fr | ersatz,opus100,ud | 41.08 | 3.04 | +38.04 | [+36.81, +39.28] |
| it | opus100,ud | 36.80 | 0.48 | +36.32 | [+34.34, +38.39] |
| pl | ersatz,opus100,ud | 37.60 | 1.96 | +35.64 | [+34.69, +36.59] |
| ru | ersatz,opus100,ud | 36.13 | 3.00 | +33.13 | [+31.62, +34.60] |
