# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:spacy:senter:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 7 languages compared. Computing time: 1.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 91.44 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 89.77 |
| difference A-B (points) | +1.67 |
| percentile 95% CI (points) | [+1.29, +2.07] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.92 | 88.54 | +1.38 | [+0.64, +2.12] |
| en | ersatz,opus100,ud | 94.99 | 92.20 | +2.79 | [+1.89, +3.76] |
| es | opus100,ud | 93.79 | 93.42 | +0.37 | [-0.60, +1.23] |
| fr | ersatz,opus100,ud | 93.16 | 92.50 | +0.66 | [-0.22, +1.48] |
| it | opus100,ud | 92.47 | 92.27 | +0.20 | [-0.73, +1.15] |
| pl | ersatz,opus100,ud | 93.15 | 93.28 | -0.14 | [-0.53, +0.27] |
| ru | ersatz,opus100,ud | 82.63 | 76.17 | +6.46 | [+4.54, +8.45] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 39.70 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 1.59 |
| difference A-B (points) | +38.11 |
| percentile 95% CI (points) | [+37.59, +38.64] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.57 | 1.05 | +40.52 | [+39.17, +41.86] |
| en | ersatz,opus100,ud | 46.49 | 0.92 | +45.57 | [+44.38, +46.80] |
| es | opus100,ud | 37.81 | 0.67 | +37.14 | [+35.87, +38.40] |
| fr | ersatz,opus100,ud | 40.90 | 3.04 | +37.86 | [+36.67, +39.07] |
| it | opus100,ud | 36.91 | 0.48 | +36.43 | [+34.44, +38.53] |
| pl | ersatz,opus100,ud | 37.11 | 1.96 | +35.15 | [+34.13, +36.17] |
| ru | ersatz,opus100,ud | 37.13 | 3.00 | +34.13 | [+32.67, +35.63] |
