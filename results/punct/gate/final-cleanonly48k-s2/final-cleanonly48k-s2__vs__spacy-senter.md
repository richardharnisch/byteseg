# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:spacy:senter:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 7 languages compared. Computing time: 1.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 91.48 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 89.77 |
| difference A-B (points) | +1.72 |
| percentile 95% CI (points) | [+1.32, +2.12] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 90.29 | 88.54 | +1.76 | [+0.98, +2.53] |
| en | ersatz,opus100,ud | 95.26 | 92.20 | +3.06 | [+2.14, +4.07] |
| es | opus100,ud | 94.18 | 93.42 | +0.77 | [-0.07, +1.53] |
| fr | ersatz,opus100,ud | 92.94 | 92.50 | +0.44 | [-0.44, +1.27] |
| it | opus100,ud | 92.19 | 92.27 | -0.08 | [-1.08, +0.99] |
| pl | ersatz,opus100,ud | 93.07 | 93.28 | -0.21 | [-0.63, +0.21] |
| ru | ersatz,opus100,ud | 82.44 | 76.17 | +6.28 | [+4.36, +8.26] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 39.00 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 1.59 |
| difference A-B (points) | +37.41 |
| percentile 95% CI (points) | [+36.91, +37.92] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.65 | 1.05 | +40.60 | [+39.43, +41.80] |
| en | ersatz,opus100,ud | 44.80 | 0.92 | +43.88 | [+42.73, +45.08] |
| es | opus100,ud | 37.69 | 0.67 | +37.02 | [+35.77, +38.27] |
| fr | ersatz,opus100,ud | 39.71 | 3.04 | +36.66 | [+35.42, +37.93] |
| it | opus100,ud | 35.99 | 0.48 | +35.51 | [+33.65, +37.47] |
| pl | ersatz,opus100,ud | 36.86 | 1.96 | +34.90 | [+33.95, +35.86] |
| ru | ersatz,opus100,ud | 36.27 | 3.00 | +33.27 | [+31.84, +34.70] |
