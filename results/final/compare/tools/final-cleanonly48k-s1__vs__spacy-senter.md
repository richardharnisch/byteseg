# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:spacy:senter:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 7 languages compared. Computing time: 1.5s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 92.82 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 90.96 |
| difference A-B (points) | +1.86 |
| percentile 95% CI (points) | [+1.53, +2.18] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.66 | 88.70 | +0.96 | [-0.01, +1.90] |
| en | ersatz,opus100,ud | 94.41 | 91.89 | +2.52 | [+1.80, +3.31] |
| es | ersatz,opus100,ud | 95.77 | 94.79 | +0.98 | [+0.50, +1.46] |
| fr | ersatz,opus100,ud | 94.64 | 91.32 | +3.32 | [+2.54, +4.11] |
| it | opus100,ud | 92.76 | 92.17 | +0.59 | [-0.31, +1.40] |
| pl | ersatz,opus100,ud | 95.07 | 95.44 | -0.36 | [-0.83, +0.10] |
| ru | ersatz,opus100,ud | 87.40 | 82.40 | +4.99 | [+3.68, +6.37] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 39.48 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 1.41 |
| difference A-B (points) | +38.07 |
| percentile 95% CI (points) | [+37.51, +38.67] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.33 | 1.56 | +39.78 | [+38.50, +41.09] |
| en | ersatz,opus100,ud | 43.63 | 0.53 | +43.10 | [+41.99, +44.23] |
| es | ersatz,opus100,ud | 39.74 | 0.60 | +39.15 | [+38.16, +40.10] |
| fr | ersatz,opus100,ud | 40.87 | 1.23 | +39.64 | [+37.96, +41.29] |
| it | opus100,ud | 36.39 | 0.28 | +36.12 | [+33.68, +38.78] |
| pl | ersatz,opus100,ud | 37.21 | 1.62 | +35.59 | [+34.45, +36.74] |
| ru | ersatz,opus100,ud | 37.16 | 4.04 | +33.12 | [+31.64, +34.63] |
