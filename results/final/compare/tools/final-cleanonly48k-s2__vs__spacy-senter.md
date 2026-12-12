# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:spacy:senter:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 7 languages compared. Computing time: 1.6s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 92.81 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 90.96 |
| difference A-B (points) | +1.85 |
| percentile 95% CI (points) | [+1.51, +2.19] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.78 | 88.70 | +1.08 | [-0.05, +2.13] |
| en | ersatz,opus100,ud | 94.33 | 91.89 | +2.44 | [+1.71, +3.24] |
| es | ersatz,opus100,ud | 95.77 | 94.79 | +0.98 | [+0.52, +1.46] |
| fr | ersatz,opus100,ud | 94.33 | 91.32 | +3.00 | [+2.21, +3.80] |
| it | opus100,ud | 92.70 | 92.17 | +0.53 | [-0.54, +1.44] |
| pl | ersatz,opus100,ud | 95.09 | 95.44 | -0.35 | [-0.77, +0.08] |
| ru | ersatz,opus100,ud | 87.65 | 82.40 | +5.25 | [+3.89, +6.66] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 39.14 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 1.41 |
| difference A-B (points) | +37.73 |
| percentile 95% CI (points) | [+37.19, +38.31] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.49 | 1.56 | +39.93 | [+38.60, +41.27] |
| en | ersatz,opus100,ud | 43.67 | 0.53 | +43.14 | [+42.08, +44.18] |
| es | ersatz,opus100,ud | 38.96 | 0.60 | +38.37 | [+37.39, +39.36] |
| fr | ersatz,opus100,ud | 40.84 | 1.23 | +39.62 | [+37.96, +41.22] |
| it | opus100,ud | 36.24 | 0.28 | +35.96 | [+33.63, +38.47] |
| pl | ersatz,opus100,ud | 36.25 | 1.62 | +34.62 | [+33.54, +35.71] |
| ru | ersatz,opus100,ud | 36.54 | 4.04 | +32.50 | [+31.07, +33.96] |
