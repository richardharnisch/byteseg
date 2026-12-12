# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:spacy:senter:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 7 languages compared. Computing time: 1.6s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 92.76 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 90.96 |
| difference A-B (points) | +1.80 |
| percentile 95% CI (points) | [+1.46, +2.15] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.60 | 88.70 | +0.90 | [-0.34, +1.99] |
| en | ersatz,opus100,ud | 94.43 | 91.89 | +2.54 | [+1.82, +3.31] |
| es | ersatz,opus100,ud | 95.82 | 94.79 | +1.03 | [+0.56, +1.50] |
| fr | ersatz,opus100,ud | 94.42 | 91.32 | +3.10 | [+2.41, +3.82] |
| it | opus100,ud | 92.59 | 92.17 | +0.42 | [-0.64, +1.35] |
| pl | ersatz,opus100,ud | 94.90 | 95.44 | -0.53 | [-0.98, -0.10] |
| ru | ersatz,opus100,ud | 87.56 | 82.40 | +5.15 | [+3.84, +6.53] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 39.51 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 1.41 |
| difference A-B (points) | +38.10 |
| percentile 95% CI (points) | [+37.54, +38.69] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.30 | 1.56 | +39.74 | [+38.38, +41.11] |
| en | ersatz,opus100,ud | 43.85 | 0.53 | +43.32 | [+42.33, +44.35] |
| es | ersatz,opus100,ud | 40.44 | 0.60 | +39.85 | [+38.91, +40.80] |
| fr | ersatz,opus100,ud | 41.64 | 1.23 | +40.41 | [+38.75, +42.05] |
| it | opus100,ud | 36.38 | 0.28 | +36.11 | [+33.65, +38.74] |
| pl | ersatz,opus100,ud | 36.76 | 1.62 | +35.14 | [+34.01, +36.26] |
| ru | ersatz,opus100,ud | 36.16 | 4.04 | +32.12 | [+30.72, +33.55] |
