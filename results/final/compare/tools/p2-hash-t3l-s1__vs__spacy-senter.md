# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1 vs tool:spacy:senter:spacy-3.8.18

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 7 languages compared. Computing time: 2.4s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 88.65 |
| macro F1 B (tool:spacy:senter:spacy-3.8.18) | 90.96 |
| difference A-B (points) | -2.31 |
| percentile 95% CI (points) | [-2.71, -1.89] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 84.65 | 88.70 | -4.05 | [-5.54, -2.80] |
| en | ersatz,opus100,ud | 90.65 | 91.89 | -1.24 | [-2.04, -0.38] |
| es | ersatz,opus100,ud | 93.31 | 94.79 | -1.48 | [-2.09, -0.87] |
| fr | ersatz,opus100,ud | 91.81 | 91.32 | +0.48 | [-0.21, +1.18] |
| it | opus100,ud | 89.67 | 92.17 | -2.51 | [-3.87, -1.25] |
| pl | ersatz,opus100,ud | 90.36 | 95.44 | -5.07 | [-5.85, -4.30] |
| ru | ersatz,opus100,ud | 80.12 | 82.40 | -2.28 | [-3.78, -0.77] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 39.48 |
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
