# Non-inferiority comparison: routed:/home/richard/sat-cascade-staging/p5_models/ablclean+s0/routed vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/ablclean+s0/routed) | 86.87 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.60 |
| difference A-B (points) | -3.74 |
| percentile 95% CI (points) | [-4.07, -3.36] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 82.56 | 87.68 | -5.12 | [-6.04, -4.22] |
| en | ersatz,opus100,ud | 92.24 | 94.24 | -2.00 | [-2.55, -1.47] |
| es | opus100,ud | 89.87 | 92.84 | -2.97 | [-4.04, -1.98] |
| fr | ersatz,opus100,ud | 89.26 | 94.67 | -5.41 | [-6.31, -4.54] |
| it | opus100,ud | 88.86 | 91.90 | -3.04 | [-4.35, -1.84] |
| pl | ersatz,opus100,ud | 87.74 | 94.14 | -6.40 | [-6.98, -5.82] |
| ru | ersatz,opus100,ud | 73.39 | 75.36 | -1.98 | [-3.53, -0.32] |
| tr | ersatz,opus100,ud | 91.05 | 94.00 | -2.96 | [-3.71, -2.21] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/ablclean+s0/routed) | 42.08 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.44 |
| difference A-B (points) | +39.63 |
| percentile 95% CI (points) | [+39.14, +40.15] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.88 | 1.27 | +40.61 | [+39.43, +41.80] |
| en | ersatz,opus100,ud | 46.09 | 1.73 | +44.36 | [+43.20, +45.55] |
| es | opus100,ud | 38.71 | 1.36 | +37.35 | [+36.04, +38.70] |
| fr | ersatz,opus100,ud | 41.08 | 2.25 | +38.82 | [+37.67, +40.06] |
| it | opus100,ud | 36.80 | 3.10 | +33.69 | [+31.68, +35.86] |
| pl | ersatz,opus100,ud | 37.60 | 0.58 | +37.03 | [+36.13, +37.91] |
| ru | ersatz,opus100,ud | 36.13 | 3.01 | +33.12 | [+31.82, +34.43] |
| tr | ersatz,opus100,ud | 58.34 | 6.24 | +52.10 | [+50.21, +53.99] |
