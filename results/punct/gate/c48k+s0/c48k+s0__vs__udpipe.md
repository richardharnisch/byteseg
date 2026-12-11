# Non-inferiority comparison: routed:/home/richard/sat-cascade-staging/p5_models/c48k+s0/routed vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/c48k+s0/routed) | 91.70 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.60 |
| difference A-B (points) | +1.09 |
| percentile 95% CI (points) | [+0.80, +1.40] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 90.03 | 87.68 | +2.35 | [+1.67, +3.04] |
| en | ersatz,opus100,ud | 94.89 | 94.24 | +0.65 | [+0.17, +1.15] |
| es | opus100,ud | 93.62 | 92.84 | +0.78 | [-0.16, +1.65] |
| fr | ersatz,opus100,ud | 92.82 | 94.67 | -1.86 | [-2.69, -1.08] |
| it | opus100,ud | 92.31 | 91.90 | +0.41 | [-0.54, +1.33] |
| pl | ersatz,opus100,ud | 92.92 | 94.14 | -1.22 | [-1.64, -0.81] |
| ru | ersatz,opus100,ud | 82.04 | 75.36 | +6.68 | [+5.24, +8.21] |
| tr | ersatz,opus100,ud | 94.96 | 94.00 | +0.96 | [+0.45, +1.45] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/c48k+s0/routed) | 42.08 |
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
