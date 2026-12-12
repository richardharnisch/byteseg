# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:stanza:tokenize:stanza-1.15.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 93.10 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 92.63 |
| difference A-B (points) | +0.47 |
| percentile 95% CI (points) | [+0.21, +0.73] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.66 | 88.14 | +1.52 | [+0.62, +2.37] |
| en | ersatz,opus100,ud | 94.41 | 94.84 | -0.43 | [-0.94, +0.12] |
| es | ersatz,opus100,ud | 95.77 | 95.46 | +0.31 | [-0.14, +0.75] |
| fr | ersatz,opus100,ud | 94.64 | 94.73 | -0.08 | [-0.72, +0.50] |
| it | opus100,ud | 92.76 | 93.17 | -0.41 | [-1.33, +0.42] |
| pl | ersatz,opus100,ud | 95.07 | 96.46 | -1.39 | [-1.84, -0.94] |
| ru | ersatz,opus100,ud | 87.40 | 85.27 | +2.13 | [+0.97, +3.37] |
| tr | ersatz,opus100,ud | 95.11 | 93.00 | +2.11 | [+1.58, +2.62] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 42.36 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 2.31 |
| difference A-B (points) | +40.04 |
| percentile 95% CI (points) | [+39.50, +40.61] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.33 | 1.32 | +40.02 | [+38.75, +41.33] |
| en | ersatz,opus100,ud | 43.63 | 0.52 | +43.11 | [+42.01, +44.21] |
| es | ersatz,opus100,ud | 39.74 | 0.38 | +39.36 | [+38.38, +40.34] |
| fr | ersatz,opus100,ud | 40.87 | 0.82 | +40.05 | [+38.43, +41.67] |
| it | opus100,ud | 36.39 | 2.69 | +33.70 | [+31.23, +36.45] |
| pl | ersatz,opus100,ud | 37.21 | 0.04 | +37.17 | [+36.10, +38.26] |
| ru | ersatz,opus100,ud | 37.16 | 2.68 | +34.49 | [+33.09, +35.91] |
| tr | ersatz,opus100,ud | 62.52 | 10.07 | +52.45 | [+50.58, +54.37] |
