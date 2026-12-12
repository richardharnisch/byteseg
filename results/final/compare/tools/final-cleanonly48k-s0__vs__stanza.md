# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:stanza:tokenize:stanza-1.15.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.7s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 93.06 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 92.63 |
| difference A-B (points) | +0.43 |
| percentile 95% CI (points) | [+0.15, +0.70] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.60 | 88.14 | +1.46 | [+0.28, +2.45] |
| en | ersatz,opus100,ud | 94.43 | 94.84 | -0.40 | [-0.89, +0.08] |
| es | ersatz,opus100,ud | 95.82 | 95.46 | +0.36 | [-0.07, +0.78] |
| fr | ersatz,opus100,ud | 94.42 | 94.73 | -0.31 | [-0.88, +0.27] |
| it | opus100,ud | 92.59 | 93.17 | -0.57 | [-1.65, +0.37] |
| pl | ersatz,opus100,ud | 94.90 | 96.46 | -1.56 | [-2.01, -1.13] |
| ru | ersatz,opus100,ud | 87.56 | 85.27 | +2.29 | [+1.13, +3.52] |
| tr | ersatz,opus100,ud | 95.17 | 93.00 | +2.17 | [+1.66, +2.68] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 42.25 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 2.31 |
| difference A-B (points) | +39.93 |
| percentile 95% CI (points) | [+39.38, +40.50] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.30 | 1.32 | +39.98 | [+38.72, +41.28] |
| en | ersatz,opus100,ud | 43.85 | 0.52 | +43.33 | [+42.32, +44.33] |
| es | ersatz,opus100,ud | 40.44 | 0.38 | +40.07 | [+39.13, +41.01] |
| fr | ersatz,opus100,ud | 41.64 | 0.82 | +40.82 | [+39.13, +42.43] |
| it | opus100,ud | 36.38 | 2.69 | +33.69 | [+31.23, +36.38] |
| pl | ersatz,opus100,ud | 36.76 | 0.04 | +36.73 | [+35.64, +37.78] |
| ru | ersatz,opus100,ud | 36.16 | 2.68 | +33.49 | [+32.21, +34.80] |
| tr | ersatz,opus100,ud | 61.44 | 10.07 | +51.37 | [+49.42, +53.28] |
