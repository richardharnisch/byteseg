# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:stanza:tokenize:stanza-1.15.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 93.12 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 92.63 |
| difference A-B (points) | +0.49 |
| percentile 95% CI (points) | [+0.21, +0.76] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.78 | 88.14 | +1.64 | [+0.57, +2.62] |
| en | ersatz,opus100,ud | 94.33 | 94.84 | -0.51 | [-1.06, +0.05] |
| es | ersatz,opus100,ud | 95.77 | 95.46 | +0.31 | [-0.12, +0.75] |
| fr | ersatz,opus100,ud | 94.33 | 94.73 | -0.40 | [-1.06, +0.22] |
| it | opus100,ud | 92.70 | 93.17 | -0.47 | [-1.55, +0.46] |
| pl | ersatz,opus100,ud | 95.09 | 96.46 | -1.38 | [-1.82, -0.94] |
| ru | ersatz,opus100,ud | 87.65 | 85.27 | +2.39 | [+1.20, +3.62] |
| tr | ersatz,opus100,ud | 95.33 | 93.00 | +2.33 | [+1.83, +2.81] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 41.81 |
| macro F1 B (tool:stanza:tokenize:stanza-1.15.1) | 2.31 |
| difference A-B (points) | +39.49 |
| percentile 95% CI (points) | [+38.96, +40.04] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.49 | 1.32 | +40.17 | [+38.88, +41.49] |
| en | ersatz,opus100,ud | 43.67 | 0.52 | +43.15 | [+42.15, +44.18] |
| es | ersatz,opus100,ud | 38.96 | 0.38 | +38.59 | [+37.62, +39.57] |
| fr | ersatz,opus100,ud | 40.84 | 0.82 | +40.03 | [+38.41, +41.59] |
| it | opus100,ud | 36.24 | 2.69 | +33.55 | [+31.14, +36.13] |
| pl | ersatz,opus100,ud | 36.25 | 0.04 | +36.21 | [+35.19, +37.23] |
| ru | ersatz,opus100,ud | 36.54 | 2.68 | +33.86 | [+32.55, +35.20] |
| tr | ersatz,opus100,ud | 60.46 | 10.07 | +50.40 | [+48.39, +52.37] |
