# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 93.10 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.83 |
| difference A-B (points) | +2.27 |
| percentile 95% CI (points) | [+2.01, +2.53] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.66 | 86.62 | +3.04 | [+2.11, +3.92] |
| en | ersatz,opus100,ud | 94.41 | 91.96 | +2.45 | [+1.91, +2.97] |
| es | ersatz,opus100,ud | 95.77 | 94.39 | +1.38 | [+0.88, +1.87] |
| fr | ersatz,opus100,ud | 94.64 | 94.00 | +0.64 | [+0.01, +1.25] |
| it | opus100,ud | 92.76 | 91.86 | +0.90 | [-0.05, +1.75] |
| pl | ersatz,opus100,ud | 95.07 | 95.81 | -0.74 | [-1.22, -0.28] |
| ru | ersatz,opus100,ud | 87.40 | 78.60 | +8.79 | [+7.62, +9.98] |
| tr | ersatz,opus100,ud | 95.11 | 93.40 | +1.71 | [+1.17, +2.23] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 42.36 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.60 |
| difference A-B (points) | +39.75 |
| percentile 95% CI (points) | [+39.20, +40.32] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.33 | 1.06 | +40.27 | [+39.08, +41.49] |
| en | ersatz,opus100,ud | 43.63 | 1.90 | +41.73 | [+40.60, +42.85] |
| es | ersatz,opus100,ud | 39.74 | 1.04 | +38.71 | [+37.70, +39.69] |
| fr | ersatz,opus100,ud | 40.87 | 1.00 | +39.87 | [+38.33, +41.38] |
| it | opus100,ud | 36.39 | 2.95 | +33.44 | [+30.92, +36.24] |
| pl | ersatz,opus100,ud | 37.21 | 0.41 | +36.79 | [+35.70, +37.91] |
| ru | ersatz,opus100,ud | 37.16 | 2.83 | +34.33 | [+32.90, +35.80] |
| tr | ersatz,opus100,ud | 62.52 | 9.63 | +52.89 | [+51.02, +54.79] |
