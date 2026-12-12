# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 93.12 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.83 |
| difference A-B (points) | +2.29 |
| percentile 95% CI (points) | [+2.01, +2.57] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.78 | 86.62 | +3.16 | [+2.04, +4.16] |
| en | ersatz,opus100,ud | 94.33 | 91.96 | +2.36 | [+1.81, +2.93] |
| es | ersatz,opus100,ud | 95.77 | 94.39 | +1.38 | [+0.89, +1.88] |
| fr | ersatz,opus100,ud | 94.33 | 94.00 | +0.32 | [-0.36, +0.97] |
| it | opus100,ud | 92.70 | 91.86 | +0.83 | [-0.26, +1.78] |
| pl | ersatz,opus100,ud | 95.09 | 95.81 | -0.73 | [-1.17, -0.29] |
| ru | ersatz,opus100,ud | 87.65 | 78.60 | +9.05 | [+7.85, +10.26] |
| tr | ersatz,opus100,ud | 95.33 | 93.40 | +1.93 | [+1.43, +2.43] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 41.81 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.60 |
| difference A-B (points) | +39.20 |
| percentile 95% CI (points) | [+38.68, +39.76] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.49 | 1.06 | +40.43 | [+39.25, +41.64] |
| en | ersatz,opus100,ud | 43.67 | 1.90 | +41.77 | [+40.73, +42.83] |
| es | ersatz,opus100,ud | 38.96 | 1.04 | +37.93 | [+36.94, +38.94] |
| fr | ersatz,opus100,ud | 40.84 | 1.00 | +39.84 | [+38.35, +41.35] |
| it | opus100,ud | 36.24 | 2.95 | +33.29 | [+30.84, +35.90] |
| pl | ersatz,opus100,ud | 36.25 | 0.41 | +35.83 | [+34.80, +36.87] |
| ru | ersatz,opus100,ud | 36.54 | 2.83 | +33.70 | [+32.36, +35.10] |
| tr | ersatz,opus100,ud | 60.46 | 9.63 | +50.84 | [+48.90, +52.81] |
