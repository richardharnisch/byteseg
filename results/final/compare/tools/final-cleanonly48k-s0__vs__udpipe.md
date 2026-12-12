# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 93.06 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.83 |
| difference A-B (points) | +2.23 |
| percentile 95% CI (points) | [+1.94, +2.51] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.60 | 86.62 | +2.98 | [+1.74, +4.03] |
| en | ersatz,opus100,ud | 94.43 | 91.96 | +2.47 | [+1.90, +3.03] |
| es | ersatz,opus100,ud | 95.82 | 94.39 | +1.42 | [+0.92, +1.93] |
| fr | ersatz,opus100,ud | 94.42 | 94.00 | +0.42 | [-0.13, +0.97] |
| it | opus100,ud | 92.59 | 91.86 | +0.73 | [-0.38, +1.71] |
| pl | ersatz,opus100,ud | 94.90 | 95.81 | -0.91 | [-1.35, -0.48] |
| ru | ersatz,opus100,ud | 87.56 | 78.60 | +8.96 | [+7.78, +10.15] |
| tr | ersatz,opus100,ud | 95.17 | 93.40 | +1.77 | [+1.25, +2.30] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 42.25 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.60 |
| difference A-B (points) | +39.64 |
| percentile 95% CI (points) | [+39.10, +40.21] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.30 | 1.06 | +40.23 | [+39.03, +41.47] |
| en | ersatz,opus100,ud | 43.85 | 1.90 | +41.95 | [+40.91, +42.98] |
| es | ersatz,opus100,ud | 40.44 | 1.04 | +39.41 | [+38.46, +40.38] |
| fr | ersatz,opus100,ud | 41.64 | 1.00 | +40.64 | [+39.19, +42.08] |
| it | opus100,ud | 36.38 | 2.95 | +33.43 | [+30.86, +36.20] |
| pl | ersatz,opus100,ud | 36.76 | 0.41 | +36.35 | [+35.25, +37.43] |
| ru | ersatz,opus100,ud | 36.16 | 2.83 | +33.33 | [+32.05, +34.68] |
| tr | ersatz,opus100,ud | 61.44 | 9.63 | +51.81 | [+49.90, +53.72] |
