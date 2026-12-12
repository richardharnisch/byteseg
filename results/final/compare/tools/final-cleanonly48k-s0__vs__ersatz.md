# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:ersatz:default:ersatz-1.0.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.7s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 93.06 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 90.79 |
| difference A-B (points) | +2.27 |
| percentile 95% CI (points) | [+1.94, +2.59] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.60 | 86.91 | +2.68 | [+1.41, +3.73] |
| en | ersatz,opus100,ud | 94.43 | 92.48 | +1.95 | [+1.31, +2.61] |
| es | ersatz,opus100,ud | 95.82 | 94.45 | +1.37 | [+0.88, +1.86] |
| fr | ersatz,opus100,ud | 94.42 | 92.78 | +1.65 | [+1.06, +2.24] |
| it | opus100,ud | 92.59 | 91.24 | +1.35 | [+0.01, +2.69] |
| pl | ersatz,opus100,ud | 94.90 | 93.03 | +1.87 | [+1.20, +2.57] |
| ru | ersatz,opus100,ud | 87.56 | 79.62 | +7.94 | [+6.56, +9.40] |
| tr | ersatz,opus100,ud | 95.17 | 95.84 | -0.67 | [-1.11, -0.23] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 42.25 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 0.39 |
| difference A-B (points) | +41.85 |
| percentile 95% CI (points) | [+41.36, +42.38] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.30 | 0.34 | +40.95 | [+39.74, +42.22] |
| en | ersatz,opus100,ud | 43.85 | 0.04 | +43.81 | [+42.84, +44.80] |
| es | ersatz,opus100,ud | 40.44 | 0.84 | +39.61 | [+38.67, +40.58] |
| fr | ersatz,opus100,ud | 41.64 | 0.64 | +41.00 | [+39.52, +42.52] |
| it | opus100,ud | 36.38 | 0.66 | +35.73 | [+33.28, +38.39] |
| pl | ersatz,opus100,ud | 36.76 | 0.14 | +36.62 | [+35.52, +37.68] |
| ru | ersatz,opus100,ud | 36.16 | 0.23 | +35.93 | [+34.84, +37.10] |
| tr | ersatz,opus100,ud | 61.44 | 0.26 | +61.17 | [+59.93, +62.45] |
