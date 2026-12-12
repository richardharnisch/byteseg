# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:ersatz:default:ersatz-1.0.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 93.10 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 90.79 |
| difference A-B (points) | +2.31 |
| percentile 95% CI (points) | [+2.00, +2.62] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.66 | 86.91 | +2.74 | [+1.80, +3.64] |
| en | ersatz,opus100,ud | 94.41 | 92.48 | +1.93 | [+1.31, +2.58] |
| es | ersatz,opus100,ud | 95.77 | 94.45 | +1.33 | [+0.82, +1.81] |
| fr | ersatz,opus100,ud | 94.64 | 92.78 | +1.87 | [+1.18, +2.50] |
| it | opus100,ud | 92.76 | 91.24 | +1.52 | [+0.31, +2.76] |
| pl | ersatz,opus100,ud | 95.07 | 93.03 | +2.04 | [+1.34, +2.77] |
| ru | ersatz,opus100,ud | 87.40 | 79.62 | +7.78 | [+6.40, +9.26] |
| tr | ersatz,opus100,ud | 95.11 | 95.84 | -0.74 | [-1.18, -0.29] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 42.36 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 0.39 |
| difference A-B (points) | +41.96 |
| percentile 95% CI (points) | [+41.46, +42.49] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.33 | 0.34 | +40.99 | [+39.78, +42.25] |
| en | ersatz,opus100,ud | 43.63 | 0.04 | +43.59 | [+42.51, +44.70] |
| es | ersatz,opus100,ud | 39.74 | 0.84 | +38.90 | [+37.89, +39.88] |
| fr | ersatz,opus100,ud | 40.87 | 0.64 | +40.23 | [+38.68, +41.78] |
| it | opus100,ud | 36.39 | 0.66 | +35.74 | [+33.32, +38.44] |
| pl | ersatz,opus100,ud | 37.21 | 0.14 | +37.06 | [+35.97, +38.18] |
| ru | ersatz,opus100,ud | 37.16 | 0.23 | +36.93 | [+35.70, +38.24] |
| tr | ersatz,opus100,ud | 62.52 | 0.26 | +62.26 | [+60.94, +63.56] |
