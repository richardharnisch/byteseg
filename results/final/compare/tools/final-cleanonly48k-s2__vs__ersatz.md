# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:ersatz:default:ersatz-1.0.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.8s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 93.12 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 90.79 |
| difference A-B (points) | +2.33 |
| percentile 95% CI (points) | [+2.00, +2.66] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.78 | 86.91 | +2.87 | [+1.75, +3.87] |
| en | ersatz,opus100,ud | 94.33 | 92.48 | +1.84 | [+1.19, +2.54] |
| es | ersatz,opus100,ud | 95.77 | 94.45 | +1.33 | [+0.83, +1.82] |
| fr | ersatz,opus100,ud | 94.33 | 92.78 | +1.55 | [+0.83, +2.24] |
| it | opus100,ud | 92.70 | 91.24 | +1.46 | [+0.08, +2.83] |
| pl | ersatz,opus100,ud | 95.09 | 93.03 | +2.06 | [+1.39, +2.75] |
| ru | ersatz,opus100,ud | 87.65 | 79.62 | +8.04 | [+6.61, +9.51] |
| tr | ersatz,opus100,ud | 95.33 | 95.84 | -0.52 | [-0.94, -0.10] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 41.81 |
| macro F1 B (tool:ersatz:default:ersatz-1.0.0) | 0.39 |
| difference A-B (points) | +41.41 |
| percentile 95% CI (points) | [+40.93, +41.91] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.49 | 0.34 | +41.15 | [+39.92, +42.40] |
| en | ersatz,opus100,ud | 43.67 | 0.04 | +43.63 | [+42.63, +44.64] |
| es | ersatz,opus100,ud | 38.96 | 0.84 | +38.13 | [+37.15, +39.11] |
| fr | ersatz,opus100,ud | 40.84 | 0.64 | +40.20 | [+38.71, +41.71] |
| it | opus100,ud | 36.24 | 0.66 | +35.58 | [+33.24, +38.11] |
| pl | ersatz,opus100,ud | 36.25 | 0.14 | +36.10 | [+35.08, +37.14] |
| ru | ersatz,opus100,ud | 36.54 | 0.23 | +36.31 | [+35.15, +37.49] |
| tr | ersatz,opus100,ud | 60.46 | 0.26 | +60.20 | [+58.95, +61.45] |
