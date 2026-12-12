# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 9 languages compared. Computing time: 1.7s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 92.62 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 86.12 |
| difference A-B (points) | +6.50 |
| percentile 95% CI (points) | [+6.12, +6.88] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.60 | 83.95 | +5.65 | [+4.04, +7.31] |
| en | ersatz,opus100,ud | 94.43 | 87.94 | +6.49 | [+5.70, +7.34] |
| fr | ersatz,opus100,ud | 94.42 | 90.77 | +3.65 | [+2.69, +4.64] |
| no | opus100,ud | 96.89 | 92.02 | +4.87 | [+4.16, +5.59] |
| ru | ersatz,opus100,ud | 87.56 | 78.67 | +8.89 | [+7.63, +10.21] |
| sv | opus100,ud | 93.99 | 88.97 | +5.01 | [+3.91, +6.20] |
| tr | ersatz,opus100,ud | 95.17 | 87.06 | +8.11 | [+7.23, +9.02] |
| uk | opus100,ud | 94.01 | 83.37 | +10.64 | [+9.17, +12.17] |
| zh | ersatz,opus100,ud | 87.56 | 82.35 | +5.21 | [+4.19, +6.25] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 44.06 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 50.84 |
| difference A-B (points) | -6.78 |
| percentile 95% CI (points) | [-7.37, -6.17] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.30 | 50.85 | -9.55 | [-11.15, -7.91] |
| en | ersatz,opus100,ud | 43.85 | 49.83 | -5.98 | [-7.48, -4.41] |
| fr | ersatz,opus100,ud | 41.64 | 54.00 | -12.36 | [-14.54, -10.14] |
| no | opus100,ud | 53.00 | 60.11 | -7.11 | [-8.83, -5.36] |
| ru | ersatz,opus100,ud | 36.16 | 39.69 | -3.52 | [-4.94, -2.11] |
| sv | opus100,ud | 48.90 | 59.70 | -10.80 | [-12.75, -8.79] |
| tr | ersatz,opus100,ud | 61.44 | 60.86 | +0.58 | [-1.10, +2.23] |
| uk | opus100,ud | 40.88 | 35.30 | +5.58 | [+3.70, +7.51] |
| zh | ersatz,opus100,ud | 29.39 | 47.20 | -17.81 | [-19.69, -16.00] |
