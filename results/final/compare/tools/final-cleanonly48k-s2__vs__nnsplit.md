# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 9 languages compared. Computing time: 1.7s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 92.61 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 86.12 |
| difference A-B (points) | +6.49 |
| percentile 95% CI (points) | [+6.10, +6.87] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.78 | 83.95 | +5.83 | [+4.30, +7.43] |
| en | ersatz,opus100,ud | 94.33 | 87.94 | +6.39 | [+5.59, +7.23] |
| fr | ersatz,opus100,ud | 94.33 | 90.77 | +3.56 | [+2.55, +4.56] |
| no | opus100,ud | 96.77 | 92.02 | +4.75 | [+4.06, +5.47] |
| ru | ersatz,opus100,ud | 87.65 | 78.67 | +8.98 | [+7.72, +10.35] |
| sv | opus100,ud | 94.18 | 88.97 | +5.20 | [+4.06, +6.40] |
| tr | ersatz,opus100,ud | 95.33 | 87.06 | +8.27 | [+7.40, +9.18] |
| uk | opus100,ud | 93.64 | 83.37 | +10.27 | [+8.78, +11.84] |
| zh | ersatz,opus100,ud | 87.51 | 82.35 | +5.16 | [+4.15, +6.22] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 43.73 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 50.84 |
| difference A-B (points) | -7.11 |
| percentile 95% CI (points) | [-7.70, -6.52] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.49 | 50.85 | -9.35 | [-10.94, -7.80] |
| en | ersatz,opus100,ud | 43.67 | 49.83 | -6.16 | [-7.64, -4.61] |
| fr | ersatz,opus100,ud | 40.84 | 54.00 | -13.16 | [-15.41, -10.84] |
| no | opus100,ud | 52.82 | 60.11 | -7.29 | [-9.00, -5.55] |
| ru | ersatz,opus100,ud | 36.54 | 39.69 | -3.15 | [-4.48, -1.79] |
| sv | opus100,ud | 47.99 | 59.70 | -11.72 | [-13.68, -9.77] |
| tr | ersatz,opus100,ud | 60.46 | 60.86 | -0.40 | [-1.99, +1.20] |
| uk | opus100,ud | 40.64 | 35.30 | +5.34 | [+3.57, +7.14] |
| zh | ersatz,opus100,ud | 29.10 | 47.20 | -18.10 | [-20.01, -16.27] |
