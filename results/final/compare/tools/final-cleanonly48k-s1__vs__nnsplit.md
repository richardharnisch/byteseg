# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 9 languages compared. Computing time: 1.7s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 92.52 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 86.12 |
| difference A-B (points) | +6.40 |
| percentile 95% CI (points) | [+6.02, +6.77] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.66 | 83.95 | +5.71 | [+4.29, +7.25] |
| en | ersatz,opus100,ud | 94.41 | 87.94 | +6.47 | [+5.72, +7.26] |
| fr | ersatz,opus100,ud | 94.64 | 90.77 | +3.87 | [+2.87, +4.88] |
| no | opus100,ud | 96.79 | 92.02 | +4.76 | [+4.06, +5.50] |
| ru | ersatz,opus100,ud | 87.40 | 78.67 | +8.72 | [+7.50, +10.02] |
| sv | opus100,ud | 94.02 | 88.97 | +5.05 | [+3.90, +6.28] |
| tr | ersatz,opus100,ud | 95.11 | 87.06 | +8.05 | [+7.16, +8.95] |
| uk | opus100,ud | 93.98 | 83.37 | +10.61 | [+9.12, +12.15] |
| zh | ersatz,opus100,ud | 86.71 | 82.35 | +4.36 | [+3.35, +5.37] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 43.98 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 50.84 |
| difference A-B (points) | -6.86 |
| percentile 95% CI (points) | [-7.46, -6.25] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.33 | 50.85 | -9.51 | [-11.10, -7.89] |
| en | ersatz,opus100,ud | 43.63 | 49.83 | -6.20 | [-7.71, -4.58] |
| fr | ersatz,opus100,ud | 40.87 | 54.00 | -13.13 | [-15.50, -10.65] |
| no | opus100,ud | 52.92 | 60.11 | -7.19 | [-8.82, -5.52] |
| ru | ersatz,opus100,ud | 37.16 | 39.69 | -2.52 | [-3.93, -1.09] |
| sv | opus100,ud | 49.67 | 59.70 | -10.04 | [-12.04, -8.02] |
| tr | ersatz,opus100,ud | 62.52 | 60.86 | +1.66 | [+0.09, +3.27] |
| uk | opus100,ud | 40.66 | 35.30 | +5.35 | [+3.54, +7.23] |
| zh | ersatz,opus100,ud | 27.06 | 47.20 | -20.14 | [-22.01, -18.34] |
