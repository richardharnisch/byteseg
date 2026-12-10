# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 9 languages compared. Computing time: 2.2s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 89.62 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 86.12 |
| difference A-B (points) | +3.49 |
| percentile 95% CI (points) | [+3.09, +3.89] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.43 | 83.95 | +1.49 | [-0.25, +3.19] |
| en | ersatz,opus100,ud | 91.61 | 87.94 | +3.67 | [+2.87, +4.51] |
| fr | ersatz,opus100,ud | 92.84 | 90.77 | +2.07 | [+1.09, +3.04] |
| no | opus100,ud | 95.85 | 92.02 | +3.83 | [+3.12, +4.56] |
| ru | ersatz,opus100,ud | 81.82 | 78.67 | +3.14 | [+1.90, +4.47] |
| sv | opus100,ud | 92.60 | 88.97 | +3.63 | [+2.49, +4.84] |
| tr | ersatz,opus100,ud | 92.25 | 87.06 | +5.20 | [+4.30, +6.14] |
| uk | opus100,ud | 89.30 | 83.37 | +5.94 | [+4.16, +7.63] |
| zh | ersatz,opus100,ud | 84.84 | 82.35 | +2.49 | [+1.47, +3.52] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 45.17 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 50.84 |
| difference A-B (points) | -5.67 |
| percentile 95% CI (points) | [-6.26, -5.07] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.42 | 50.85 | -7.43 | [-9.17, -5.67] |
| en | ersatz,opus100,ud | 43.86 | 49.83 | -5.97 | [-7.47, -4.39] |
| fr | ersatz,opus100,ud | 42.45 | 54.00 | -11.55 | [-13.75, -9.33] |
| no | opus100,ud | 53.79 | 60.11 | -6.32 | [-8.06, -4.59] |
| ru | ersatz,opus100,ud | 37.84 | 39.69 | -1.85 | [-3.34, -0.38] |
| sv | opus100,ud | 50.69 | 59.70 | -9.01 | [-10.96, -7.02] |
| tr | ersatz,opus100,ud | 63.73 | 60.86 | +2.87 | [+1.29, +4.48] |
| uk | opus100,ud | 41.53 | 35.30 | +6.22 | [+4.23, +8.28] |
| zh | ersatz,opus100,ud | 29.20 | 47.20 | -18.00 | [-19.89, -16.22] |
