# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1 vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 9 languages compared. Computing time: 2.7s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 88.61 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 86.12 |
| difference A-B (points) | +2.49 |
| percentile 95% CI (points) | [+2.06, +2.90] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 84.65 | 83.95 | +0.70 | [-1.11, +2.49] |
| en | ersatz,opus100,ud | 90.65 | 87.94 | +2.71 | [+1.84, +3.60] |
| fr | ersatz,opus100,ud | 91.81 | 90.77 | +1.04 | [+0.05, +1.99] |
| no | opus100,ud | 95.06 | 92.02 | +3.03 | [+2.28, +3.79] |
| ru | ersatz,opus100,ud | 80.12 | 78.67 | +1.45 | [+0.05, +2.92] |
| sv | opus100,ud | 91.81 | 88.97 | +2.84 | [+1.74, +4.01] |
| tr | ersatz,opus100,ud | 91.53 | 87.06 | +4.47 | [+3.54, +5.42] |
| uk | opus100,ud | 88.40 | 83.37 | +5.03 | [+3.25, +6.82] |
| zh | ersatz,opus100,ud | 83.45 | 82.35 | +1.10 | [+0.08, +2.17] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 43.98 |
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
