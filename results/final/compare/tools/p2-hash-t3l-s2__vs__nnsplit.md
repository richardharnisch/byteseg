# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2 vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 9 languages compared. Computing time: 1.9s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 89.40 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 86.12 |
| difference A-B (points) | +3.28 |
| percentile 95% CI (points) | [+2.88, +3.68] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 85.20 | 83.95 | +1.25 | [-0.47, +2.98] |
| en | ersatz,opus100,ud | 90.95 | 87.94 | +3.01 | [+2.19, +3.88] |
| fr | ersatz,opus100,ud | 92.45 | 90.77 | +1.68 | [+0.72, +2.66] |
| no | opus100,ud | 95.48 | 92.02 | +3.46 | [+2.75, +4.20] |
| ru | ersatz,opus100,ud | 82.02 | 78.67 | +3.34 | [+2.00, +4.77] |
| sv | opus100,ud | 92.31 | 88.97 | +3.34 | [+2.22, +4.52] |
| tr | ersatz,opus100,ud | 92.12 | 87.06 | +5.06 | [+4.12, +6.02] |
| uk | opus100,ud | 89.23 | 83.37 | +5.86 | [+4.23, +7.48] |
| zh | ersatz,opus100,ud | 84.89 | 82.35 | +2.54 | [+1.50, +3.59] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 44.79 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 50.84 |
| difference A-B (points) | -6.05 |
| percentile 95% CI (points) | [-6.64, -5.44] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 43.50 | 50.85 | -7.34 | [-8.98, -5.69] |
| en | ersatz,opus100,ud | 43.56 | 49.83 | -6.27 | [-7.83, -4.69] |
| fr | ersatz,opus100,ud | 42.14 | 54.00 | -11.86 | [-14.02, -9.60] |
| no | opus100,ud | 53.79 | 60.11 | -6.32 | [-8.06, -4.58] |
| ru | ersatz,opus100,ud | 38.26 | 39.69 | -1.43 | [-2.87, +0.02] |
| sv | opus100,ud | 49.95 | 59.70 | -9.75 | [-11.80, -7.70] |
| tr | ersatz,opus100,ud | 62.60 | 60.86 | +1.74 | [+0.14, +3.37] |
| uk | opus100,ud | 40.72 | 35.30 | +5.42 | [+3.50, +7.37] |
| zh | ersatz,opus100,ud | 28.58 | 47.20 | -18.62 | [-20.69, -16.68] |
