# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 6 languages compared. Computing time: 0.8s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 84.57 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 81.18 |
| difference A-B (points) | +3.39 |
| percentile 95% CI (points) | [+2.64, +4.11] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 84.69 | 81.02 | +3.67 | [+2.13, +5.31] |
| en | opus100,ud | 92.61 | 88.52 | +4.08 | [+3.10, +5.08] |
| fr | ud | 96.32 | 97.09 | -0.77 | [-1.67, +0.15] |
| ru | ud | 57.80 | 51.49 | +6.31 | [+2.75, +9.72] |
| tr | opus100,ud | 93.54 | 88.72 | +4.83 | [+3.87, +5.82] |
| zh | opus100,ud | 82.45 | 80.24 | +2.22 | [+0.94, +3.49] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 43.63 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 49.91 |
| difference A-B (points) | -6.28 |
| percentile 95% CI (points) | [-7.22, -5.36] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 46.86 | 48.46 | -1.60 | [-3.62, +0.48] |
| en | opus100,ud | 48.96 | 53.11 | -4.15 | [-6.37, -1.84] |
| fr | ud | 45.09 | 64.06 | -18.98 | [-21.41, -16.58] |
| ru | ud | 35.66 | 32.04 | +3.61 | [+0.85, +6.42] |
| tr | opus100,ud | 56.36 | 53.28 | +3.08 | [+1.23, +4.99] |
| zh | opus100,ud | 28.86 | 48.50 | -19.65 | [-22.09, -17.30] |
