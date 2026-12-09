# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 6 languages compared. Computing time: 0.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 86.21 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 81.18 |
| difference A-B (points) | +5.03 |
| percentile 95% CI (points) | [+4.31, +5.70] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 87.50 | 81.02 | +6.48 | [+5.06, +7.97] |
| en | opus100,ud | 91.34 | 88.52 | +2.82 | [+1.84, +3.81] |
| fr | ud | 98.42 | 97.09 | +1.33 | [+0.54, +2.15] |
| ru | ud | 58.84 | 51.49 | +7.35 | [+3.87, +10.67] |
| tr | opus100,ud | 94.49 | 88.72 | +5.77 | [+4.83, +6.74] |
| zh | opus100,ud | 86.66 | 80.24 | +6.42 | [+5.20, +7.67] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 8.81 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 49.91 |
| difference A-B (points) | -41.10 |
| percentile 95% CI (points) | [-42.23, -39.96] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 7.74 | 48.46 | -40.72 | [-43.47, -37.88] |
| en | opus100,ud | 2.95 | 53.11 | -50.16 | [-52.38, -47.93] |
| fr | ud | 4.07 | 64.06 | -59.99 | [-62.56, -57.49] |
| ru | ud | 7.18 | 32.04 | -24.86 | [-28.96, -20.63] |
| tr | opus100,ud | 29.43 | 53.28 | -23.85 | [-26.52, -21.17] |
| zh | opus100,ud | 1.50 | 48.50 | -47.00 | [-49.11, -44.90] |
