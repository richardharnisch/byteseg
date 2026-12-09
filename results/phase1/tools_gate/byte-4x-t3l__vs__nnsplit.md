# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 6 languages compared. Computing time: 0.9s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 86.04 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 81.18 |
| difference A-B (points) | +4.86 |
| percentile 95% CI (points) | [+4.17, +5.50] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 87.14 | 81.02 | +6.11 | [+4.71, +7.58] |
| en | opus100,ud | 91.03 | 88.52 | +2.51 | [+1.57, +3.46] |
| fr | ud | 98.53 | 97.09 | +1.44 | [+0.62, +2.27] |
| ru | ud | 58.60 | 51.49 | +7.12 | [+3.81, +10.27] |
| tr | opus100,ud | 94.34 | 88.72 | +5.62 | [+4.70, +6.57] |
| zh | opus100,ud | 86.62 | 80.24 | +6.38 | [+5.23, +7.57] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 7.93 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 49.91 |
| difference A-B (points) | -41.98 |
| percentile 95% CI (points) | [-43.13, -40.85] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 6.81 | 48.46 | -41.65 | [-44.26, -38.89] |
| en | opus100,ud | 2.75 | 53.11 | -50.36 | [-52.53, -48.16] |
| fr | ud | 2.36 | 64.06 | -61.70 | [-64.13, -59.31] |
| ru | ud | 6.95 | 32.04 | -25.10 | [-29.23, -20.79] |
| tr | opus100,ud | 27.35 | 53.28 | -25.93 | [-28.57, -23.16] |
| zh | opus100,ud | 1.36 | 48.50 | -47.14 | [-49.29, -44.99] |
