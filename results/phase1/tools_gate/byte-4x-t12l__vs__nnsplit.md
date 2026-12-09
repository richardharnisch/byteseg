# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 6 languages compared. Computing time: 0.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 85.84 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 81.18 |
| difference A-B (points) | +4.66 |
| percentile 95% CI (points) | [+3.96, +5.30] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 86.72 | 81.02 | +5.69 | [+4.30, +7.18] |
| en | opus100,ud | 90.53 | 88.52 | +2.01 | [+1.05, +2.97] |
| fr | ud | 98.29 | 97.09 | +1.20 | [+0.41, +2.01] |
| ru | ud | 58.57 | 51.49 | +7.08 | [+3.69, +10.27] |
| tr | opus100,ud | 94.27 | 88.72 | +5.56 | [+4.59, +6.54] |
| zh | opus100,ud | 86.64 | 80.24 | +6.40 | [+5.24, +7.60] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 6.47 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 49.91 |
| difference A-B (points) | -43.44 |
| percentile 95% CI (points) | [-44.57, -42.31] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 4.14 | 48.46 | -44.33 | [-46.65, -41.97] |
| en | opus100,ud | 2.23 | 53.11 | -50.88 | [-53.00, -48.73] |
| fr | ud | 1.34 | 64.06 | -62.73 | [-65.09, -60.38] |
| ru | ud | 6.42 | 32.04 | -25.62 | [-29.77, -21.26] |
| tr | opus100,ud | 24.16 | 53.28 | -29.12 | [-31.93, -26.17] |
| zh | opus100,ud | 0.54 | 48.50 | -47.96 | [-50.07, -45.84] |
