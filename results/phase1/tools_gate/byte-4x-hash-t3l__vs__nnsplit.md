# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 6 languages compared. Computing time: 1.1s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 87.71 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 81.18 |
| difference A-B (points) | +6.54 |
| percentile 95% CI (points) | [+5.86, +7.17] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 89.92 | 81.02 | +8.90 | [+7.49, +10.40] |
| en | opus100,ud | 92.81 | 88.52 | +4.28 | [+3.43, +5.16] |
| fr | ud | 98.73 | 97.09 | +1.63 | [+0.90, +2.42] |
| ru | ud | 63.59 | 51.49 | +12.10 | [+8.89, +15.14] |
| tr | opus100,ud | 94.92 | 88.72 | +6.20 | [+5.25, +7.17] |
| zh | opus100,ud | 86.32 | 80.24 | +6.09 | [+4.88, +7.32] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 36.34 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 49.91 |
| difference A-B (points) | -13.57 |
| percentile 95% CI (points) | [-14.77, -12.43] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 46.71 | 48.46 | -1.75 | [-4.21, +0.73] |
| en | opus100,ud | 35.15 | 53.11 | -17.97 | [-20.32, -15.66] |
| fr | ud | 40.79 | 64.06 | -23.27 | [-26.22, -20.37] |
| ru | ud | 25.75 | 32.04 | -6.30 | [-10.56, -2.01] |
| tr | opus100,ud | 47.87 | 53.28 | -5.41 | [-7.33, -3.48] |
| zh | opus100,ud | 21.77 | 48.50 | -26.73 | [-29.84, -23.72] |
