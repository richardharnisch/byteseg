# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs tool:nnsplit:default:nnsplit-0.5.9-post0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 6 languages compared. Computing time: 0.6s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 88.17 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 81.18 |
| difference A-B (points) | +6.99 |
| percentile 95% CI (points) | [+6.36, +7.58] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 90.13 | 81.02 | +9.11 | [+7.71, +10.62] |
| en | opus100,ud | 92.64 | 88.52 | +4.12 | [+3.22, +5.06] |
| fr | ud | 98.91 | 97.09 | +1.82 | [+1.10, +2.57] |
| ru | ud | 65.83 | 51.49 | +14.34 | [+11.52, +17.00] |
| tr | opus100,ud | 95.32 | 88.72 | +6.61 | [+5.69, +7.56] |
| zh | opus100,ud | 86.17 | 80.24 | +5.94 | [+4.69, +7.22] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 33.28 |
| macro F1 B (tool:nnsplit:default:nnsplit-0.5.9-post0) | 49.91 |
| difference A-B (points) | -16.63 |
| percentile 95% CI (points) | [-17.86, -15.44] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 44.49 | 48.46 | -3.97 | [-6.44, -1.50] |
| en | opus100,ud | 30.74 | 53.11 | -22.37 | [-24.86, -19.90] |
| fr | ud | 36.18 | 64.06 | -27.88 | [-31.33, -24.42] |
| ru | ud | 27.78 | 32.04 | -4.26 | [-8.44, -0.17] |
| tr | opus100,ud | 42.49 | 53.28 | -10.79 | [-12.82, -8.71] |
| zh | opus100,ud | 18.01 | 48.50 | -30.49 | [-33.20, -27.80] |
