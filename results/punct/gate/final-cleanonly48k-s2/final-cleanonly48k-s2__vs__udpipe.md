# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.6s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 91.90 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.60 |
| difference A-B (points) | +1.29 |
| percentile 95% CI (points) | [+1.02, +1.59] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 90.29 | 87.68 | +2.62 | [+1.95, +3.27] |
| en | ersatz,opus100,ud | 95.26 | 94.24 | +1.02 | [+0.54, +1.50] |
| es | opus100,ud | 94.18 | 92.84 | +1.34 | [+0.51, +2.12] |
| fr | ersatz,opus100,ud | 92.94 | 94.67 | -1.73 | [-2.61, -0.91] |
| it | opus100,ud | 92.19 | 91.90 | +0.29 | [-0.59, +1.16] |
| pl | ersatz,opus100,ud | 93.07 | 94.14 | -1.07 | [-1.50, -0.63] |
| ru | ersatz,opus100,ud | 82.44 | 75.36 | +7.08 | [+5.72, +8.50] |
| tr | ersatz,opus100,ud | 94.81 | 94.00 | +0.81 | [+0.27, +1.33] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 41.18 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.44 |
| difference A-B (points) | +38.73 |
| percentile 95% CI (points) | [+38.25, +39.25] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.65 | 1.27 | +40.37 | [+39.21, +41.59] |
| en | ersatz,opus100,ud | 44.80 | 1.73 | +43.07 | [+41.95, +44.24] |
| es | opus100,ud | 37.69 | 1.36 | +36.33 | [+35.00, +37.66] |
| fr | ersatz,opus100,ud | 39.71 | 2.25 | +37.45 | [+36.30, +38.66] |
| it | opus100,ud | 35.99 | 3.10 | +32.88 | [+30.96, +34.91] |
| pl | ersatz,opus100,ud | 36.86 | 0.58 | +36.29 | [+35.41, +37.15] |
| ru | ersatz,opus100,ud | 36.27 | 3.01 | +33.26 | [+32.01, +34.51] |
| tr | ersatz,opus100,ud | 56.44 | 6.24 | +50.20 | [+48.29, +52.13] |
