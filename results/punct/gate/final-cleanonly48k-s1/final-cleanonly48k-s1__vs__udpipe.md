# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 91.89 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.60 |
| difference A-B (points) | +1.29 |
| percentile 95% CI (points) | [+0.98, +1.60] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 89.92 | 87.68 | +2.24 | [+1.55, +2.92] |
| en | ersatz,opus100,ud | 94.99 | 94.24 | +0.75 | [+0.27, +1.22] |
| es | opus100,ud | 93.79 | 92.84 | +0.94 | [-0.00, +1.80] |
| fr | ersatz,opus100,ud | 93.16 | 94.67 | -1.51 | [-2.39, -0.68] |
| it | opus100,ud | 92.47 | 91.90 | +0.57 | [-0.56, +1.59] |
| pl | ersatz,opus100,ud | 93.15 | 94.14 | -0.99 | [-1.41, -0.58] |
| ru | ersatz,opus100,ud | 82.63 | 75.36 | +7.27 | [+5.89, +8.70] |
| tr | ersatz,opus100,ud | 95.02 | 94.00 | +1.02 | [+0.48, +1.55] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 41.97 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.44 |
| difference A-B (points) | +39.52 |
| percentile 95% CI (points) | [+39.02, +40.06] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.57 | 1.27 | +40.29 | [+39.02, +41.61] |
| en | ersatz,opus100,ud | 46.49 | 1.73 | +44.76 | [+43.61, +45.97] |
| es | opus100,ud | 37.81 | 1.36 | +36.45 | [+35.14, +37.76] |
| fr | ersatz,opus100,ud | 40.90 | 2.25 | +38.64 | [+37.46, +39.85] |
| it | opus100,ud | 36.91 | 3.10 | +33.81 | [+31.71, +35.98] |
| pl | ersatz,opus100,ud | 37.11 | 0.58 | +36.53 | [+35.60, +37.48] |
| ru | ersatz,opus100,ud | 37.13 | 3.01 | +34.12 | [+32.87, +35.40] |
| tr | ersatz,opus100,ud | 57.83 | 6.24 | +51.59 | [+49.63, +53.58] |
