# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:udpipe:tokenize:ufal.udpipe-1.4.0.1

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 8 languages compared. Computing time: 1.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 91.97 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 90.60 |
| difference A-B (points) | +1.36 |
| percentile 95% CI (points) | [+1.08, +1.66] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 90.61 | 87.68 | +2.93 | [+2.27, +3.59] |
| en | ersatz,opus100,ud | 94.94 | 94.24 | +0.70 | [+0.19, +1.22] |
| es | opus100,ud | 94.11 | 92.84 | +1.27 | [+0.44, +2.05] |
| fr | ersatz,opus100,ud | 93.16 | 94.67 | -1.51 | [-2.30, -0.78] |
| it | opus100,ud | 92.65 | 91.90 | +0.75 | [-0.17, +1.65] |
| pl | ersatz,opus100,ud | 93.27 | 94.14 | -0.87 | [-1.27, -0.46] |
| ru | ersatz,opus100,ud | 82.03 | 75.36 | +6.67 | [+5.25, +8.18] |
| tr | ersatz,opus100,ud | 94.95 | 94.00 | +0.94 | [+0.38, +1.49] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 42.08 |
| macro F1 B (tool:udpipe:tokenize:ufal.udpipe-1.4.0.1) | 2.44 |
| difference A-B (points) | +39.63 |
| percentile 95% CI (points) | [+39.14, +40.15] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | ersatz,opus100,ud | 41.88 | 1.27 | +40.61 | [+39.43, +41.80] |
| en | ersatz,opus100,ud | 46.09 | 1.73 | +44.36 | [+43.20, +45.55] |
| es | opus100,ud | 38.71 | 1.36 | +37.35 | [+36.04, +38.70] |
| fr | ersatz,opus100,ud | 41.08 | 2.25 | +38.82 | [+37.67, +40.06] |
| it | opus100,ud | 36.80 | 3.10 | +33.69 | [+31.68, +35.86] |
| pl | ersatz,opus100,ud | 37.60 | 0.58 | +37.03 | [+36.13, +37.91] |
| ru | ersatz,opus100,ud | 36.13 | 3.01 | +33.12 | [+31.82, +34.43] |
| tr | ersatz,opus100,ud | 58.34 | 6.24 | +52.10 | [+50.21, +53.99] |
