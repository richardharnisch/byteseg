# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 92.45 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.06 |
| difference A-B (points) | +1.39 |
| percentile 95% CI (points) | [+1.18, +1.59] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 93.70 | 91.71 | +1.99 | [+1.54, +2.43] |
| da | opus100,ud | 94.40 | 92.84 | +1.56 | [+0.69, +2.47] |
| de | ersatz,opus100,ud | 89.92 | 87.54 | +2.37 | [+1.68, +3.07] |
| el | opus100,ud | 95.48 | 90.23 | +5.25 | [+4.11, +6.41] |
| en | ersatz,opus100,ud | 94.99 | 93.06 | +1.93 | [+1.39, +2.49] |
| es | opus100,ud | 93.79 | 93.54 | +0.25 | [-0.69, +1.08] |
| et | ersatz,opus100,ud | 92.14 | 91.40 | +0.74 | [+0.04, +1.43] |
| fi | ersatz,opus100,ud | 94.54 | 93.70 | +0.83 | [+0.28, +1.41] |
| fr | ersatz,opus100,ud | 93.16 | 92.91 | +0.25 | [-0.75, +1.19] |
| it | opus100,ud | 92.47 | 90.85 | +1.63 | [+0.44, +2.80] |
| ml | opus100 | 79.31 | 79.88 | -0.56 | [-1.76, +0.64] |
| nl | opus100,ud | 93.00 | 95.87 | -2.87 | [-3.81, -1.96] |
| no | opus100,ud | 96.47 | 94.99 | +1.48 | [+1.04, +1.93] |
| pl | ersatz,opus100,ud | 93.15 | 92.49 | +0.65 | [+0.21, +1.11] |
| pt | opus100,ud | 93.45 | 91.36 | +2.09 | [+1.31, +2.89] |
| ru | ersatz,opus100,ud | 82.63 | 75.76 | +6.87 | [+5.01, +8.75] |
| sl | opus100,ud | 94.85 | 94.77 | +0.08 | [-0.85, +0.87] |
| sv | opus100,ud | 94.09 | 93.47 | +0.62 | [-0.06, +1.33] |
| tr | ersatz,opus100,ud | 95.02 | 93.85 | +1.17 | [+0.69, +1.65] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 42.91 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.23 |
| difference A-B (points) | +42.67 |
| percentile 95% CI (points) | [+42.34, +43.01] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 39.86 | 0.60 | +39.26 | [+38.39, +40.14] |
| da | opus100,ud | 45.19 | 0.06 | +45.13 | [+43.11, +47.11] |
| de | ersatz,opus100,ud | 41.57 | 0.15 | +41.42 | [+40.17, +42.70] |
| el | opus100,ud | 45.64 | 0.56 | +45.09 | [+42.89, +47.34] |
| en | ersatz,opus100,ud | 46.49 | 0.11 | +46.38 | [+45.21, +47.57] |
| es | opus100,ud | 37.81 | 0.17 | +37.64 | [+36.42, +38.86] |
| et | ersatz,opus100,ud | 33.00 | 0.39 | +32.60 | [+31.70, +33.53] |
| fi | ersatz,opus100,ud | 39.86 | 0.00 | +39.86 | [+38.84, +40.89] |
| fr | ersatz,opus100,ud | 40.90 | 0.52 | +40.38 | [+39.27, +41.49] |
| it | opus100,ud | 36.91 | 0.17 | +36.74 | [+34.79, +38.82] |
| ml | opus100 | 57.81 | 0.34 | +57.47 | [+55.40, +59.47] |
| nl | opus100,ud | 45.29 | 0.06 | +45.23 | [+43.64, +46.83] |
| no | opus100,ud | 51.66 | 0.14 | +51.52 | [+50.20, +52.88] |
| pl | ersatz,opus100,ud | 37.11 | 0.25 | +36.86 | [+35.93, +37.78] |
| pt | opus100,ud | 36.87 | 0.26 | +36.60 | [+35.14, +38.08] |
| ru | ersatz,opus100,ud | 37.13 | 0.36 | +36.76 | [+35.69, +37.88] |
| sl | opus100,ud | 36.92 | 0.18 | +36.74 | [+35.26, +38.23] |
| sv | opus100,ud | 47.38 | 0.11 | +47.28 | [+45.57, +49.00] |
| tr | ersatz,opus100,ud | 57.83 | 0.00 | +57.83 | [+56.52, +59.17] |
