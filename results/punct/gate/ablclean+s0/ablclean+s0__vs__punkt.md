# Non-inferiority comparison: routed:/home/richard/sat-cascade-staging/p5_models/ablclean+s0/routed vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/ablclean+s0/routed) | 87.76 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.06 |
| difference A-B (points) | -3.31 |
| percentile 95% CI (points) | [-3.55, -3.05] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 88.43 | 91.71 | -3.28 | [-3.77, -2.78] |
| da | opus100,ud | 90.47 | 92.84 | -2.37 | [-3.56, -1.19] |
| de | ersatz,opus100,ud | 82.56 | 87.54 | -4.98 | [-5.89, -4.12] |
| el | opus100,ud | 93.02 | 90.23 | +2.78 | [+1.13, +4.46] |
| en | ersatz,opus100,ud | 92.24 | 93.06 | -0.82 | [-1.41, -0.22] |
| es | opus100,ud | 89.87 | 93.54 | -3.67 | [-4.66, -2.73] |
| et | ersatz,opus100,ud | 84.54 | 91.40 | -6.86 | [-7.81, -5.90] |
| fi | ersatz,opus100,ud | 89.77 | 93.70 | -3.93 | [-4.76, -3.10] |
| fr | ersatz,opus100,ud | 89.26 | 92.91 | -3.65 | [-4.65, -2.70] |
| it | opus100,ud | 88.86 | 90.85 | -1.99 | [-3.29, -0.73] |
| ml | opus100 | 69.60 | 79.88 | -10.28 | [-11.72, -8.84] |
| nl | opus100,ud | 90.05 | 95.87 | -5.82 | [-6.91, -4.75] |
| no | opus100,ud | 94.93 | 94.99 | -0.06 | [-0.56, +0.45] |
| pl | ersatz,opus100,ud | 87.74 | 92.49 | -4.75 | [-5.32, -4.17] |
| pt | opus100,ud | 89.97 | 91.36 | -1.39 | [-2.43, -0.32] |
| ru | ersatz,opus100,ud | 73.39 | 75.76 | -2.38 | [-4.26, -0.36] |
| sl | opus100,ud | 90.47 | 94.77 | -4.30 | [-5.96, -3.02] |
| sv | opus100,ud | 91.15 | 93.47 | -2.32 | [-3.15, -1.50] |
| tr | ersatz,opus100,ud | 91.05 | 93.85 | -2.81 | [-3.45, -2.16] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/ablclean+s0/routed) | 42.67 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.23 |
| difference A-B (points) | +42.43 |
| percentile 95% CI (points) | [+42.10, +42.77] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 39.23 | 0.60 | +38.63 | [+37.78, +39.49] |
| da | opus100,ud | 44.34 | 0.06 | +44.28 | [+42.33, +46.28] |
| de | ersatz,opus100,ud | 41.88 | 0.15 | +41.73 | [+40.60, +42.89] |
| el | opus100,ud | 46.56 | 0.56 | +46.01 | [+43.83, +48.22] |
| en | ersatz,opus100,ud | 46.09 | 0.11 | +45.98 | [+44.84, +47.14] |
| es | opus100,ud | 38.71 | 0.17 | +38.54 | [+37.28, +39.83] |
| et | ersatz,opus100,ud | 32.78 | 0.39 | +32.38 | [+31.46, +33.34] |
| fi | ersatz,opus100,ud | 39.69 | 0.00 | +39.69 | [+38.65, +40.75] |
| fr | ersatz,opus100,ud | 41.08 | 0.52 | +40.56 | [+39.48, +41.69] |
| it | opus100,ud | 36.80 | 0.17 | +36.63 | [+34.68, +38.70] |
| ml | opus100 | 53.98 | 0.34 | +53.64 | [+51.62, +55.61] |
| nl | opus100,ud | 44.70 | 0.06 | +44.65 | [+42.98, +46.28] |
| no | opus100,ud | 51.71 | 0.14 | +51.57 | [+50.23, +52.92] |
| pl | ersatz,opus100,ud | 37.60 | 0.25 | +37.35 | [+36.49, +38.21] |
| pt | opus100,ud | 36.78 | 0.26 | +36.51 | [+35.04, +37.97] |
| ru | ersatz,opus100,ud | 36.13 | 0.36 | +35.76 | [+34.67, +36.88] |
| sl | opus100,ud | 36.69 | 0.18 | +36.51 | [+34.90, +38.06] |
| sv | opus100,ud | 47.56 | 0.11 | +47.46 | [+45.76, +49.15] |
| tr | ersatz,opus100,ud | 58.34 | 0.00 | +58.34 | [+57.09, +59.64] |
