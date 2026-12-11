# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 92.54 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.06 |
| difference A-B (points) | +1.47 |
| percentile 95% CI (points) | [+1.27, +1.68] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 93.68 | 91.71 | +1.97 | [+1.53, +2.40] |
| da | opus100,ud | 94.77 | 92.84 | +1.93 | [+1.07, +2.84] |
| de | ersatz,opus100,ud | 90.61 | 87.54 | +3.07 | [+2.37, +3.77] |
| el | opus100,ud | 95.89 | 90.23 | +5.65 | [+4.56, +6.82] |
| en | ersatz,opus100,ud | 94.94 | 93.06 | +1.88 | [+1.34, +2.45] |
| es | opus100,ud | 94.11 | 93.54 | +0.58 | [-0.22, +1.30] |
| et | ersatz,opus100,ud | 92.14 | 91.40 | +0.74 | [+0.06, +1.43] |
| fi | ersatz,opus100,ud | 94.43 | 93.70 | +0.72 | [+0.15, +1.31] |
| fr | ersatz,opus100,ud | 93.16 | 92.91 | +0.25 | [-0.63, +1.08] |
| it | opus100,ud | 92.65 | 90.85 | +1.81 | [+0.73, +2.93] |
| ml | opus100 | 80.19 | 79.88 | +0.32 | [-0.96, +1.57] |
| nl | opus100,ud | 92.93 | 95.87 | -2.93 | [-3.94, -1.98] |
| no | opus100,ud | 96.53 | 94.99 | +1.54 | [+1.12, +1.98] |
| pl | ersatz,opus100,ud | 93.27 | 92.49 | +0.78 | [+0.33, +1.23] |
| pt | opus100,ud | 93.49 | 91.36 | +2.13 | [+1.34, +2.94] |
| ru | ersatz,opus100,ud | 82.03 | 75.76 | +6.27 | [+4.44, +8.17] |
| sl | opus100,ud | 94.60 | 94.77 | -0.17 | [-1.31, +0.70] |
| sv | opus100,ud | 93.88 | 93.47 | +0.41 | [-0.34, +1.14] |
| tr | ersatz,opus100,ud | 94.95 | 93.85 | +1.10 | [+0.58, +1.61] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 42.67 |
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
