# Non-inferiority comparison: routed:/home/richard/sat-cascade-staging/p5_models/deep48k+s0/routed vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/deep48k+s0/routed) | 92.32 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.06 |
| difference A-B (points) | +1.25 |
| percentile 95% CI (points) | [+1.05, +1.46] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 93.63 | 91.71 | +1.91 | [+1.43, +2.40] |
| da | opus100,ud | 94.29 | 92.84 | +1.45 | [+0.54, +2.40] |
| de | ersatz,opus100,ud | 90.13 | 87.54 | +2.58 | [+1.91, +3.27] |
| el | opus100,ud | 95.77 | 90.23 | +5.53 | [+4.36, +6.77] |
| en | ersatz,opus100,ud | 95.28 | 93.06 | +2.22 | [+1.66, +2.83] |
| es | opus100,ud | 93.85 | 93.54 | +0.31 | [-0.62, +1.14] |
| et | ersatz,opus100,ud | 91.61 | 91.40 | +0.21 | [-0.48, +0.92] |
| fi | ersatz,opus100,ud | 94.03 | 93.70 | +0.32 | [-0.27, +0.94] |
| fr | ersatz,opus100,ud | 92.87 | 92.91 | -0.04 | [-1.00, +0.87] |
| it | opus100,ud | 92.65 | 90.85 | +1.80 | [+0.75, +2.88] |
| ml | opus100 | 79.39 | 79.88 | -0.48 | [-1.79, +0.83] |
| nl | opus100,ud | 92.31 | 95.87 | -3.56 | [-4.56, -2.58] |
| no | opus100,ud | 96.55 | 94.99 | +1.57 | [+1.11, +2.02] |
| pl | ersatz,opus100,ud | 92.97 | 92.49 | +0.48 | [+0.03, +0.93] |
| pt | opus100,ud | 93.50 | 91.36 | +2.14 | [+1.38, +2.93] |
| ru | ersatz,opus100,ud | 82.15 | 75.76 | +6.39 | [+4.59, +8.26] |
| sl | opus100,ud | 94.42 | 94.77 | -0.35 | [-1.33, +0.46] |
| sv | opus100,ud | 93.74 | 93.47 | +0.27 | [-0.48, +1.00] |
| tr | ersatz,opus100,ud | 94.92 | 93.85 | +1.07 | [+0.54, +1.57] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/deep48k+s0/routed) | 42.67 |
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
