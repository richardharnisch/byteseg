# Non-inferiority comparison: routed:/home/richard/sat-cascade-staging/p5_models/c48k+s0/routed vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.8s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/c48k+s0/routed) | 92.27 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.06 |
| difference A-B (points) | +1.20 |
| percentile 95% CI (points) | [+0.99, +1.41] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 93.26 | 91.71 | +1.55 | [+1.09, +2.01] |
| da | opus100,ud | 94.32 | 92.84 | +1.48 | [+0.60, +2.36] |
| de | ersatz,opus100,ud | 90.03 | 87.54 | +2.48 | [+1.80, +3.18] |
| el | opus100,ud | 95.79 | 90.23 | +5.56 | [+4.36, +6.85] |
| en | ersatz,opus100,ud | 94.89 | 93.06 | +1.83 | [+1.31, +2.37] |
| es | opus100,ud | 93.62 | 93.54 | +0.09 | [-0.86, +0.95] |
| et | ersatz,opus100,ud | 91.88 | 91.40 | +0.48 | [-0.21, +1.16] |
| fi | ersatz,opus100,ud | 94.19 | 93.70 | +0.48 | [-0.07, +1.07] |
| fr | ersatz,opus100,ud | 92.82 | 92.91 | -0.10 | [-1.00, +0.77] |
| it | opus100,ud | 92.31 | 90.85 | +1.46 | [+0.45, +2.52] |
| ml | opus100 | 79.64 | 79.88 | -0.23 | [-1.53, +1.03] |
| nl | opus100,ud | 92.45 | 95.87 | -3.42 | [-4.49, -2.41] |
| no | opus100,ud | 96.53 | 94.99 | +1.54 | [+1.09, +2.01] |
| pl | ersatz,opus100,ud | 92.92 | 92.49 | +0.42 | [-0.03, +0.87] |
| pt | opus100,ud | 93.37 | 91.36 | +2.01 | [+1.23, +2.85] |
| ru | ersatz,opus100,ud | 82.04 | 75.76 | +6.28 | [+4.43, +8.19] |
| sl | opus100,ud | 94.44 | 94.77 | -0.33 | [-1.53, +0.59] |
| sv | opus100,ud | 93.60 | 93.47 | +0.12 | [-0.62, +0.86] |
| tr | ersatz,opus100,ud | 94.96 | 93.85 | +1.11 | [+0.63, +1.59] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade-staging/p5_models/c48k+s0/routed) | 42.67 |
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
