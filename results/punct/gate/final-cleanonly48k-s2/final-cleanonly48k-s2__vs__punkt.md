# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.8s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 92.50 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.06 |
| difference A-B (points) | +1.44 |
| percentile 95% CI (points) | [+1.23, +1.65] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 93.42 | 91.71 | +1.71 | [+1.20, +2.21] |
| da | opus100,ud | 94.75 | 92.84 | +1.91 | [+1.07, +2.78] |
| de | ersatz,opus100,ud | 90.29 | 87.54 | +2.75 | [+2.08, +3.44] |
| el | opus100,ud | 95.58 | 90.23 | +5.34 | [+4.24, +6.47] |
| en | ersatz,opus100,ud | 95.26 | 93.06 | +2.20 | [+1.64, +2.78] |
| es | opus100,ud | 94.18 | 93.54 | +0.65 | [-0.15, +1.36] |
| et | ersatz,opus100,ud | 92.00 | 91.40 | +0.60 | [-0.10, +1.29] |
| fi | ersatz,opus100,ud | 94.51 | 93.70 | +0.81 | [+0.26, +1.39] |
| fr | ersatz,opus100,ud | 92.94 | 92.91 | +0.03 | [-0.97, +0.95] |
| it | opus100,ud | 92.19 | 90.85 | +1.35 | [+0.28, +2.44] |
| ml | opus100 | 80.85 | 79.88 | +0.97 | [-0.31, +2.22] |
| nl | opus100,ud | 92.81 | 95.87 | -3.06 | [-4.09, -2.07] |
| no | opus100,ud | 96.59 | 94.99 | +1.60 | [+1.15, +2.06] |
| pl | ersatz,opus100,ud | 93.07 | 92.49 | +0.58 | [+0.10, +1.06] |
| pt | opus100,ud | 93.60 | 91.36 | +2.24 | [+1.44, +3.04] |
| ru | ersatz,opus100,ud | 82.44 | 75.76 | +6.68 | [+4.82, +8.60] |
| sl | opus100,ud | 94.44 | 94.77 | -0.33 | [-1.42, +0.52] |
| sv | opus100,ud | 93.85 | 93.47 | +0.38 | [-0.31, +1.09] |
| tr | ersatz,opus100,ud | 94.81 | 93.85 | +0.96 | [+0.44, +1.46] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 42.46 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.23 |
| difference A-B (points) | +42.23 |
| percentile 95% CI (points) | [+41.92, +42.55] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 38.85 | 0.60 | +38.25 | [+37.42, +39.08] |
| da | opus100,ud | 44.80 | 0.06 | +44.74 | [+42.86, +46.68] |
| de | ersatz,opus100,ud | 41.65 | 0.15 | +41.50 | [+40.37, +42.65] |
| el | opus100,ud | 46.85 | 0.56 | +46.29 | [+44.28, +48.37] |
| en | ersatz,opus100,ud | 44.80 | 0.11 | +44.69 | [+43.57, +45.86] |
| es | opus100,ud | 37.69 | 0.17 | +37.52 | [+36.30, +38.75] |
| et | ersatz,opus100,ud | 32.76 | 0.39 | +32.37 | [+31.45, +33.34] |
| fi | ersatz,opus100,ud | 39.46 | 0.00 | +39.46 | [+38.48, +40.44] |
| fr | ersatz,opus100,ud | 39.71 | 0.52 | +39.19 | [+38.12, +40.30] |
| it | opus100,ud | 35.99 | 0.17 | +35.82 | [+34.00, +37.74] |
| ml | opus100 | 58.76 | 0.34 | +58.41 | [+56.50, +60.31] |
| nl | opus100,ud | 44.49 | 0.06 | +44.43 | [+42.83, +46.00] |
| no | opus100,ud | 51.81 | 0.14 | +51.67 | [+50.37, +52.96] |
| pl | ersatz,opus100,ud | 36.86 | 0.25 | +36.61 | [+35.77, +37.46] |
| pt | opus100,ud | 36.08 | 0.26 | +35.82 | [+34.43, +37.21] |
| ru | ersatz,opus100,ud | 36.27 | 0.36 | +35.90 | [+34.88, +36.94] |
| sl | opus100,ud | 36.54 | 0.18 | +36.36 | [+34.78, +37.92] |
| sv | opus100,ud | 46.99 | 0.11 | +46.88 | [+45.19, +48.62] |
| tr | ersatz,opus100,ud | 56.44 | 0.00 | +56.44 | [+55.20, +57.71] |
