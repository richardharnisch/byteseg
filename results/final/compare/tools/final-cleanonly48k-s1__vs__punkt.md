# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.7s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 92.99 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.36 |
| difference A-B (points) | +1.63 |
| percentile 95% CI (points) | [+1.42, +1.83] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 92.51 | 90.75 | +1.76 | [+1.23, +2.28] |
| da | opus100,ud | 94.03 | 92.21 | +1.82 | [+0.77, +2.92] |
| de | ersatz,opus100,ud | 89.66 | 87.00 | +2.66 | [+1.71, +3.54] |
| el | opus100,ud | 94.49 | 88.84 | +5.65 | [+4.53, +6.83] |
| en | ersatz,opus100,ud | 94.41 | 92.44 | +1.97 | [+1.39, +2.58] |
| es | ersatz,opus100,ud | 95.77 | 94.92 | +0.85 | [+0.39, +1.30] |
| et | ersatz,opus100,ud | 93.29 | 92.06 | +1.23 | [+0.48, +2.09] |
| fi | ersatz,opus100,ud | 94.90 | 94.02 | +0.89 | [+0.35, +1.45] |
| fr | ersatz,opus100,ud | 94.64 | 91.15 | +3.50 | [+2.57, +4.41] |
| it | opus100,ud | 92.76 | 91.35 | +1.41 | [+0.23, +2.64] |
| ml | opus100 | 79.43 | 80.15 | -0.73 | [-2.03, +0.61] |
| nl | opus100,ud | 92.81 | 94.54 | -1.73 | [-2.79, -0.55] |
| no | opus100,ud | 96.79 | 95.20 | +1.59 | [+1.09, +2.10] |
| pl | ersatz,opus100,ud | 95.07 | 94.57 | +0.50 | [-0.05, +1.08] |
| pt | opus100,ud | 94.11 | 92.50 | +1.61 | [+0.83, +2.41] |
| ru | ersatz,opus100,ud | 87.40 | 82.88 | +4.51 | [+3.21, +5.93] |
| sl | opus100,ud | 95.53 | 94.97 | +0.56 | [-0.30, +1.75] |
| sv | opus100,ud | 94.02 | 93.17 | +0.86 | [+0.14, +1.63] |
| tr | ersatz,opus100,ud | 95.11 | 93.09 | +2.01 | [+1.46, +2.57] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 43.79 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.30 |
| difference A-B (points) | +43.49 |
| percentile 95% CI (points) | [+43.16, +43.83] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 39.89 | 0.52 | +39.37 | [+38.45, +40.32] |
| da | opus100,ud | 47.39 | 0.11 | +47.28 | [+45.43, +49.20] |
| de | ersatz,opus100,ud | 41.33 | 0.27 | +41.07 | [+39.90, +42.28] |
| el | opus100,ud | 47.55 | 0.35 | +47.20 | [+45.33, +49.09] |
| en | ersatz,opus100,ud | 43.63 | 0.07 | +43.55 | [+42.46, +44.67] |
| es | ersatz,opus100,ud | 39.74 | 0.30 | +39.44 | [+38.46, +40.40] |
| et | ersatz,opus100,ud | 33.59 | 0.22 | +33.36 | [+32.41, +34.32] |
| fi | ersatz,opus100,ud | 39.66 | 0.11 | +39.55 | [+38.48, +40.62] |
| fr | ersatz,opus100,ud | 40.87 | 0.22 | +40.66 | [+39.17, +42.13] |
| it | opus100,ud | 36.39 | 0.28 | +36.12 | [+33.67, +38.77] |
| ml | opus100 | 57.36 | 0.22 | +57.14 | [+55.17, +59.12] |
| nl | opus100,ud | 48.19 | 0.19 | +48.01 | [+46.29, +49.71] |
| no | opus100,ud | 52.92 | 0.62 | +52.30 | [+50.94, +53.65] |
| pl | ersatz,opus100,ud | 37.21 | 0.15 | +37.06 | [+35.98, +38.18] |
| pt | opus100,ud | 38.14 | 0.26 | +37.88 | [+36.45, +39.30] |
| ru | ersatz,opus100,ud | 37.16 | 1.12 | +36.04 | [+34.69, +37.41] |
| sl | opus100,ud | 38.85 | 0.39 | +38.46 | [+37.03, +39.90] |
| sv | opus100,ud | 49.67 | 0.38 | +49.28 | [+47.80, +50.74] |
| tr | ersatz,opus100,ud | 62.52 | 0.00 | +62.52 | [+61.19, +63.82] |
