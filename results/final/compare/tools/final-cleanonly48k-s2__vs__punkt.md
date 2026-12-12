# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.7s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 93.04 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.36 |
| difference A-B (points) | +1.68 |
| percentile 95% CI (points) | [+1.47, +1.90] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 92.23 | 90.75 | +1.48 | [+0.68, +2.15] |
| da | opus100,ud | 94.11 | 92.21 | +1.90 | [+0.89, +2.94] |
| de | ersatz,opus100,ud | 89.78 | 87.00 | +2.78 | [+1.66, +3.78] |
| el | opus100,ud | 94.65 | 88.84 | +5.81 | [+4.64, +7.01] |
| en | ersatz,opus100,ud | 94.33 | 92.44 | +1.89 | [+1.29, +2.52] |
| es | ersatz,opus100,ud | 95.77 | 94.92 | +0.85 | [+0.40, +1.30] |
| et | ersatz,opus100,ud | 92.81 | 92.06 | +0.75 | [-0.02, +1.62] |
| fi | ersatz,opus100,ud | 94.47 | 94.02 | +0.45 | [-0.11, +1.04] |
| fr | ersatz,opus100,ud | 94.33 | 91.15 | +3.18 | [+2.28, +4.06] |
| it | opus100,ud | 92.70 | 91.35 | +1.35 | [+0.04, +2.66] |
| ml | opus100 | 80.56 | 80.15 | +0.40 | [-0.93, +1.72] |
| nl | opus100,ud | 93.55 | 94.54 | -0.99 | [-2.01, +0.14] |
| no | opus100,ud | 96.77 | 95.20 | +1.57 | [+1.09, +2.07] |
| pl | ersatz,opus100,ud | 95.09 | 94.57 | +0.52 | [-0.03, +1.09] |
| pt | opus100,ud | 93.97 | 92.50 | +1.47 | [+0.53, +2.37] |
| ru | ersatz,opus100,ud | 87.65 | 82.88 | +4.77 | [+3.41, +6.21] |
| sl | opus100,ud | 95.54 | 94.97 | +0.56 | [-0.30, +1.75] |
| sv | opus100,ud | 94.18 | 93.17 | +1.01 | [+0.32, +1.74] |
| tr | ersatz,opus100,ud | 95.33 | 93.09 | +2.24 | [+1.70, +2.78] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 43.34 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.30 |
| difference A-B (points) | +43.04 |
| percentile 95% CI (points) | [+42.72, +43.39] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 38.90 | 0.52 | +38.39 | [+37.45, +39.32] |
| da | opus100,ud | 46.60 | 0.11 | +46.49 | [+44.71, +48.32] |
| de | ersatz,opus100,ud | 41.49 | 0.27 | +41.22 | [+40.04, +42.44] |
| el | opus100,ud | 47.40 | 0.35 | +47.05 | [+45.11, +49.08] |
| en | ersatz,opus100,ud | 43.67 | 0.07 | +43.59 | [+42.59, +44.60] |
| es | ersatz,opus100,ud | 38.96 | 0.30 | +38.67 | [+37.70, +39.65] |
| et | ersatz,opus100,ud | 32.61 | 0.22 | +32.39 | [+31.41, +33.39] |
| fi | ersatz,opus100,ud | 40.16 | 0.11 | +40.05 | [+39.07, +41.05] |
| fr | ersatz,opus100,ud | 40.84 | 0.22 | +40.63 | [+39.21, +42.08] |
| it | opus100,ud | 36.24 | 0.28 | +35.96 | [+33.63, +38.50] |
| ml | opus100 | 57.75 | 0.22 | +57.52 | [+55.71, +59.37] |
| nl | opus100,ud | 47.52 | 0.19 | +47.34 | [+45.57, +49.14] |
| no | opus100,ud | 52.82 | 0.62 | +52.20 | [+50.84, +53.55] |
| pl | ersatz,opus100,ud | 36.25 | 0.15 | +36.10 | [+35.08, +37.14] |
| pt | opus100,ud | 38.26 | 0.26 | +38.00 | [+36.67, +39.33] |
| ru | ersatz,opus100,ud | 36.54 | 1.12 | +35.42 | [+34.15, +36.72] |
| sl | opus100,ud | 39.08 | 0.39 | +38.68 | [+37.25, +40.09] |
| sv | opus100,ud | 47.99 | 0.38 | +47.61 | [+46.01, +49.20] |
| tr | ersatz,opus100,ud | 60.46 | 0.00 | +60.46 | [+59.23, +61.68] |
