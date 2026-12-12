# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 19 languages compared. Computing time: 3.6s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 93.03 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 91.36 |
| difference A-B (points) | +1.67 |
| percentile 95% CI (points) | [+1.45, +1.88] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 92.62 | 90.75 | +1.86 | [+1.15, +2.48] |
| da | opus100,ud | 94.31 | 92.21 | +2.11 | [+1.07, +3.17] |
| de | ersatz,opus100,ud | 89.60 | 87.00 | +2.60 | [+1.34, +3.65] |
| el | opus100,ud | 94.80 | 88.84 | +5.96 | [+4.76, +7.24] |
| en | ersatz,opus100,ud | 94.43 | 92.44 | +1.99 | [+1.41, +2.62] |
| es | ersatz,opus100,ud | 95.82 | 94.92 | +0.90 | [+0.44, +1.34] |
| et | ersatz,opus100,ud | 93.07 | 92.06 | +1.01 | [+0.24, +1.87] |
| fi | ersatz,opus100,ud | 94.74 | 94.02 | +0.72 | [+0.17, +1.30] |
| fr | ersatz,opus100,ud | 94.42 | 91.15 | +3.28 | [+2.44, +4.14] |
| it | opus100,ud | 92.59 | 91.35 | +1.25 | [-0.07, +2.54] |
| ml | opus100 | 80.34 | 80.15 | +0.19 | [-1.12, +1.48] |
| nl | opus100,ud | 93.09 | 94.54 | -1.45 | [-2.72, -0.21] |
| no | opus100,ud | 96.89 | 95.20 | +1.69 | [+1.22, +2.18] |
| pl | ersatz,opus100,ud | 94.90 | 94.57 | +0.33 | [-0.16, +0.86] |
| pt | opus100,ud | 93.63 | 92.50 | +1.13 | [+0.24, +2.01] |
| ru | ersatz,opus100,ud | 87.56 | 82.88 | +4.68 | [+3.35, +6.11] |
| sl | opus100,ud | 95.50 | 94.97 | +0.53 | [-0.31, +1.70] |
| sv | opus100,ud | 93.99 | 93.17 | +0.82 | [+0.13, +1.58] |
| tr | ersatz,opus100,ud | 95.17 | 93.09 | +2.08 | [+1.51, +2.64] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 43.47 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.30 |
| difference A-B (points) | +43.16 |
| percentile 95% CI (points) | [+42.84, +43.51] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| cs | ersatz,opus100,ud | 39.45 | 0.52 | +38.93 | [+37.99, +39.84] |
| da | opus100,ud | 46.58 | 0.11 | +46.46 | [+44.53, +48.44] |
| de | ersatz,opus100,ud | 41.30 | 0.27 | +41.03 | [+39.85, +42.26] |
| el | opus100,ud | 46.73 | 0.35 | +46.38 | [+44.51, +48.32] |
| en | ersatz,opus100,ud | 43.85 | 0.07 | +43.77 | [+42.79, +44.76] |
| es | ersatz,opus100,ud | 40.44 | 0.30 | +40.15 | [+39.21, +41.10] |
| et | ersatz,opus100,ud | 32.87 | 0.22 | +32.64 | [+31.66, +33.63] |
| fi | ersatz,opus100,ud | 40.32 | 0.11 | +40.21 | [+39.22, +41.23] |
| fr | ersatz,opus100,ud | 41.64 | 0.22 | +41.43 | [+39.99, +42.87] |
| it | opus100,ud | 36.38 | 0.28 | +36.11 | [+33.64, +38.73] |
| ml | opus100 | 54.22 | 0.22 | +54.00 | [+52.18, +55.81] |
| nl | opus100,ud | 48.33 | 0.19 | +48.15 | [+46.38, +49.95] |
| no | opus100,ud | 53.00 | 0.62 | +52.37 | [+51.06, +53.64] |
| pl | ersatz,opus100,ud | 36.76 | 0.15 | +36.62 | [+35.53, +37.67] |
| pt | opus100,ud | 37.49 | 0.26 | +37.22 | [+35.93, +38.54] |
| ru | ersatz,opus100,ud | 36.16 | 1.12 | +35.04 | [+33.77, +36.32] |
| sl | opus100,ud | 40.01 | 0.39 | +39.61 | [+38.19, +41.03] |
| sv | opus100,ud | 48.90 | 0.38 | +48.52 | [+46.95, +50.10] |
| tr | ersatz,opus100,ud | 61.44 | 0.00 | +61.44 | [+60.18, +62.70] |
