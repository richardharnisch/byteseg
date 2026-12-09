# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 10 languages compared. Computing time: 1.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 89.34 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 87.53 |
| difference A-B (points) | +1.82 |
| percentile 95% CI (points) | [+1.48, +2.18] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 86.72 | 84.96 | +1.75 | [+1.11, +2.41] |
| el | opus100,ud | 93.31 | 90.23 | +3.08 | [+2.10, +4.00] |
| en | opus100,ud | 90.53 | 90.88 | -0.35 | [-1.18, +0.44] |
| es | opus100,ud | 93.60 | 93.54 | +0.07 | [-0.52, +0.59] |
| fi | opus100,ud | 93.64 | 92.49 | +1.15 | [+0.51, +1.87] |
| fr | ud | 98.29 | 97.46 | +0.83 | [+0.15, +1.53] |
| it | opus100,ud | 92.37 | 90.85 | +1.53 | [+0.65, +2.45] |
| pl | ersatz,opus100,ud | 92.13 | 92.49 | -0.36 | [-0.70, -0.01] |
| ru | ud | 58.57 | 48.52 | +10.05 | [+7.35, +12.90] |
| tr | opus100,ud | 94.27 | 93.83 | +0.44 | [-0.25, +1.10] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 5.57 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.24 |
| difference A-B (points) | +5.32 |
| percentile 95% CI (points) | [+4.87, +5.78] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 4.14 | 0.17 | +3.96 | [+2.83, +5.14] |
| el | opus100,ud | 5.32 | 0.56 | +4.76 | [+3.27, +6.34] |
| en | opus100,ud | 2.23 | 0.06 | +2.18 | [+1.48, +2.93] |
| es | opus100,ud | 2.82 | 0.17 | +2.65 | [+1.95, +3.41] |
| fi | opus100,ud | 3.50 | 0.00 | +3.50 | [+2.63, +4.45] |
| fr | ud | 1.34 | 0.60 | +0.74 | [-0.15, +1.77] |
| it | opus100,ud | 3.01 | 0.17 | +2.84 | [+1.97, +3.82] |
| pl | ersatz,opus100,ud | 2.73 | 0.25 | +2.47 | [+1.92, +3.04] |
| ru | ud | 6.42 | 0.47 | +5.95 | [+3.14, +9.21] |
| tr | opus100,ud | 24.16 | 0.00 | +24.16 | [+21.99, +26.42] |
