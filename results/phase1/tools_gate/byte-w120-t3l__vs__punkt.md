# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 10 languages compared. Computing time: 1.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 89.76 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 87.53 |
| difference A-B (points) | +2.23 |
| percentile 95% CI (points) | [+1.86, +2.62] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 87.50 | 84.96 | +2.54 | [+1.87, +3.22] |
| el | opus100,ud | 93.96 | 90.23 | +3.72 | [+2.92, +4.54] |
| en | opus100,ud | 91.34 | 90.88 | +0.46 | [-0.38, +1.26] |
| es | opus100,ud | 93.94 | 93.54 | +0.40 | [-0.34, +1.04] |
| fi | opus100,ud | 93.74 | 92.49 | +1.26 | [+0.58, +1.99] |
| fr | ud | 98.42 | 97.46 | +0.96 | [+0.31, +1.64] |
| it | opus100,ud | 93.26 | 90.85 | +2.41 | [+1.44, +3.44] |
| pl | ersatz,opus100,ud | 92.09 | 92.49 | -0.40 | [-0.76, -0.02] |
| ru | ud | 58.84 | 48.52 | +10.32 | [+7.33, +13.41] |
| tr | opus100,ud | 94.49 | 93.83 | +0.66 | [+0.00, +1.30] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 7.17 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.24 |
| difference A-B (points) | +6.93 |
| percentile 95% CI (points) | [+6.39, +7.47] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 7.74 | 0.17 | +7.57 | [+5.93, +9.27] |
| el | opus100,ud | 6.80 | 0.56 | +6.25 | [+3.82, +9.03] |
| en | opus100,ud | 2.95 | 0.06 | +2.90 | [+2.03, +3.86] |
| es | opus100,ud | 2.80 | 0.17 | +2.63 | [+1.86, +3.43] |
| fi | opus100,ud | 4.51 | 0.00 | +4.51 | [+3.43, +5.66] |
| fr | ud | 4.07 | 0.60 | +3.47 | [+1.90, +5.04] |
| it | opus100,ud | 3.50 | 0.17 | +3.33 | [+2.28, +4.48] |
| pl | ersatz,opus100,ud | 2.71 | 0.25 | +2.45 | [+1.89, +3.03] |
| ru | ud | 7.18 | 0.47 | +6.71 | [+3.96, +9.81] |
| tr | opus100,ud | 29.43 | 0.00 | +29.43 | [+27.21, +31.65] |
