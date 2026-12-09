# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs tool:punkt:pretrained:nltk-3.10.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 10 languages compared. Computing time: 3.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 91.16 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 87.53 |
| difference A-B (points) | +3.64 |
| percentile 95% CI (points) | [+3.19, +4.11] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 89.92 | 84.96 | +4.96 | [+4.22, +5.72] |
| el | opus100,ud | 95.88 | 90.23 | +5.64 | [+4.58, +6.74] |
| en | opus100,ud | 92.81 | 90.88 | +1.92 | [+1.30, +2.57] |
| es | opus100,ud | 94.31 | 93.54 | +0.78 | [+0.17, +1.36] |
| fi | opus100,ud | 94.01 | 92.49 | +1.53 | [+0.74, +2.31] |
| fr | ud | 98.73 | 97.46 | +1.27 | [+0.59, +1.95] |
| it | opus100,ud | 93.78 | 90.85 | +2.93 | [+1.92, +3.98] |
| pl | ersatz,opus100,ud | 93.69 | 92.49 | +1.20 | [+0.79, +1.61] |
| ru | ud | 63.59 | 48.52 | +15.07 | [+11.18, +19.24] |
| tr | opus100,ud | 94.92 | 93.83 | +1.09 | [+0.34, +1.82] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 34.52 |
| macro F1 B (tool:punkt:pretrained:nltk-3.10.4) | 0.24 |
| difference A-B (points) | +34.28 |
| percentile 95% CI (points) | [+33.47, +35.06] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| de | opus100,ud | 46.71 | 0.17 | +46.54 | [+44.23, +48.78] |
| el | opus100,ud | 35.26 | 0.56 | +34.71 | [+31.62, +37.81] |
| en | opus100,ud | 35.15 | 0.06 | +35.09 | [+33.04, +37.11] |
| es | opus100,ud | 26.16 | 0.17 | +25.99 | [+24.19, +27.81] |
| fi | opus100,ud | 34.66 | 0.00 | +34.66 | [+32.58, +36.78] |
| fr | ud | 40.79 | 0.60 | +40.19 | [+37.35, +43.02] |
| it | opus100,ud | 26.08 | 0.17 | +25.91 | [+22.96, +28.81] |
| pl | ersatz,opus100,ud | 26.79 | 0.25 | +26.54 | [+25.10, +27.95] |
| ru | ud | 25.75 | 0.47 | +25.28 | [+21.79, +28.88] |
| tr | opus100,ud | 47.87 | 0.00 | +47.87 | [+45.52, +50.22] |
