# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 13 languages compared. Computing time: 1.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 86.00 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 66.44 |
| difference A-B (points) | +19.56 |
| percentile 95% CI (points) | [+18.61, +20.65] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 38.88 | +26.54 | [+23.69, +30.23] |
| de | opus100,ud | 90.13 | 56.59 | +33.54 | [+28.38, +39.25] |
| el | opus100,ud | 95.96 | 78.98 | +16.99 | [+14.25, +20.09] |
| en | opus100,ud | 92.64 | 66.67 | +25.97 | [+22.61, +29.42] |
| es | opus100,ud | 94.53 | 87.57 | +6.96 | [+5.33, +8.74] |
| fa | opus100,ud | 77.03 | 71.56 | +5.46 | [+4.29, +6.70] |
| fr | ud | 98.91 | 71.68 | +27.23 | [+21.51, +33.45] |
| hi | ersatz,opus100,ud | 82.85 | 68.46 | +14.39 | [+13.47, +15.32] |
| it | opus100,ud | 93.56 | 73.09 | +20.47 | [+16.62, +24.84] |
| ja | ersatz,opus100,ud | 81.04 | 76.97 | +4.07 | [+3.21, +4.92] |
| pl | ersatz,opus100,ud | 93.92 | 54.77 | +39.15 | [+36.12, +42.37] |
| ru | ud | 65.83 | 34.17 | +31.66 | [+25.63, +38.21] |
| zh | opus100,ud | 86.17 | 84.27 | +1.90 | [+1.23, +2.60] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 35.36 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.77 |
| difference A-B (points) | +34.59 |
| percentile 95% CI (points) | [+33.95, +35.36] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.35 | 2.51 | +20.84 | [+18.28, +25.56] |
| de | opus100,ud | 44.49 | 0.14 | +44.35 | [+42.09, +46.52] |
| el | opus100,ud | 35.52 | 1.53 | +33.99 | [+31.33, +36.65] |
| en | opus100,ud | 30.74 | 0.33 | +30.42 | [+28.06, +32.73] |
| es | opus100,ud | 24.00 | 0.57 | +23.43 | [+21.65, +25.18] |
| fa | opus100,ud | 50.56 | 0.44 | +50.12 | [+48.50, +51.71] |
| fr | ud | 36.18 | 0.89 | +35.30 | [+31.88, +38.67] |
| hi | ersatz,opus100,ud | 68.57 | 0.00 | +68.57 | [+67.60, +69.54] |
| it | opus100,ud | 23.41 | 0.79 | +22.62 | [+19.98, +25.35] |
| ja | ersatz,opus100,ud | 53.36 | 0.00 | +53.36 | [+51.59, +55.03] |
| pl | ersatz,opus100,ud | 23.64 | 0.93 | +22.71 | [+21.31, +24.11] |
| ru | ud | 27.78 | 1.84 | +25.94 | [+22.30, +29.65] |
| zh | opus100,ud | 18.01 | 0.00 | +18.01 | [+15.80, +20.20] |
