# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 13 languages compared. Computing time: 2.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 84.13 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 66.44 |
| difference A-B (points) | +17.69 |
| percentile 95% CI (points) | [+16.76, +18.74] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 68.29 | 38.88 | +29.41 | [+26.74, +32.48] |
| de | opus100,ud | 86.72 | 56.59 | +30.13 | [+25.02, +35.76] |
| el | opus100,ud | 93.31 | 78.98 | +14.33 | [+11.65, +17.39] |
| en | opus100,ud | 90.53 | 66.67 | +23.86 | [+20.50, +27.34] |
| es | opus100,ud | 93.60 | 87.57 | +6.03 | [+4.39, +7.83] |
| fa | opus100,ud | 74.24 | 71.56 | +2.68 | [+1.38, +4.03] |
| fr | ud | 98.29 | 71.68 | +26.61 | [+20.88, +32.88] |
| hi | ersatz,opus100,ud | 81.83 | 68.46 | +13.37 | [+12.39, +14.32] |
| it | opus100,ud | 92.37 | 73.09 | +19.28 | [+15.48, +23.65] |
| ja | ersatz,opus100,ud | 77.10 | 76.97 | +0.13 | [-0.62, +0.88] |
| pl | ersatz,opus100,ud | 92.13 | 54.77 | +37.36 | [+34.35, +40.55] |
| ru | ud | 58.57 | 34.17 | +24.40 | [+18.50, +30.85] |
| zh | opus100,ud | 86.64 | 84.27 | +2.37 | [+1.74, +3.02] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 13.22 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.77 |
| difference A-B (points) | +12.45 |
| percentile 95% CI (points) | [+12.09, +12.82] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.46 | 2.51 | +0.94 | [+0.31, +1.85] |
| de | opus100,ud | 4.14 | 0.14 | +3.99 | [+2.93, +5.12] |
| el | opus100,ud | 5.32 | 1.53 | +3.79 | [+2.41, +5.26] |
| en | opus100,ud | 2.23 | 0.33 | +1.90 | [+1.18, +2.70] |
| es | opus100,ud | 2.82 | 0.57 | +2.25 | [+1.62, +2.93] |
| fa | opus100,ud | 36.87 | 0.44 | +36.43 | [+34.67, +38.16] |
| fr | ud | 1.34 | 0.89 | +0.45 | [-0.29, +1.19] |
| hi | ersatz,opus100,ud | 62.80 | 0.00 | +62.80 | [+61.68, +63.91] |
| it | opus100,ud | 3.01 | 0.79 | +2.22 | [+1.25, +3.26] |
| ja | ersatz,opus100,ud | 40.12 | 0.00 | +40.12 | [+38.34, +41.87] |
| pl | ersatz,opus100,ud | 2.73 | 0.93 | +1.80 | [+1.23, +2.37] |
| ru | ud | 6.42 | 1.84 | +4.58 | [+1.96, +7.69] |
| zh | opus100,ud | 0.54 | 0.00 | +0.54 | [+0.22, +0.87] |
