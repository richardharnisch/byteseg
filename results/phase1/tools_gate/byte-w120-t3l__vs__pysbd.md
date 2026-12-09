# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 13 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 84.47 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 66.44 |
| difference A-B (points) | +18.04 |
| percentile 95% CI (points) | [+17.09, +19.09] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.51 | 38.88 | +28.63 | [+26.02, +31.39] |
| de | opus100,ud | 87.50 | 56.59 | +30.91 | [+25.76, +36.64] |
| el | opus100,ud | 93.96 | 78.98 | +14.98 | [+12.27, +18.09] |
| en | opus100,ud | 91.34 | 66.67 | +24.67 | [+21.29, +28.18] |
| es | opus100,ud | 93.94 | 87.57 | +6.37 | [+4.73, +8.14] |
| fa | opus100,ud | 74.85 | 71.56 | +3.29 | [+2.03, +4.57] |
| fr | ud | 98.42 | 71.68 | +26.74 | [+21.01, +33.00] |
| hi | ersatz,opus100,ud | 82.08 | 68.46 | +13.62 | [+12.68, +14.54] |
| it | opus100,ud | 93.26 | 73.09 | +20.17 | [+16.29, +24.57] |
| ja | ersatz,opus100,ud | 77.70 | 76.97 | +0.73 | [+0.05, +1.41] |
| pl | ersatz,opus100,ud | 92.09 | 54.77 | +37.32 | [+34.28, +40.54] |
| ru | ud | 58.84 | 34.17 | +24.67 | [+18.59, +31.35] |
| zh | opus100,ud | 86.66 | 84.27 | +2.39 | [+1.71, +3.07] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 13.59 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.77 |
| difference A-B (points) | +12.83 |
| percentile 95% CI (points) | [+12.40, +13.28] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 2.46 | 2.51 | -0.06 | [-0.83, +0.97] |
| de | opus100,ud | 7.74 | 0.14 | +7.60 | [+5.96, +9.30] |
| el | opus100,ud | 6.80 | 1.53 | +5.27 | [+2.80, +8.10] |
| en | opus100,ud | 2.95 | 0.33 | +2.62 | [+1.72, +3.61] |
| es | opus100,ud | 2.80 | 0.57 | +2.23 | [+1.48, +2.98] |
| fa | opus100,ud | 33.39 | 0.44 | +32.95 | [+31.10, +34.70] |
| fr | ud | 4.07 | 0.89 | +3.18 | [+1.74, +4.72] |
| hi | ersatz,opus100,ud | 63.99 | 0.00 | +63.99 | [+62.96, +65.02] |
| it | opus100,ud | 3.50 | 0.79 | +2.71 | [+1.70, +3.80] |
| ja | ersatz,opus100,ud | 37.63 | 0.00 | +37.63 | [+35.72, +39.48] |
| pl | ersatz,opus100,ud | 2.71 | 0.93 | +1.78 | [+1.19, +2.39] |
| ru | ud | 7.18 | 1.84 | +5.34 | [+2.78, +8.31] |
| zh | opus100,ud | 1.50 | 0.00 | +1.50 | [+0.80, +2.32] |
