# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 13 languages compared. Computing time: 2.8s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 82.80 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 66.44 |
| difference A-B (points) | +16.36 |
| percentile 95% CI (points) | [+15.44, +17.65] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.61 | 38.88 | +24.73 | [+22.02, +31.42] |
| de | opus100,ud | 84.69 | 56.59 | +28.10 | [+22.93, +33.77] |
| el | opus100,ud | 92.86 | 78.98 | +13.88 | [+10.99, +17.11] |
| en | opus100,ud | 92.61 | 66.67 | +25.94 | [+22.57, +29.45] |
| es | opus100,ud | 90.96 | 87.57 | +3.39 | [+1.62, +5.28] |
| fa | opus100,ud | 77.84 | 71.56 | +6.27 | [+4.96, +7.65] |
| fr | ud | 96.32 | 71.68 | +24.64 | [+18.86, +30.98] |
| hi | ersatz,opus100,ud | 79.42 | 68.46 | +10.96 | [+9.87, +12.07] |
| it | opus100,ud | 90.06 | 73.09 | +16.97 | [+12.81, +21.63] |
| ja | ersatz,opus100,ud | 78.87 | 76.97 | +1.90 | [+0.91, +2.89] |
| pl | ersatz,opus100,ud | 88.89 | 54.77 | +34.12 | [+31.10, +37.37] |
| ru | ud | 57.80 | 34.17 | +23.63 | [+17.30, +30.67] |
| zh | opus100,ud | 82.45 | 84.27 | -1.81 | [-2.77, -0.89] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 45.32 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.77 |
| difference A-B (points) | +44.55 |
| percentile 95% CI (points) | [+44.04, +45.67] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.31 | 2.51 | +31.80 | [+29.36, +42.56] |
| de | opus100,ud | 46.86 | 0.14 | +46.72 | [+45.09, +48.36] |
| el | opus100,ud | 47.14 | 1.53 | +45.61 | [+43.17, +48.07] |
| en | opus100,ud | 48.96 | 0.33 | +48.63 | [+46.84, +50.48] |
| es | opus100,ud | 39.18 | 0.57 | +38.61 | [+37.18, +40.01] |
| fa | opus100,ud | 62.28 | 0.44 | +61.84 | [+60.41, +63.26] |
| fr | ud | 45.09 | 0.89 | +44.20 | [+41.91, +46.45] |
| hi | ersatz,opus100,ud | 69.29 | 0.00 | +69.29 | [+68.41, +70.22] |
| it | opus100,ud | 36.94 | 0.79 | +36.15 | [+33.93, +38.38] |
| ja | ersatz,opus100,ud | 57.35 | 0.00 | +57.35 | [+55.81, +58.90] |
| pl | ersatz,opus100,ud | 37.19 | 0.93 | +36.26 | [+35.20, +37.30] |
| ru | ud | 35.66 | 1.84 | +33.82 | [+30.99, +36.69] |
| zh | opus100,ud | 28.86 | 0.00 | +28.86 | [+26.74, +30.93] |
