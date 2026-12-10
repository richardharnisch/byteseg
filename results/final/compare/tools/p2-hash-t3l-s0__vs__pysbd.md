# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 23 languages compared. Computing time: 4.7s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 83.71 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 63.91 |
| difference A-B (points) | +19.80 |
| percentile 95% CI (points) | [+19.02, +20.82] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 47.05 | 5.86 | +41.18 | [+38.95, +43.34] |
| ar | ersatz,opus100,ud | 75.13 | 37.39 | +37.74 | [+34.82, +40.80] |
| bg | opus100,ud | 94.84 | 73.86 | +20.98 | [+17.44, +24.93] |
| da | opus100,ud | 91.39 | 71.26 | +20.13 | [+16.11, +24.60] |
| de | ersatz,opus100,ud | 85.43 | 80.57 | +4.86 | [+2.80, +7.01] |
| el | opus100,ud | 92.61 | 76.85 | +15.76 | [+13.40, +18.33] |
| en | ersatz,opus100,ud | 91.61 | 69.74 | +21.86 | [+19.23, +24.77] |
| es | ersatz,opus100,ud | 93.22 | 65.97 | +27.25 | [+24.22, +30.52] |
| fa | opus100,ud | 77.33 | 70.36 | +6.97 | [+5.67, +8.33] |
| fr | ersatz,opus100,ud | 92.84 | 79.67 | +13.18 | [+9.29, +17.80] |
| hi | ersatz,opus100,ud | 81.10 | 70.09 | +11.01 | [+9.84, +12.19] |
| hy | opus100,ud | 87.34 | 75.57 | +11.76 | [+10.68, +12.92] |
| it | opus100,ud | 90.22 | 72.48 | +17.74 | [+12.64, +23.65] |
| ja | ersatz,opus100,ud | 79.36 | 76.08 | +3.28 | [+2.07, +4.54] |
| kk | ersatz,opus100,ud | 87.37 | 65.28 | +22.09 | [+19.37, +25.12] |
| mr | opus100,ud | 92.21 | 73.26 | +18.95 | [+6.58, +36.33] |
| my | opus100 | 50.31 | 27.35 | +22.96 | [+20.42, +25.51] |
| nl | opus100,ud | 92.06 | 55.96 | +36.10 | [+32.73, +39.52] |
| pl | ersatz,opus100,ud | 91.58 | 49.39 | +42.19 | [+38.33, +46.38] |
| ru | ersatz,opus100,ud | 81.82 | 62.75 | +19.06 | [+15.58, +22.86] |
| sk | opus100,ud | 91.65 | 57.84 | +33.81 | [+30.32, +37.40] |
| ur | opus100,ud | 73.92 | 65.17 | +8.76 | [+7.37, +10.19] |
| zh | ersatz,opus100,ud | 84.84 | 87.09 | -2.25 | [-2.91, -1.59] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 48.65 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.69 |
| difference A-B (points) | +47.96 |
| percentile 95% CI (points) | [+47.49, +48.49] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 45.22 | 0.00 | +45.22 | [+43.21, +47.20] |
| ar | ersatz,opus100,ud | 39.54 | 2.09 | +37.45 | [+35.56, +39.35] |
| bg | opus100,ud | 48.50 | 0.17 | +48.33 | [+46.92, +49.77] |
| da | opus100,ud | 47.91 | 1.63 | +46.29 | [+43.96, +48.60] |
| de | ersatz,opus100,ud | 43.42 | 0.63 | +42.78 | [+41.33, +44.25] |
| el | opus100,ud | 47.03 | 3.41 | +43.62 | [+40.70, +46.30] |
| en | ersatz,opus100,ud | 43.86 | 0.46 | +43.40 | [+42.28, +44.52] |
| es | ersatz,opus100,ud | 40.68 | 0.37 | +40.31 | [+39.25, +41.39] |
| fa | opus100,ud | 62.80 | 0.48 | +62.32 | [+61.04, +63.62] |
| fr | ersatz,opus100,ud | 42.45 | 0.70 | +41.75 | [+40.15, +43.31] |
| hi | ersatz,opus100,ud | 70.82 | 0.00 | +70.82 | [+69.89, +71.76] |
| hy | opus100,ud | 47.23 | 0.03 | +47.20 | [+45.35, +49.04] |
| it | opus100,ud | 37.10 | 0.56 | +36.54 | [+33.60, +39.57] |
| ja | ersatz,opus100,ud | 57.48 | 0.00 | +57.48 | [+55.80, +59.10] |
| kk | ersatz,opus100,ud | 62.39 | 0.77 | +61.63 | [+60.02, +63.20] |
| mr | opus100,ud | 70.55 | 0.00 | +70.55 | [+63.71, +78.53] |
| my | opus100 | 47.94 | 0.00 | +47.94 | [+45.45, +50.35] |
| nl | opus100,ud | 49.65 | 0.51 | +49.13 | [+47.19, +51.08] |
| pl | ersatz,opus100,ud | 37.19 | 0.41 | +36.78 | [+35.56, +37.96] |
| ru | ersatz,opus100,ud | 37.84 | 2.77 | +35.07 | [+33.66, +36.58] |
| sk | opus100,ud | 43.65 | 0.95 | +42.70 | [+40.85, +44.58] |
| ur | opus100,ud | 66.57 | 0.00 | +66.57 | [+65.12, +68.03] |
| zh | ersatz,opus100,ud | 29.20 | 0.00 | +29.20 | [+27.53, +30.82] |
