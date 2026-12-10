# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1 vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 23 languages compared. Computing time: 5.3s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 82.98 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 63.91 |
| difference A-B (points) | +19.08 |
| percentile 95% CI (points) | [+18.31, +20.08] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 50.16 | 5.86 | +44.30 | [+42.15, +46.36] |
| ar | ersatz,opus100,ud | 72.80 | 37.39 | +35.41 | [+32.51, +38.41] |
| bg | opus100,ud | 94.46 | 73.86 | +20.60 | [+17.05, +24.58] |
| da | opus100,ud | 89.90 | 71.26 | +18.64 | [+14.59, +23.18] |
| de | ersatz,opus100,ud | 84.65 | 80.57 | +4.08 | [+2.00, +6.26] |
| el | opus100,ud | 91.79 | 76.85 | +14.93 | [+12.49, +17.61] |
| en | ersatz,opus100,ud | 90.65 | 69.74 | +20.91 | [+18.25, +23.85] |
| es | ersatz,opus100,ud | 93.31 | 65.97 | +27.34 | [+24.34, +30.62] |
| fa | opus100,ud | 76.97 | 70.36 | +6.61 | [+5.26, +8.04] |
| fr | ersatz,opus100,ud | 91.81 | 79.67 | +12.14 | [+8.30, +16.79] |
| hi | ersatz,opus100,ud | 80.56 | 70.09 | +10.47 | [+9.33, +11.67] |
| hy | opus100,ud | 86.24 | 75.57 | +10.67 | [+9.75, +11.62] |
| it | opus100,ud | 89.67 | 72.48 | +17.19 | [+12.07, +23.05] |
| ja | ersatz,opus100,ud | 78.82 | 76.08 | +2.74 | [+1.44, +4.09] |
| kk | ersatz,opus100,ud | 87.25 | 65.28 | +21.97 | [+19.32, +24.99] |
| mr | opus100,ud | 90.74 | 73.26 | +17.48 | [+5.36, +34.79] |
| my | opus100 | 49.71 | 27.35 | +22.36 | [+19.92, +24.84] |
| nl | opus100,ud | 91.19 | 55.96 | +35.23 | [+31.82, +38.67] |
| pl | ersatz,opus100,ud | 90.36 | 49.39 | +40.98 | [+37.05, +45.19] |
| ru | ersatz,opus100,ud | 80.12 | 62.75 | +17.37 | [+13.87, +21.18] |
| sk | opus100,ud | 90.91 | 57.84 | +33.07 | [+29.51, +36.72] |
| ur | opus100,ud | 73.11 | 65.17 | +7.94 | [+6.48, +9.44] |
| zh | ersatz,opus100,ud | 83.45 | 87.09 | -3.63 | [-4.30, -2.98] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 48.19 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.69 |
| difference A-B (points) | +47.50 |
| percentile 95% CI (points) | [+47.03, +48.04] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 48.12 | 0.00 | +48.12 | [+46.35, +49.89] |
| ar | ersatz,opus100,ud | 41.77 | 2.09 | +39.67 | [+37.78, +41.60] |
| bg | opus100,ud | 48.00 | 0.17 | +47.83 | [+46.46, +49.17] |
| da | opus100,ud | 47.39 | 1.63 | +45.77 | [+43.58, +47.98] |
| de | ersatz,opus100,ud | 41.33 | 0.63 | +40.70 | [+39.50, +41.93] |
| el | opus100,ud | 47.55 | 3.41 | +44.14 | [+41.10, +46.89] |
| en | ersatz,opus100,ud | 43.63 | 0.46 | +43.16 | [+42.08, +44.28] |
| es | ersatz,opus100,ud | 39.74 | 0.37 | +39.38 | [+38.37, +40.34] |
| fa | opus100,ud | 62.12 | 0.48 | +61.64 | [+60.41, +62.87] |
| fr | ersatz,opus100,ud | 40.87 | 0.70 | +40.17 | [+38.63, +41.73] |
| hi | ersatz,opus100,ud | 70.61 | 0.00 | +70.61 | [+69.70, +71.54] |
| hy | opus100,ud | 46.69 | 0.03 | +46.65 | [+44.85, +48.45] |
| it | opus100,ud | 36.39 | 0.56 | +35.84 | [+33.38, +38.53] |
| ja | ersatz,opus100,ud | 57.10 | 0.00 | +57.10 | [+55.40, +58.74] |
| kk | ersatz,opus100,ud | 60.48 | 0.77 | +59.71 | [+57.91, +61.46] |
| mr | opus100,ud | 71.67 | 0.00 | +71.67 | [+64.45, +80.91] |
| my | opus100 | 47.74 | 0.00 | +47.74 | [+45.24, +50.20] |
| nl | opus100,ud | 48.19 | 0.51 | +47.68 | [+45.96, +49.40] |
| pl | ersatz,opus100,ud | 37.21 | 0.41 | +36.80 | [+35.72, +37.92] |
| ru | ersatz,opus100,ud | 37.16 | 2.77 | +34.40 | [+32.97, +35.85] |
| sk | opus100,ud | 42.78 | 0.95 | +41.82 | [+40.08, +43.65] |
| ur | opus100,ud | 64.83 | 0.00 | +64.83 | [+63.33, +66.36] |
| zh | ersatz,opus100,ud | 27.06 | 0.00 | +27.06 | [+25.44, +28.61] |
