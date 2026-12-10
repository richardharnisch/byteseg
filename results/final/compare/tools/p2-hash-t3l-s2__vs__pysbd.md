# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2 vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 23 languages compared. Computing time: 3.8s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 83.72 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 63.91 |
| difference A-B (points) | +19.81 |
| percentile 95% CI (points) | [+19.06, +20.79] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 54.18 | 5.86 | +48.31 | [+46.17, +50.36] |
| ar | ersatz,opus100,ud | 73.78 | 37.39 | +36.38 | [+33.43, +39.48] |
| bg | opus100,ud | 95.00 | 73.86 | +21.14 | [+17.58, +25.14] |
| da | opus100,ud | 91.20 | 71.26 | +19.94 | [+15.85, +24.43] |
| de | ersatz,opus100,ud | 85.20 | 80.57 | +4.63 | [+2.59, +6.80] |
| el | opus100,ud | 92.23 | 76.85 | +15.37 | [+12.94, +17.98] |
| en | ersatz,opus100,ud | 90.95 | 69.74 | +21.21 | [+18.56, +24.13] |
| es | ersatz,opus100,ud | 93.59 | 65.97 | +27.62 | [+24.61, +30.90] |
| fa | opus100,ud | 77.28 | 70.36 | +6.92 | [+5.63, +8.24] |
| fr | ersatz,opus100,ud | 92.45 | 79.67 | +12.79 | [+8.90, +17.43] |
| hi | ersatz,opus100,ud | 81.17 | 70.09 | +11.08 | [+9.93, +12.26] |
| hy | opus100,ud | 86.19 | 75.57 | +10.62 | [+9.52, +11.74] |
| it | opus100,ud | 90.41 | 72.48 | +17.93 | [+12.92, +23.70] |
| ja | ersatz,opus100,ud | 79.93 | 76.08 | +3.85 | [+2.69, +5.03] |
| kk | ersatz,opus100,ud | 87.39 | 65.28 | +22.11 | [+19.40, +25.12] |
| mr | opus100,ud | 91.40 | 73.26 | +18.14 | [+6.56, +34.25] |
| my | opus100 | 49.68 | 27.35 | +22.33 | [+19.99, +24.68] |
| nl | opus100,ud | 91.21 | 55.96 | +35.25 | [+31.91, +38.64] |
| pl | ersatz,opus100,ud | 90.98 | 49.39 | +41.59 | [+37.70, +45.80] |
| ru | ersatz,opus100,ud | 82.02 | 62.75 | +19.26 | [+15.68, +23.18] |
| sk | opus100,ud | 90.89 | 57.84 | +33.05 | [+29.51, +36.68] |
| ur | opus100,ud | 73.49 | 65.17 | +8.32 | [+6.94, +9.75] |
| zh | ersatz,opus100,ud | 84.89 | 87.09 | -2.20 | [-2.78, -1.62] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 48.41 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.69 |
| difference A-B (points) | +47.72 |
| percentile 95% CI (points) | [+47.23, +48.25] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 46.38 | 0.00 | +46.38 | [+44.57, +48.24] |
| ar | ersatz,opus100,ud | 39.82 | 2.09 | +37.73 | [+35.69, +39.78] |
| bg | opus100,ud | 47.94 | 0.17 | +47.78 | [+46.21, +49.30] |
| da | opus100,ud | 47.71 | 1.63 | +46.08 | [+43.86, +48.25] |
| de | ersatz,opus100,ud | 43.50 | 0.63 | +42.87 | [+41.51, +44.23] |
| el | opus100,ud | 48.82 | 3.41 | +45.41 | [+42.47, +48.18] |
| en | ersatz,opus100,ud | 43.56 | 0.46 | +43.09 | [+41.97, +44.21] |
| es | ersatz,opus100,ud | 39.24 | 0.37 | +38.88 | [+37.81, +39.97] |
| fa | opus100,ud | 62.83 | 0.48 | +62.35 | [+61.02, +63.70] |
| fr | ersatz,opus100,ud | 42.14 | 0.70 | +41.44 | [+39.74, +43.15] |
| hi | ersatz,opus100,ud | 71.06 | 0.00 | +71.06 | [+70.10, +72.02] |
| hy | opus100,ud | 46.24 | 0.03 | +46.21 | [+44.37, +48.11] |
| it | opus100,ud | 36.17 | 0.56 | +35.61 | [+32.75, +38.54] |
| ja | ersatz,opus100,ud | 57.94 | 0.00 | +57.94 | [+56.20, +59.62] |
| kk | ersatz,opus100,ud | 61.91 | 0.77 | +61.14 | [+59.43, +62.82] |
| mr | opus100,ud | 72.85 | 0.00 | +72.85 | [+65.48, +81.31] |
| my | opus100 | 46.34 | 0.00 | +46.34 | [+43.72, +48.87] |
| nl | opus100,ud | 48.84 | 0.51 | +48.32 | [+46.30, +50.37] |
| pl | ersatz,opus100,ud | 35.84 | 0.41 | +35.43 | [+34.28, +36.55] |
| ru | ersatz,opus100,ud | 38.26 | 2.77 | +35.49 | [+34.06, +36.96] |
| sk | opus100,ud | 41.92 | 0.95 | +40.97 | [+39.19, +42.81] |
| ur | opus100,ud | 65.58 | 0.00 | +65.58 | [+64.04, +67.11] |
| zh | ersatz,opus100,ud | 28.58 | 0.00 | +28.58 | [+26.92, +30.16] |
