# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 23 languages compared. Computing time: 3.7s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 86.07 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 63.91 |
| difference A-B (points) | +22.16 |
| percentile 95% CI (points) | [+21.39, +23.17] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 52.34 | 5.86 | +46.47 | [+44.40, +48.51] |
| ar | ersatz,opus100,ud | 77.99 | 37.39 | +40.60 | [+37.74, +43.62] |
| bg | opus100,ud | 96.47 | 73.86 | +22.62 | [+19.03, +26.67] |
| da | opus100,ud | 94.03 | 71.26 | +22.77 | [+18.84, +27.12] |
| de | ersatz,opus100,ud | 89.66 | 80.57 | +9.08 | [+7.31, +11.02] |
| el | opus100,ud | 94.49 | 76.85 | +17.64 | [+15.20, +20.27] |
| en | ersatz,opus100,ud | 94.41 | 69.74 | +24.67 | [+22.04, +27.56] |
| es | ersatz,opus100,ud | 95.77 | 65.97 | +29.80 | [+26.80, +33.05] |
| fa | opus100,ud | 78.16 | 70.36 | +7.80 | [+6.56, +9.12] |
| fr | ersatz,opus100,ud | 94.64 | 79.67 | +14.98 | [+11.21, +19.51] |
| hi | ersatz,opus100,ud | 85.33 | 70.09 | +15.24 | [+14.13, +16.34] |
| hy | opus100,ud | 90.32 | 75.57 | +14.74 | [+13.73, +15.82] |
| it | opus100,ud | 92.76 | 72.48 | +20.28 | [+15.30, +26.04] |
| ja | ersatz,opus100,ud | 81.98 | 76.08 | +5.91 | [+4.92, +6.93] |
| kk | ersatz,opus100,ud | 92.24 | 65.28 | +26.96 | [+24.26, +30.05] |
| mr | opus100,ud | 93.08 | 73.26 | +19.82 | [+7.41, +37.23] |
| my | opus100 | 44.31 | 27.35 | +16.95 | [+14.60, +19.35] |
| nl | opus100,ud | 92.81 | 55.96 | +36.85 | [+33.56, +40.14] |
| pl | ersatz,opus100,ud | 95.07 | 49.39 | +45.68 | [+41.82, +49.82] |
| ru | ersatz,opus100,ud | 87.40 | 62.75 | +24.64 | [+21.18, +28.42] |
| sk | opus100,ud | 94.34 | 57.84 | +36.50 | [+33.01, +40.09] |
| ur | opus100,ud | 75.26 | 65.17 | +10.09 | [+8.94, +11.28] |
| zh | ersatz,opus100,ud | 86.71 | 87.09 | -0.38 | [-1.03, +0.25] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 47.60 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.69 |
| difference A-B (points) | +46.91 |
| percentile 95% CI (points) | [+46.43, +47.46] |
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
| hy | opus100,ud | 33.10 | 0.03 | +33.07 | [+31.23, +34.94] |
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
