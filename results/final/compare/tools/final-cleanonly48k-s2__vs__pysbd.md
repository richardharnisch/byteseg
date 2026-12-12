# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 23 languages compared. Computing time: 3.7s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 86.07 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 63.91 |
| difference A-B (points) | +22.16 |
| percentile 95% CI (points) | [+21.42, +23.15] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 54.39 | 5.86 | +48.52 | [+46.42, +50.60] |
| ar | ersatz,opus100,ud | 77.94 | 37.39 | +40.54 | [+37.62, +43.58] |
| bg | opus100,ud | 96.38 | 73.86 | +22.52 | [+18.92, +26.56] |
| da | opus100,ud | 94.11 | 71.26 | +22.85 | [+19.00, +27.20] |
| de | ersatz,opus100,ud | 89.78 | 80.57 | +9.21 | [+7.38, +11.20] |
| el | opus100,ud | 94.65 | 76.85 | +17.80 | [+15.45, +20.34] |
| en | ersatz,opus100,ud | 94.33 | 69.74 | +24.58 | [+22.00, +27.49] |
| es | ersatz,opus100,ud | 95.77 | 65.97 | +29.80 | [+26.79, +33.04] |
| fa | opus100,ud | 78.32 | 70.36 | +7.96 | [+6.69, +9.30] |
| fr | ersatz,opus100,ud | 94.33 | 79.67 | +14.66 | [+10.87, +19.25] |
| hi | ersatz,opus100,ud | 83.10 | 70.09 | +13.00 | [+11.87, +14.15] |
| hy | opus100,ud | 89.95 | 75.57 | +14.38 | [+13.33, +15.50] |
| it | opus100,ud | 92.70 | 72.48 | +20.22 | [+15.27, +25.94] |
| ja | ersatz,opus100,ud | 81.99 | 76.08 | +5.92 | [+4.92, +6.94] |
| kk | ersatz,opus100,ud | 91.77 | 65.28 | +26.49 | [+23.81, +29.54] |
| mr | opus100,ud | 93.38 | 73.26 | +20.12 | [+8.08, +37.22] |
| my | opus100 | 44.22 | 27.35 | +16.87 | [+14.63, +19.20] |
| nl | opus100,ud | 93.55 | 55.96 | +37.59 | [+34.31, +40.91] |
| pl | ersatz,opus100,ud | 95.09 | 49.39 | +45.70 | [+41.82, +49.84] |
| ru | ersatz,opus100,ud | 87.65 | 62.75 | +24.90 | [+21.45, +28.65] |
| sk | opus100,ud | 94.14 | 57.84 | +36.30 | [+32.80, +39.90] |
| ur | opus100,ud | 74.54 | 65.17 | +9.37 | [+8.19, +10.58] |
| zh | ersatz,opus100,ud | 87.51 | 87.09 | +0.42 | [-0.18, +1.02] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 47.92 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.69 |
| difference A-B (points) | +47.23 |
| percentile 95% CI (points) | [+46.77, +47.75] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 47.25 | 0.00 | +47.25 | [+45.58, +48.94] |
| ar | ersatz,opus100,ud | 41.03 | 2.09 | +38.94 | [+37.08, +40.83] |
| bg | opus100,ud | 46.99 | 0.17 | +46.83 | [+45.48, +48.17] |
| da | opus100,ud | 46.60 | 1.63 | +44.98 | [+43.08, +46.91] |
| de | ersatz,opus100,ud | 41.49 | 0.63 | +40.86 | [+39.62, +42.13] |
| el | opus100,ud | 47.40 | 3.41 | +43.98 | [+41.12, +46.69] |
| en | ersatz,opus100,ud | 43.67 | 0.46 | +43.20 | [+42.20, +44.23] |
| es | ersatz,opus100,ud | 38.96 | 0.37 | +38.60 | [+37.63, +39.57] |
| fa | opus100,ud | 62.80 | 0.48 | +62.32 | [+61.00, +63.65] |
| fr | ersatz,opus100,ud | 40.84 | 0.70 | +40.14 | [+38.69, +41.64] |
| hi | ersatz,opus100,ud | 69.00 | 0.00 | +69.00 | [+68.08, +69.93] |
| hy | opus100,ud | 45.47 | 0.03 | +45.44 | [+43.79, +47.14] |
| it | opus100,ud | 36.24 | 0.56 | +35.68 | [+33.28, +38.26] |
| ja | ersatz,opus100,ud | 56.91 | 0.00 | +56.91 | [+55.23, +58.54] |
| kk | ersatz,opus100,ud | 61.13 | 0.77 | +60.36 | [+58.51, +62.16] |
| mr | opus100,ud | 72.36 | 0.00 | +72.36 | [+65.00, +81.18] |
| my | opus100 | 47.89 | 0.00 | +47.89 | [+45.29, +50.43] |
| nl | opus100,ud | 47.52 | 0.51 | +47.01 | [+45.21, +48.84] |
| pl | ersatz,opus100,ud | 36.25 | 0.41 | +35.84 | [+34.81, +36.89] |
| ru | ersatz,opus100,ud | 36.54 | 2.77 | +33.77 | [+32.40, +35.14] |
| sk | opus100,ud | 42.29 | 0.95 | +41.34 | [+39.80, +42.92] |
| ur | opus100,ud | 64.52 | 0.00 | +64.52 | [+63.06, +66.03] |
| zh | ersatz,opus100,ud | 29.10 | 0.00 | +29.10 | [+27.48, +30.68] |
