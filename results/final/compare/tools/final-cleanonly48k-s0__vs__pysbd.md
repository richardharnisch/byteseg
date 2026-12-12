# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 23 languages compared. Computing time: 3.7s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 86.33 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 63.91 |
| difference A-B (points) | +22.42 |
| percentile 95% CI (points) | [+21.66, +23.41] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 52.61 | 5.86 | +46.75 | [+44.65, +48.77] |
| ar | ersatz,opus100,ud | 77.94 | 37.39 | +40.54 | [+37.62, +43.55] |
| bg | opus100,ud | 96.53 | 73.86 | +22.68 | [+19.08, +26.75] |
| da | opus100,ud | 94.31 | 71.26 | +23.06 | [+19.26, +27.35] |
| de | ersatz,opus100,ud | 89.60 | 80.57 | +9.03 | [+7.13, +11.06] |
| el | opus100,ud | 94.80 | 76.85 | +17.95 | [+15.57, +20.58] |
| en | ersatz,opus100,ud | 94.43 | 69.74 | +24.69 | [+22.10, +27.56] |
| es | ersatz,opus100,ud | 95.82 | 65.97 | +29.84 | [+26.84, +33.09] |
| fa | opus100,ud | 77.84 | 70.36 | +7.48 | [+6.29, +8.79] |
| fr | ersatz,opus100,ud | 94.42 | 79.67 | +14.76 | [+11.02, +19.29] |
| hi | ersatz,opus100,ud | 85.03 | 70.09 | +14.94 | [+13.84, +16.05] |
| hy | opus100,ud | 90.93 | 75.57 | +15.36 | [+14.18, +16.64] |
| it | opus100,ud | 92.59 | 72.48 | +20.12 | [+15.10, +25.92] |
| ja | ersatz,opus100,ud | 81.88 | 76.08 | +5.81 | [+4.87, +6.81] |
| kk | ersatz,opus100,ud | 92.85 | 65.28 | +27.57 | [+24.87, +30.69] |
| mr | opus100,ud | 94.49 | 73.26 | +21.23 | [+9.10, +38.29] |
| my | opus100 | 46.91 | 27.35 | +19.56 | [+17.12, +22.11] |
| nl | opus100,ud | 93.09 | 55.96 | +37.13 | [+33.74, +40.47] |
| pl | ersatz,opus100,ud | 94.90 | 49.39 | +45.51 | [+41.64, +49.65] |
| ru | ersatz,opus100,ud | 87.56 | 62.75 | +24.81 | [+21.32, +28.62] |
| sk | opus100,ud | 94.14 | 57.84 | +36.30 | [+32.85, +39.85] |
| ur | opus100,ud | 75.33 | 65.17 | +10.17 | [+8.94, +11.42] |
| zh | ersatz,opus100,ud | 87.56 | 87.09 | +0.47 | [-0.08, +1.02] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 47.55 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.69 |
| difference A-B (points) | +46.86 |
| percentile 95% CI (points) | [+46.41, +47.35] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| am | opus100 | 46.91 | 0.00 | +46.91 | [+45.08, +48.76] |
| ar | ersatz,opus100,ud | 40.49 | 2.09 | +38.40 | [+36.57, +40.25] |
| bg | opus100,ud | 48.70 | 0.17 | +48.54 | [+47.25, +49.79] |
| da | opus100,ud | 46.58 | 1.63 | +44.95 | [+42.74, +47.13] |
| de | ersatz,opus100,ud | 41.30 | 0.63 | +40.66 | [+39.43, +41.93] |
| el | opus100,ud | 46.73 | 3.41 | +43.32 | [+40.36, +46.06] |
| en | ersatz,opus100,ud | 43.85 | 0.46 | +43.38 | [+42.40, +44.37] |
| es | ersatz,opus100,ud | 40.44 | 0.37 | +40.08 | [+39.16, +41.03] |
| fa | opus100,ud | 62.47 | 0.48 | +61.98 | [+60.72, +63.28] |
| fr | ersatz,opus100,ud | 41.64 | 0.70 | +40.94 | [+39.41, +42.49] |
| hi | ersatz,opus100,ud | 68.30 | 0.00 | +68.30 | [+67.41, +69.22] |
| hy | opus100,ud | 33.03 | 0.03 | +33.00 | [+31.30, +34.74] |
| it | opus100,ud | 36.38 | 0.56 | +35.83 | [+33.31, +38.52] |
| ja | ersatz,opus100,ud | 56.10 | 0.00 | +56.10 | [+54.45, +57.70] |
| kk | ersatz,opus100,ud | 61.73 | 0.77 | +60.96 | [+59.27, +62.64] |
| mr | opus100,ud | 70.55 | 0.00 | +70.55 | [+63.70, +77.81] |
| my | opus100 | 49.44 | 0.00 | +49.44 | [+46.88, +51.87] |
| nl | opus100,ud | 48.33 | 0.51 | +47.82 | [+46.04, +49.65] |
| pl | ersatz,opus100,ud | 36.76 | 0.41 | +36.36 | [+35.26, +37.41] |
| ru | ersatz,opus100,ud | 36.16 | 2.77 | +33.40 | [+32.04, +34.79] |
| sk | opus100,ud | 43.88 | 0.95 | +42.93 | [+41.33, +44.63] |
| ur | opus100,ud | 64.53 | 0.00 | +64.53 | [+63.00, +66.12] |
| zh | ersatz,opus100,ud | 29.39 | 0.00 | +29.39 | [+27.86, +30.93] |
