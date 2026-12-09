# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 13 languages compared. Computing time: 4.0s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 85.86 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 66.44 |
| difference A-B (points) | +19.43 |
| percentile 95% CI (points) | [+18.49, +20.53] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.88 | 38.88 | +28.01 | [+25.12, +32.13] |
| de | opus100,ud | 89.92 | 56.59 | +33.33 | [+28.24, +39.06] |
| el | opus100,ud | 95.88 | 78.98 | +16.90 | [+14.19, +20.00] |
| en | opus100,ud | 92.81 | 66.67 | +26.14 | [+22.78, +29.60] |
| es | opus100,ud | 94.31 | 87.57 | +6.74 | [+5.13, +8.48] |
| fa | opus100,ud | 76.72 | 71.56 | +5.16 | [+3.93, +6.46] |
| fr | ud | 98.73 | 71.68 | +27.04 | [+21.34, +33.25] |
| hi | ersatz,opus100,ud | 82.83 | 68.46 | +14.38 | [+13.44, +15.31] |
| it | opus100,ud | 93.78 | 73.09 | +20.69 | [+16.87, +25.02] |
| ja | ersatz,opus100,ud | 80.77 | 76.97 | +3.80 | [+2.87, +4.71] |
| pl | ersatz,opus100,ud | 93.69 | 54.77 | +38.92 | [+35.93, +42.13] |
| ru | ud | 63.59 | 34.17 | +29.42 | [+23.35, +36.06] |
| zh | opus100,ud | 86.32 | 84.27 | +2.06 | [+1.34, +2.80] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 37.57 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.77 |
| difference A-B (points) | +36.80 |
| percentile 95% CI (points) | [+36.17, +37.58] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.44 | 2.51 | +21.92 | [+19.49, +26.95] |
| de | opus100,ud | 46.71 | 0.14 | +46.57 | [+44.30, +48.78] |
| el | opus100,ud | 35.26 | 1.53 | +33.73 | [+30.66, +36.83] |
| en | opus100,ud | 35.15 | 0.33 | +34.82 | [+32.73, +36.89] |
| es | opus100,ud | 26.16 | 0.57 | +25.59 | [+23.78, +27.41] |
| fa | opus100,ud | 54.00 | 0.44 | +53.56 | [+51.92, +55.17] |
| fr | ud | 40.79 | 0.89 | +39.90 | [+37.00, +42.78] |
| hi | ersatz,opus100,ud | 71.27 | 0.00 | +71.27 | [+70.27, +72.27] |
| it | opus100,ud | 26.08 | 0.79 | +25.29 | [+22.40, +28.13] |
| ja | ersatz,opus100,ud | 54.23 | 0.00 | +54.23 | [+52.47, +55.97] |
| pl | ersatz,opus100,ud | 26.79 | 0.93 | +25.86 | [+24.42, +27.28] |
| ru | ud | 25.75 | 1.84 | +23.91 | [+20.40, +27.53] |
| zh | opus100,ud | 21.77 | 0.00 | +21.77 | [+19.24, +24.26] |
