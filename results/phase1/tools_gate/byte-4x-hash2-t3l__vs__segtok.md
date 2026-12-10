# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs tool:segtok:default:segtok-1.5.11

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.6s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 85.33 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 67.71 |
| difference A-B (points) | +17.61 |
| percentile 95% CI (points) | [+17.25, +18.05] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 66.85 | -1.43 | [-2.68, +1.83] |
| de | opus100,ud | 90.13 | 84.59 | +5.54 | [+4.79, +6.31] |
| el | opus100,ud | 95.96 | 88.71 | +7.25 | [+6.01, +8.49] |
| en | opus100,ud | 92.64 | 90.81 | +1.82 | [+1.11, +2.60] |
| es | opus100,ud | 94.53 | 93.41 | +1.12 | [+0.45, +1.72] |
| fa | opus100,ud | 77.03 | 67.77 | +9.26 | [+8.09, +10.49] |
| fi | opus100,ud | 94.02 | 92.96 | +1.06 | [+0.32, +1.84] |
| fr | ud | 98.91 | 95.78 | +3.13 | [+2.34, +3.96] |
| he | opus100,ud | 92.51 | 91.60 | +0.91 | [+0.29, +1.54] |
| hi | ersatz,opus100,ud | 82.85 | 25.74 | +57.11 | [+56.11, +58.09] |
| it | opus100,ud | 93.56 | 90.40 | +3.16 | [+2.25, +4.15] |
| ja | ersatz,opus100,ud | 81.04 | 0.00 | +81.04 | [+80.24, +81.82] |
| ko | opus100,ud | 86.53 | 75.94 | +10.59 | [+9.53, +11.68] |
| pl | ersatz,opus100,ud | 93.92 | 91.39 | +2.53 | [+2.08, +2.99] |
| ru | ud | 65.83 | 51.15 | +14.68 | [+10.75, +19.05] |
| ta | ersatz,opus100,ud | 80.95 | 76.30 | +4.65 | [+1.43, +9.14] |
| th | opus100 | 44.80 | 25.84 | +18.96 | [+16.11, +21.82] |
| tr | opus100,ud | 95.32 | 95.11 | +0.21 | [-0.33, +0.77] |
| vi | opus100,ud | 94.40 | 49.95 | +44.46 | [+43.06, +45.86] |
| zh | opus100,ud | 86.17 | 0.00 | +86.17 | [+85.16, +87.16] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 38.43 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 3.74 |
| difference A-B (points) | +34.69 |
| percentile 95% CI (points) | [+34.14, +35.32] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.35 | 3.77 | +19.58 | [+16.93, +24.37] |
| de | opus100,ud | 44.49 | 2.43 | +42.06 | [+39.67, +44.35] |
| el | opus100,ud | 35.52 | 4.13 | +31.39 | [+28.69, +34.11] |
| en | opus100,ud | 30.74 | 2.45 | +28.30 | [+25.87, +30.68] |
| es | opus100,ud | 24.00 | 3.38 | +20.62 | [+18.72, +22.51] |
| fa | opus100,ud | 50.56 | 2.72 | +47.84 | [+46.13, +49.52] |
| fi | opus100,ud | 31.61 | 2.54 | +29.07 | [+26.81, +31.32] |
| fr | ud | 36.18 | 1.19 | +34.99 | [+31.63, +38.32] |
| he | opus100,ud | 33.84 | 1.93 | +31.91 | [+28.47, +35.27] |
| hi | ersatz,opus100,ud | 68.57 | 1.78 | +66.79 | [+65.72, +67.87] |
| it | opus100,ud | 23.41 | 3.25 | +20.16 | [+17.39, +23.00] |
| ja | ersatz,opus100,ud | 53.36 | 0.00 | +53.36 | [+51.59, +55.03] |
| ko | opus100,ud | 80.36 | 4.59 | +75.77 | [+74.38, +77.10] |
| pl | ersatz,opus100,ud | 23.64 | 3.83 | +19.81 | [+18.31, +21.29] |
| ru | ud | 27.78 | 5.84 | +21.95 | [+18.21, +25.77] |
| ta | ersatz,opus100,ud | 66.15 | 5.22 | +60.93 | [+58.44, +63.27] |
| th | opus100 | 34.08 | 6.97 | +27.12 | [+23.86, +30.26] |
| tr | opus100,ud | 42.49 | 8.66 | +33.83 | [+30.32, +37.31] |
| vi | opus100,ud | 20.43 | 10.05 | +10.38 | [+8.28, +12.56] |
| zh | opus100,ud | 18.01 | 0.00 | +18.01 | [+15.80, +20.20] |
