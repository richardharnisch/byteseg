# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs tool:syntok:default:syntok-1.4.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 85.33 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 69.93 |
| difference A-B (points) | +15.39 |
| percentile 95% CI (points) | [+15.07, +15.80] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 67.71 | -2.29 | [-3.40, +0.81] |
| de | opus100,ud | 90.13 | 83.32 | +6.81 | [+5.97, +7.67] |
| el | opus100,ud | 95.96 | 93.93 | +2.04 | [+1.04, +3.09] |
| en | opus100,ud | 92.64 | 90.84 | +1.80 | [+1.07, +2.58] |
| es | opus100,ud | 94.53 | 93.14 | +1.39 | [+0.69, +2.05] |
| fa | opus100,ud | 77.03 | 70.27 | +6.76 | [+5.70, +7.88] |
| fi | opus100,ud | 94.02 | 92.59 | +1.43 | [+0.58, +2.31] |
| fr | ud | 98.91 | 97.01 | +1.90 | [+1.21, +2.62] |
| he | opus100,ud | 92.51 | 91.34 | +1.17 | [+0.37, +2.06] |
| hi | ersatz,opus100,ud | 82.85 | 26.05 | +56.79 | [+55.79, +57.80] |
| it | opus100,ud | 93.56 | 87.93 | +5.63 | [+3.79, +7.71] |
| ja | ersatz,opus100,ud | 81.04 | 0.00 | +81.04 | [+80.24, +81.82] |
| ko | opus100,ud | 86.53 | 74.80 | +11.73 | [+10.66, +12.81] |
| pl | ersatz,opus100,ud | 93.92 | 92.27 | +1.65 | [+1.24, +2.09] |
| ru | ud | 65.83 | 46.64 | +19.19 | [+15.33, +23.35] |
| ta | ersatz,opus100,ud | 80.95 | 76.06 | +4.89 | [+2.47, +8.05] |
| th | opus100 | 44.80 | 27.10 | +17.70 | [+14.93, +20.47] |
| tr | opus100,ud | 95.32 | 95.06 | +0.26 | [-0.19, +0.72] |
| vi | opus100,ud | 94.40 | 92.47 | +1.93 | [+1.20, +2.66] |
| zh | opus100,ud | 86.17 | 0.09 | +86.08 | [+85.04, +87.10] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 38.43 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 1.15 |
| difference A-B (points) | +37.28 |
| percentile 95% CI (points) | [+36.75, +37.88] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.35 | 3.64 | +19.71 | [+17.08, +24.51] |
| de | opus100,ud | 44.49 | 0.17 | +44.32 | [+42.09, +46.44] |
| el | opus100,ud | 35.52 | 0.00 | +35.52 | [+32.86, +38.13] |
| en | opus100,ud | 30.74 | 0.00 | +30.74 | [+28.46, +33.02] |
| es | opus100,ud | 24.00 | 0.00 | +24.00 | [+22.26, +25.71] |
| fa | opus100,ud | 50.56 | 2.52 | +48.03 | [+46.35, +49.71] |
| fi | opus100,ud | 31.61 | 0.00 | +31.61 | [+29.44, +33.77] |
| fr | ud | 36.18 | 0.00 | +36.18 | [+32.75, +39.58] |
| he | opus100,ud | 33.84 | 1.73 | +32.11 | [+28.68, +35.48] |
| hi | ersatz,opus100,ud | 68.57 | 1.61 | +66.97 | [+65.92, +68.03] |
| it | opus100,ud | 23.41 | 0.11 | +23.30 | [+20.64, +26.04] |
| ja | ersatz,opus100,ud | 53.36 | 0.00 | +53.36 | [+51.59, +55.03] |
| ko | opus100,ud | 80.36 | 3.94 | +76.42 | [+75.08, +77.71] |
| pl | ersatz,opus100,ud | 23.64 | 0.02 | +23.61 | [+22.23, +24.97] |
| ru | ud | 27.78 | 0.00 | +27.78 | [+24.08, +31.52] |
| ta | ersatz,opus100,ud | 66.15 | 4.81 | +61.34 | [+58.87, +63.71] |
| th | opus100 | 34.08 | 4.18 | +29.90 | [+26.94, +32.79] |
| tr | opus100,ud | 42.49 | 0.16 | +42.33 | [+39.73, +44.94] |
| vi | opus100,ud | 20.43 | 0.06 | +20.37 | [+18.44, +22.31] |
| zh | opus100,ud | 18.01 | 0.00 | +18.01 | [+15.80, +20.20] |
