# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs tool:blingfire:default:blingfire-0.1.8

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 85.33 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 77.18 |
| difference A-B (points) | +8.14 |
| percentile 95% CI (points) | [+7.84, +8.51] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.42 | 71.45 | -6.04 | [-6.58, -4.16] |
| de | opus100,ud | 90.13 | 79.52 | +10.61 | [+9.38, +11.91] |
| el | opus100,ud | 95.96 | 89.38 | +6.59 | [+5.42, +7.80] |
| en | opus100,ud | 92.64 | 91.66 | +0.97 | [+0.37, +1.57] |
| es | opus100,ud | 94.53 | 92.95 | +1.58 | [+0.88, +2.24] |
| fa | opus100,ud | 77.03 | 76.92 | +0.10 | [-0.55, +0.74] |
| fi | opus100,ud | 94.02 | 91.57 | +2.45 | [+1.58, +3.35] |
| fr | ud | 98.91 | 96.52 | +2.39 | [+1.72, +3.07] |
| he | opus100,ud | 92.51 | 91.73 | +0.78 | [+0.16, +1.42] |
| hi | ersatz,opus100,ud | 82.85 | 25.75 | +57.10 | [+56.10, +58.09] |
| it | opus100,ud | 93.56 | 87.47 | +6.09 | [+4.65, +7.65] |
| ja | ersatz,opus100,ud | 81.04 | 67.63 | +13.41 | [+12.49, +14.31] |
| ko | opus100,ud | 86.53 | 74.96 | +11.57 | [+10.53, +12.62] |
| pl | ersatz,opus100,ud | 93.92 | 92.03 | +1.89 | [+1.47, +2.35] |
| ru | ud | 65.83 | 43.87 | +21.96 | [+17.98, +26.21] |
| ta | ersatz,opus100,ud | 80.95 | 77.54 | +3.42 | [+1.40, +5.95] |
| th | opus100 | 44.80 | 26.37 | +18.42 | [+15.62, +21.23] |
| tr | opus100,ud | 95.32 | 93.23 | +2.10 | [+1.46, +2.75] |
| vi | opus100,ud | 94.40 | 92.16 | +2.24 | [+1.58, +2.92] |
| zh | opus100,ud | 86.17 | 80.93 | +5.25 | [+4.51, +6.00] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 38.43 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 1.27 |
| difference A-B (points) | +37.16 |
| percentile 95% CI (points) | [+36.63, +37.77] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 23.35 | 3.66 | +19.69 | [+17.04, +24.48] |
| de | opus100,ud | 44.49 | 0.06 | +44.43 | [+42.20, +46.59] |
| el | opus100,ud | 35.52 | 0.00 | +35.52 | [+32.86, +38.13] |
| en | opus100,ud | 30.74 | 0.00 | +30.74 | [+28.46, +33.02] |
| es | opus100,ud | 24.00 | 0.06 | +23.94 | [+22.19, +25.66] |
| fa | opus100,ud | 50.56 | 2.47 | +48.09 | [+46.38, +49.73] |
| fi | opus100,ud | 31.61 | 0.00 | +31.61 | [+29.44, +33.77] |
| fr | ud | 36.18 | 0.00 | +36.18 | [+32.75, +39.58] |
| he | opus100,ud | 33.84 | 1.83 | +32.01 | [+28.58, +35.36] |
| hi | ersatz,opus100,ud | 68.57 | 1.73 | +66.85 | [+65.78, +67.92] |
| it | opus100,ud | 23.41 | 0.00 | +23.41 | [+20.77, +26.16] |
| ja | ersatz,opus100,ud | 53.36 | 0.00 | +53.36 | [+51.59, +55.03] |
| ko | opus100,ud | 80.36 | 4.46 | +75.90 | [+74.52, +77.21] |
| pl | ersatz,opus100,ud | 23.64 | 0.00 | +23.64 | [+22.25, +24.99] |
| ru | ud | 27.78 | 0.00 | +27.78 | [+24.08, +31.52] |
| ta | ersatz,opus100,ud | 66.15 | 4.23 | +61.92 | [+59.47, +64.29] |
| th | opus100 | 34.08 | 6.86 | +27.22 | [+23.97, +30.40] |
| tr | opus100,ud | 42.49 | 0.00 | +42.49 | [+39.93, +45.07] |
| vi | opus100,ud | 20.43 | 0.00 | +20.43 | [+18.50, +22.38] |
| zh | opus100,ud | 18.01 | 0.00 | +18.01 | [+15.80, +20.20] |
