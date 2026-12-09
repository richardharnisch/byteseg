# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs tool:blingfire:default:blingfire-0.1.8

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 85.38 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 77.18 |
| difference A-B (points) | +8.20 |
| percentile 95% CI (points) | [+7.91, +8.56] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.88 | 71.45 | -4.57 | [-5.03, -2.38] |
| de | opus100,ud | 89.92 | 79.52 | +10.40 | [+9.16, +11.69] |
| el | opus100,ud | 95.88 | 89.38 | +6.50 | [+5.34, +7.71] |
| en | opus100,ud | 92.81 | 91.66 | +1.14 | [+0.44, +1.82] |
| es | opus100,ud | 94.31 | 92.95 | +1.36 | [+0.67, +2.04] |
| fa | opus100,ud | 76.72 | 76.92 | -0.20 | [-0.87, +0.48] |
| fi | opus100,ud | 94.01 | 91.57 | +2.44 | [+1.58, +3.32] |
| fr | ud | 98.73 | 96.52 | +2.21 | [+1.51, +2.89] |
| he | opus100,ud | 92.61 | 91.73 | +0.88 | [+0.26, +1.54] |
| hi | ersatz,opus100,ud | 82.83 | 25.75 | +57.09 | [+56.09, +58.08] |
| it | opus100,ud | 93.78 | 87.47 | +6.31 | [+4.80, +7.89] |
| ja | ersatz,opus100,ud | 80.77 | 67.63 | +13.14 | [+12.19, +14.08] |
| ko | opus100,ud | 86.57 | 74.96 | +11.62 | [+10.57, +12.70] |
| pl | ersatz,opus100,ud | 93.69 | 92.03 | +1.67 | [+1.23, +2.12] |
| ru | ud | 63.59 | 43.87 | +19.72 | [+15.82, +23.84] |
| ta | ersatz,opus100,ud | 80.09 | 77.54 | +2.55 | [+1.14, +4.21] |
| th | opus100 | 48.72 | 26.37 | +22.34 | [+19.66, +25.17] |
| tr | opus100,ud | 94.92 | 93.23 | +1.69 | [+1.02, +2.38] |
| vi | opus100,ud | 94.43 | 92.16 | +2.27 | [+1.55, +3.03] |
| zh | opus100,ud | 86.32 | 80.93 | +5.40 | [+4.62, +6.20] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 40.63 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 1.27 |
| difference A-B (points) | +39.36 |
| percentile 95% CI (points) | [+38.85, +39.97] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.44 | 3.66 | +20.78 | [+18.25, +25.84] |
| de | opus100,ud | 46.71 | 0.06 | +46.66 | [+44.39, +48.89] |
| el | opus100,ud | 35.26 | 0.00 | +35.26 | [+32.29, +38.29] |
| en | opus100,ud | 35.15 | 0.00 | +35.15 | [+33.10, +37.18] |
| es | opus100,ud | 26.16 | 0.06 | +26.10 | [+24.30, +27.93] |
| fa | opus100,ud | 54.00 | 2.47 | +51.52 | [+49.82, +53.19] |
| fi | opus100,ud | 34.66 | 0.00 | +34.66 | [+32.58, +36.78] |
| fr | ud | 40.79 | 0.00 | +40.79 | [+37.87, +43.66] |
| he | opus100,ud | 32.83 | 1.83 | +31.00 | [+27.70, +34.16] |
| hi | ersatz,opus100,ud | 71.27 | 1.73 | +69.54 | [+68.46, +70.63] |
| it | opus100,ud | 26.08 | 0.00 | +26.08 | [+23.15, +28.95] |
| ja | ersatz,opus100,ud | 54.23 | 0.00 | +54.23 | [+52.47, +55.97] |
| ko | opus100,ud | 80.95 | 4.46 | +76.49 | [+75.19, +77.75] |
| pl | ersatz,opus100,ud | 26.79 | 0.00 | +26.79 | [+25.37, +28.20] |
| ru | ud | 25.75 | 0.00 | +25.75 | [+22.28, +29.32] |
| ta | ersatz,opus100,ud | 64.60 | 4.23 | +60.37 | [+57.91, +62.95] |
| th | opus100 | 38.95 | 6.86 | +32.09 | [+29.21, +34.99] |
| tr | opus100,ud | 47.87 | 0.00 | +47.87 | [+45.52, +50.22] |
| vi | opus100,ud | 24.37 | 0.00 | +24.37 | [+22.42, +26.27] |
| zh | opus100,ud | 21.77 | 0.00 | +21.77 | [+19.24, +24.26] |
