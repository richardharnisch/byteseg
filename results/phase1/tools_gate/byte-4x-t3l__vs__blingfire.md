# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs tool:blingfire:default:blingfire-0.1.8

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 5.0s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 82.74 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 77.18 |
| difference A-B (points) | +5.56 |
| percentile 95% CI (points) | [+5.30, +5.85] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.65 | 71.45 | -3.81 | [-4.23, -2.35] |
| de | opus100,ud | 87.14 | 79.52 | +7.62 | [+6.40, +8.90] |
| el | opus100,ud | 93.18 | 89.38 | +3.80 | [+2.80, +4.79] |
| en | opus100,ud | 91.03 | 91.66 | -0.63 | [-1.30, +0.01] |
| es | opus100,ud | 93.79 | 92.95 | +0.85 | [+0.12, +1.57] |
| fa | opus100,ud | 74.09 | 76.92 | -2.83 | [-3.69, -1.99] |
| fi | opus100,ud | 93.61 | 91.57 | +2.04 | [+1.37, +2.75] |
| fr | ud | 98.53 | 96.52 | +2.01 | [+1.42, +2.62] |
| he | opus100,ud | 91.63 | 91.73 | -0.10 | [-0.80, +0.49] |
| hi | ersatz,opus100,ud | 81.61 | 25.75 | +55.86 | [+54.87, +56.86] |
| it | opus100,ud | 92.27 | 87.47 | +4.80 | [+3.53, +6.12] |
| ja | ersatz,opus100,ud | 77.83 | 67.63 | +10.20 | [+9.26, +11.12] |
| ko | opus100,ud | 83.05 | 74.96 | +8.09 | [+7.14, +9.07] |
| pl | ersatz,opus100,ud | 92.27 | 92.03 | +0.25 | [-0.13, +0.63] |
| ru | ud | 58.60 | 43.87 | +14.73 | [+11.41, +18.22] |
| ta | ersatz,opus100,ud | 79.98 | 77.54 | +2.44 | [+0.90, +4.13] |
| th | opus100 | 23.97 | 26.37 | -2.41 | [-4.22, -0.61] |
| tr | opus100,ud | 94.34 | 93.23 | +1.11 | [+0.48, +1.76] |
| vi | opus100,ud | 93.58 | 92.16 | +1.42 | [+0.73, +2.09] |
| zh | opus100,ud | 86.62 | 80.93 | +5.69 | [+5.00, +6.44] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 18.47 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 1.27 |
| difference A-B (points) | +17.20 |
| percentile 95% CI (points) | [+16.85, +17.56] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.07 | 3.66 | -0.59 | [-1.27, +0.35] |
| de | opus100,ud | 6.81 | 0.06 | +6.75 | [+5.20, +8.36] |
| el | opus100,ud | 7.07 | 0.00 | +7.07 | [+5.04, +9.31] |
| en | opus100,ud | 2.75 | 0.00 | +2.75 | [+1.97, +3.61] |
| es | opus100,ud | 3.84 | 0.06 | +3.79 | [+2.96, +4.66] |
| fa | opus100,ud | 39.31 | 2.47 | +36.84 | [+35.07, +38.58] |
| fi | opus100,ud | 4.16 | 0.00 | +4.16 | [+3.17, +5.22] |
| fr | ud | 2.36 | 0.00 | +2.36 | [+1.32, +3.53] |
| he | opus100,ud | 3.08 | 1.83 | +1.25 | [+0.80, +1.74] |
| hi | ersatz,opus100,ud | 64.68 | 1.73 | +62.95 | [+61.85, +64.06] |
| it | opus100,ud | 4.05 | 0.00 | +4.05 | [+2.92, +5.38] |
| ja | ersatz,opus100,ud | 40.98 | 0.00 | +40.98 | [+39.21, +42.74] |
| ko | opus100,ud | 73.33 | 4.46 | +68.87 | [+67.47, +70.20] |
| pl | ersatz,opus100,ud | 3.54 | 0.00 | +3.54 | [+2.92, +4.19] |
| ru | ud | 6.95 | 0.00 | +6.95 | [+4.01, +10.15] |
| ta | ersatz,opus100,ud | 61.28 | 4.23 | +57.05 | [+54.25, +59.93] |
| th | opus100 | 3.89 | 6.86 | -2.98 | [-4.98, -1.06] |
| tr | opus100,ud | 27.35 | 0.00 | +27.35 | [+25.28, +29.52] |
| vi | opus100,ud | 9.45 | 0.00 | +9.45 | [+7.89, +11.03] |
| zh | opus100,ud | 1.36 | 0.00 | +1.36 | [+0.79, +2.04] |
