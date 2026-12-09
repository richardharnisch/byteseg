# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs tool:blingfire:default:blingfire-0.1.8

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 82.86 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 77.18 |
| difference A-B (points) | +5.67 |
| percentile 95% CI (points) | [+5.41, +5.97] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.51 | 71.45 | -3.95 | [-4.45, -2.56] |
| de | opus100,ud | 87.50 | 79.52 | +7.98 | [+6.78, +9.22] |
| el | opus100,ud | 93.96 | 89.38 | +4.58 | [+3.66, +5.52] |
| en | opus100,ud | 91.34 | 91.66 | -0.32 | [-1.01, +0.35] |
| es | opus100,ud | 93.94 | 92.95 | +0.99 | [+0.18, +1.75] |
| fa | opus100,ud | 74.85 | 76.92 | -2.07 | [-2.82, -1.32] |
| fi | opus100,ud | 93.74 | 91.57 | +2.17 | [+1.45, +2.93] |
| fr | ud | 98.42 | 96.52 | +1.90 | [+1.23, +2.59] |
| he | opus100,ud | 92.40 | 91.73 | +0.67 | [+0.25, +1.11] |
| hi | ersatz,opus100,ud | 82.08 | 25.75 | +56.33 | [+55.36, +57.32] |
| it | opus100,ud | 93.26 | 87.47 | +5.79 | [+4.40, +7.26] |
| ja | ersatz,opus100,ud | 77.70 | 67.63 | +10.06 | [+9.16, +10.96] |
| ko | opus100,ud | 83.12 | 74.96 | +8.16 | [+7.19, +9.16] |
| pl | ersatz,opus100,ud | 92.09 | 92.03 | +0.07 | [-0.33, +0.47] |
| ru | ud | 58.84 | 43.87 | +14.97 | [+11.51, +18.57] |
| ta | ersatz,opus100,ud | 79.88 | 77.54 | +2.35 | [+0.81, +4.03] |
| th | opus100 | 21.61 | 26.37 | -4.76 | [-6.81, -2.77] |
| tr | opus100,ud | 94.49 | 93.23 | +1.26 | [+0.59, +1.93] |
| vi | opus100,ud | 93.73 | 92.16 | +1.57 | [+0.94, +2.21] |
| zh | opus100,ud | 86.66 | 80.93 | +5.73 | [+5.07, +6.43] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 18.06 |
| macro F1 B (tool:blingfire:default:blingfire-0.1.8) | 1.27 |
| difference A-B (points) | +16.79 |
| percentile 95% CI (points) | [+16.42, +17.17] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 2.46 | 3.66 | -1.20 | [-2.09, -0.13] |
| de | opus100,ud | 7.74 | 0.06 | +7.69 | [+6.03, +9.39] |
| el | opus100,ud | 6.80 | 0.00 | +6.80 | [+4.46, +9.52] |
| en | opus100,ud | 2.95 | 0.00 | +2.95 | [+2.08, +3.92] |
| es | opus100,ud | 2.80 | 0.06 | +2.74 | [+2.01, +3.51] |
| fa | opus100,ud | 33.39 | 2.47 | +30.92 | [+29.02, +32.74] |
| fi | opus100,ud | 4.51 | 0.00 | +4.51 | [+3.43, +5.66] |
| fr | ud | 4.07 | 0.00 | +4.07 | [+2.64, +5.54] |
| he | opus100,ud | 3.33 | 1.83 | +1.50 | [+1.00, +2.04] |
| hi | ersatz,opus100,ud | 63.99 | 1.73 | +62.27 | [+61.18, +63.37] |
| it | opus100,ud | 3.50 | 0.00 | +3.50 | [+2.48, +4.62] |
| ja | ersatz,opus100,ud | 37.63 | 0.00 | +37.63 | [+35.72, +39.48] |
| ko | opus100,ud | 74.39 | 4.46 | +69.93 | [+68.55, +71.27] |
| pl | ersatz,opus100,ud | 2.71 | 0.00 | +2.71 | [+2.15, +3.27] |
| ru | ud | 7.18 | 0.00 | +7.18 | [+4.40, +10.32] |
| ta | ersatz,opus100,ud | 60.43 | 4.23 | +56.21 | [+52.87, +59.50] |
| th | opus100 | 4.12 | 6.86 | -2.74 | [-4.59, -0.93] |
| tr | opus100,ud | 29.43 | 0.00 | +29.43 | [+27.21, +31.65] |
| vi | opus100,ud | 8.20 | 0.00 | +8.20 | [+6.67, +9.75] |
| zh | opus100,ud | 1.50 | 0.00 | +1.50 | [+0.80, +2.32] |
