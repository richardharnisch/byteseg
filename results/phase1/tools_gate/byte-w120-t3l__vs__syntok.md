# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs tool:syntok:default:syntok-1.4.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 3.6s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 82.86 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 69.93 |
| difference A-B (points) | +12.93 |
| percentile 95% CI (points) | [+12.65, +13.25] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.51 | 67.71 | -0.20 | [-0.77, +1.60] |
| de | opus100,ud | 87.50 | 83.32 | +4.18 | [+3.35, +5.02] |
| el | opus100,ud | 93.96 | 93.93 | +0.03 | [-0.67, +0.77] |
| en | opus100,ud | 91.34 | 90.84 | +0.50 | [-0.30, +1.28] |
| es | opus100,ud | 93.94 | 93.14 | +0.80 | [+0.03, +1.47] |
| fa | opus100,ud | 74.85 | 70.27 | +4.58 | [+3.61, +5.57] |
| fi | opus100,ud | 93.74 | 92.59 | +1.15 | [+0.50, +1.85] |
| fr | ud | 98.42 | 97.01 | +1.41 | [+0.61, +2.22] |
| he | opus100,ud | 92.40 | 91.34 | +1.06 | [+0.48, +1.71] |
| hi | ersatz,opus100,ud | 82.08 | 26.05 | +56.02 | [+55.04, +57.03] |
| it | opus100,ud | 93.26 | 87.93 | +5.33 | [+3.54, +7.36] |
| ja | ersatz,opus100,ud | 77.70 | 0.00 | +77.70 | [+76.80, +78.59] |
| ko | opus100,ud | 83.12 | 74.80 | +8.32 | [+7.39, +9.27] |
| pl | ersatz,opus100,ud | 92.09 | 92.27 | -0.18 | [-0.55, +0.21] |
| ru | ud | 58.84 | 46.64 | +12.20 | [+8.96, +15.72] |
| ta | ersatz,opus100,ud | 79.88 | 76.06 | +3.82 | [+1.87, +6.06] |
| th | opus100 | 21.61 | 27.10 | -5.49 | [-7.53, -3.47] |
| tr | opus100,ud | 94.49 | 95.06 | -0.57 | [-1.15, -0.00] |
| vi | opus100,ud | 93.73 | 92.47 | +1.26 | [+0.57, +1.97] |
| zh | opus100,ud | 86.66 | 0.09 | +86.56 | [+85.54, +87.58] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 18.06 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 1.15 |
| difference A-B (points) | +16.91 |
| percentile 95% CI (points) | [+16.54, +17.29] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 2.46 | 3.64 | -1.18 | [-2.08, -0.09] |
| de | opus100,ud | 7.74 | 0.17 | +7.57 | [+5.91, +9.29] |
| el | opus100,ud | 6.80 | 0.00 | +6.80 | [+4.46, +9.52] |
| en | opus100,ud | 2.95 | 0.00 | +2.95 | [+2.08, +3.92] |
| es | opus100,ud | 2.80 | 0.00 | +2.80 | [+2.06, +3.57] |
| fa | opus100,ud | 33.39 | 2.52 | +30.87 | [+28.97, +32.66] |
| fi | opus100,ud | 4.51 | 0.00 | +4.51 | [+3.43, +5.66] |
| fr | ud | 4.07 | 0.00 | +4.07 | [+2.64, +5.54] |
| he | opus100,ud | 3.33 | 1.73 | +1.60 | [+1.07, +2.18] |
| hi | ersatz,opus100,ud | 63.99 | 1.61 | +62.38 | [+61.30, +63.48] |
| it | opus100,ud | 3.50 | 0.11 | +3.38 | [+2.37, +4.49] |
| ja | ersatz,opus100,ud | 37.63 | 0.00 | +37.63 | [+35.72, +39.48] |
| ko | opus100,ud | 74.39 | 3.94 | +70.45 | [+69.08, +71.77] |
| pl | ersatz,opus100,ud | 2.71 | 0.02 | +2.68 | [+2.12, +3.26] |
| ru | ud | 7.18 | 0.00 | +7.18 | [+4.40, +10.32] |
| ta | ersatz,opus100,ud | 60.43 | 4.81 | +55.62 | [+52.28, +58.91] |
| th | opus100 | 4.12 | 4.18 | -0.06 | [-1.70, +1.57] |
| tr | opus100,ud | 29.43 | 0.16 | +29.27 | [+27.00, +31.54] |
| vi | opus100,ud | 8.20 | 0.06 | +8.14 | [+6.61, +9.67] |
| zh | opus100,ud | 1.50 | 0.00 | +1.50 | [+0.80, +2.32] |
