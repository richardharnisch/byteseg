# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s1/export vs bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s1/export

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 7.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s1/export) | 84.77 |
| macro F1 B (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s1/export) | 80.24 |
| difference A-B (points) | +4.53 |
| percentile 95% CI (points) | [+4.25, +4.82] |
| margin (points) | -0.50 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 65.99 | 60.01 | +5.98 | [+4.75, +7.98] |
| de | opus100,ud | 87.49 | 78.95 | +8.54 | [+7.39, +9.67] |
| el | opus100,ud | 93.77 | 88.53 | +5.24 | [+4.00, +6.47] |
| en | opus100,ud | 92.81 | 90.18 | +2.63 | [+1.63, +3.81] |
| es | opus100,ud | 92.21 | 86.46 | +5.75 | [+4.93, +6.55] |
| fa | opus100,ud | 78.92 | 73.12 | +5.80 | [+4.94, +6.67] |
| fi | opus100,ud | 92.29 | 88.92 | +3.37 | [+2.48, +4.28] |
| fr | ud | 96.54 | 92.36 | +4.18 | [+3.27, +5.13] |
| he | opus100,ud | 90.08 | 87.68 | +2.40 | [+1.08, +3.80] |
| hi | ersatz,opus100,ud | 81.70 | 75.76 | +5.94 | [+5.30, +6.59] |
| it | opus100,ud | 91.04 | 87.09 | +3.95 | [+2.70, +5.37] |
| ja | ersatz,opus100,ud | 81.70 | 74.37 | +7.33 | [+6.52, +8.14] |
| ko | opus100,ud | 87.34 | 84.22 | +3.13 | [+2.50, +3.76] |
| pl | ersatz,opus100,ud | 90.82 | 82.19 | +8.63 | [+8.00, +9.27] |
| ru | ud | 60.44 | 53.28 | +7.16 | [+4.52, +9.75] |
| ta | ersatz,opus100,ud | 78.85 | 73.43 | +5.42 | [+3.15, +7.72] |
| th | opus100 | 66.38 | 66.14 | +0.24 | [-1.25, +1.76] |
| tr | opus100,ud | 93.96 | 93.54 | +0.43 | [-0.28, +1.15] |
| vi | opus100,ud | 88.92 | 85.25 | +3.68 | [+2.63, +4.74] |
| zh | opus100,ud | 84.24 | 83.41 | +0.84 | [+0.07, +1.62] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-hash-s1/export) | 51.79 |
| macro F1 B (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/rep-base-s1/export) | 36.67 |
| difference A-B (points) | +15.13 |
| percentile 95% CI (points) | [+14.70, +15.67] |
| margin (points) | -1.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 38.71 | 20.48 | +18.23 | [+16.32, +23.37] |
| de | opus100,ud | 53.28 | 35.06 | +18.22 | [+16.19, +20.33] |
| el | opus100,ud | 49.41 | 30.94 | +18.47 | [+15.70, +21.21] |
| en | opus100,ud | 52.17 | 27.98 | +24.19 | [+22.19, +26.16] |
| es | opus100,ud | 42.44 | 25.58 | +16.86 | [+15.13, +18.57] |
| fa | opus100,ud | 64.07 | 50.73 | +13.34 | [+12.04, +14.60] |
| fi | opus100,ud | 45.92 | 24.01 | +21.91 | [+20.19, +23.66] |
| fr | ud | 51.08 | 31.79 | +19.29 | [+16.83, +21.69] |
| he | opus100,ud | 44.54 | 26.79 | +17.75 | [+14.70, +20.75] |
| hi | ersatz,opus100,ud | 72.57 | 63.34 | +9.23 | [+8.49, +9.96] |
| it | opus100,ud | 41.02 | 26.87 | +14.15 | [+11.87, +16.55] |
| ja | ersatz,opus100,ud | 59.96 | 46.54 | +13.42 | [+12.22, +14.60] |
| ko | opus100,ud | 83.07 | 75.52 | +7.55 | [+6.56, +8.54] |
| pl | ersatz,opus100,ud | 40.31 | 19.05 | +21.26 | [+19.95, +22.56] |
| ru | ud | 38.44 | 28.74 | +9.70 | [+6.86, +12.53] |
| ta | ersatz,opus100,ud | 69.35 | 57.67 | +11.68 | [+10.06, +13.01] |
| th | opus100 | 61.89 | 61.03 | +0.87 | [-0.66, +2.35] |
| tr | opus100,ud | 57.55 | 47.69 | +9.87 | [+8.11, +11.63] |
| vi | opus100,ud | 38.17 | 16.58 | +21.59 | [+19.65, +23.56] |
| zh | opus100,ud | 31.91 | 16.92 | +14.99 | [+11.90, +18.09] |
