# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs tool:segtok:default:segtok-1.5.11

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 6.9s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 85.38 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 67.71 |
| difference A-B (points) | +17.66 |
| percentile 95% CI (points) | [+17.32, +18.11] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.88 | 66.85 | +0.03 | [-1.11, +3.64] |
| de | opus100,ud | 89.92 | 84.59 | +5.34 | [+4.57, +6.11] |
| el | opus100,ud | 95.88 | 88.71 | +7.16 | [+5.95, +8.41] |
| en | opus100,ud | 92.81 | 90.81 | +1.99 | [+1.36, +2.65] |
| es | opus100,ud | 94.31 | 93.41 | +0.90 | [+0.30, +1.47] |
| fa | opus100,ud | 76.72 | 67.77 | +8.96 | [+7.76, +10.21] |
| fi | opus100,ud | 94.01 | 92.96 | +1.06 | [+0.33, +1.78] |
| fr | ud | 98.73 | 95.78 | +2.94 | [+2.12, +3.78] |
| he | opus100,ud | 92.61 | 91.60 | +1.00 | [+0.41, +1.66] |
| hi | ersatz,opus100,ud | 82.83 | 25.74 | +57.09 | [+56.10, +58.09] |
| it | opus100,ud | 93.78 | 90.40 | +3.38 | [+2.40, +4.42] |
| ja | ersatz,opus100,ud | 80.77 | 0.00 | +80.77 | [+79.93, +81.58] |
| ko | opus100,ud | 86.57 | 75.94 | +10.64 | [+9.58, +11.72] |
| pl | ersatz,opus100,ud | 93.69 | 91.39 | +2.30 | [+1.86, +2.77] |
| ru | ud | 63.59 | 51.15 | +12.44 | [+8.45, +16.76] |
| ta | ersatz,opus100,ud | 80.09 | 76.30 | +3.79 | [+0.85, +7.49] |
| th | opus100 | 48.72 | 25.84 | +22.88 | [+20.13, +25.71] |
| tr | opus100,ud | 94.92 | 95.11 | -0.19 | [-0.81, +0.36] |
| vi | opus100,ud | 94.43 | 49.95 | +44.49 | [+43.07, +45.88] |
| zh | opus100,ud | 86.32 | 0.00 | +86.32 | [+85.33, +87.30] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 40.63 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 3.74 |
| difference A-B (points) | +36.89 |
| percentile 95% CI (points) | [+36.36, +37.51] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.44 | 3.77 | +20.67 | [+18.16, +25.71] |
| de | opus100,ud | 46.71 | 2.43 | +44.28 | [+41.89, +46.61] |
| el | opus100,ud | 35.26 | 4.13 | +31.14 | [+28.08, +34.24] |
| en | opus100,ud | 35.15 | 2.45 | +32.70 | [+30.51, +34.87] |
| es | opus100,ud | 26.16 | 3.38 | +22.78 | [+20.88, +24.66] |
| fa | opus100,ud | 54.00 | 2.72 | +51.27 | [+49.57, +52.96] |
| fi | opus100,ud | 34.66 | 2.54 | +32.12 | [+29.96, +34.28] |
| fr | ud | 40.79 | 1.19 | +39.59 | [+36.79, +42.44] |
| he | opus100,ud | 32.83 | 1.93 | +30.90 | [+27.60, +34.05] |
| hi | ersatz,opus100,ud | 71.27 | 1.78 | +69.49 | [+68.40, +70.58] |
| it | opus100,ud | 26.08 | 3.25 | +22.83 | [+19.95, +25.66] |
| ja | ersatz,opus100,ud | 54.23 | 0.00 | +54.23 | [+52.47, +55.97] |
| ko | opus100,ud | 80.95 | 4.59 | +76.36 | [+75.05, +77.65] |
| pl | ersatz,opus100,ud | 26.79 | 3.83 | +22.96 | [+21.42, +24.47] |
| ru | ud | 25.75 | 5.84 | +19.91 | [+16.36, +23.51] |
| ta | ersatz,opus100,ud | 64.60 | 5.22 | +59.38 | [+56.91, +61.95] |
| th | opus100 | 38.95 | 6.97 | +31.99 | [+29.13, +34.85] |
| tr | opus100,ud | 47.87 | 8.66 | +39.21 | [+35.90, +42.48] |
| vi | opus100,ud | 24.37 | 10.05 | +14.31 | [+12.23, +16.41] |
| zh | opus100,ud | 21.77 | 0.00 | +21.77 | [+19.24, +24.26] |
