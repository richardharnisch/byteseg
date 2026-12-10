# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-views-clean/export vs fastsat:sat-3l-sm:s256:fp32

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 2.7s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-views-clean/export) | 84.60 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 89.56 |
| difference A-B (points) | -4.96 |
| percentile 95% CI (points) | [-5.23, -4.68] |
| margin (points) | -0.50 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.04 | 71.65 | -4.61 | [-5.44, -3.47] |
| de | opus100,ud | 86.00 | 93.11 | -7.12 | [-7.93, -6.31] |
| el | opus100,ud | 94.40 | 97.31 | -2.91 | [-3.79, -2.12] |
| en | opus100,ud | 92.52 | 95.69 | -3.17 | [-3.90, -2.46] |
| es | opus100,ud | 93.14 | 96.46 | -3.31 | [-3.89, -2.74] |
| fa | opus100,ud | 78.89 | 80.07 | -1.18 | [-1.94, -0.39] |
| fi | opus100,ud | 93.21 | 96.24 | -3.03 | [-3.81, -2.31] |
| fr | ud | 97.88 | 99.44 | -1.55 | [-2.06, -1.07] |
| he | opus100,ud | 90.22 | 93.05 | -2.84 | [-4.12, -1.63] |
| hi | ersatz,opus100,ud | 81.48 | 87.52 | -6.04 | [-6.65, -5.45] |
| it | opus100,ud | 90.86 | 94.97 | -4.11 | [-5.05, -3.21] |
| ja | ersatz,opus100,ud | 78.73 | 87.48 | -8.75 | [-9.72, -7.78] |
| ko | opus100,ud | 84.85 | 89.59 | -4.74 | [-5.49, -3.99] |
| pl | ersatz,opus100,ud | 90.75 | 96.16 | -5.42 | [-5.90, -4.95] |
| ru | ud | 61.76 | 70.18 | -8.42 | [-12.06, -4.92] |
| ta | ersatz,opus100,ud | 78.17 | 88.72 | -10.54 | [-12.68, -8.69] |
| th | opus100 | 67.44 | 73.98 | -6.53 | [-7.75, -5.33] |
| tr | opus100,ud | 93.33 | 96.39 | -3.06 | [-3.88, -2.30] |
| vi | opus100,ud | 90.30 | 95.93 | -5.63 | [-6.40, -4.89] |
| zh | opus100,ud | 81.03 | 87.21 | -6.18 | [-7.31, -5.07] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/abl-views-clean/export) | 20.62 |
| macro F1 B (fastsat:sat-3l-sm:s256:fp32) | 64.59 |
| difference A-B (points) | -43.97 |
| percentile 95% CI (points) | [-44.72, -43.48] |
| margin (points) | -1.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 9.47 | 51.81 | -42.34 | [-51.41, -38.64] |
| de | opus100,ud | 6.24 | 69.41 | -63.17 | [-64.89, -61.46] |
| el | opus100,ud | 6.34 | 65.27 | -58.93 | [-61.54, -56.18] |
| en | opus100,ud | 3.20 | 68.66 | -65.46 | [-67.09, -63.85] |
| es | opus100,ud | 2.44 | 61.43 | -59.00 | [-60.60, -57.42] |
| fa | opus100,ud | 42.85 | 71.72 | -28.87 | [-30.67, -27.06] |
| fi | opus100,ud | 2.91 | 65.55 | -62.64 | [-64.27, -60.96] |
| fr | ud | 1.32 | 67.79 | -66.47 | [-68.45, -64.46] |
| he | opus100,ud | 20.20 | 62.38 | -42.18 | [-45.24, -39.13] |
| hi | ersatz,opus100,ud | 52.89 | 77.56 | -24.67 | [-25.88, -23.45] |
| it | opus100,ud | 3.75 | 58.22 | -54.48 | [-57.30, -51.57] |
| ja | ersatz,opus100,ud | 37.60 | 75.56 | -37.96 | [-39.81, -36.13] |
| ko | opus100,ud | 72.20 | 86.25 | -14.05 | [-15.20, -12.91] |
| pl | ersatz,opus100,ud | 5.08 | 61.01 | -55.93 | [-57.12, -54.72] |
| ru | ud | 18.25 | 52.07 | -33.82 | [-37.35, -30.28] |
| ta | ersatz,opus100,ud | 51.39 | 78.78 | -27.39 | [-30.10, -24.52] |
| th | opus100 | 25.89 | 48.26 | -22.37 | [-24.51, -20.16] |
| tr | opus100,ud | 27.15 | 64.60 | -37.45 | [-40.17, -34.81] |
| vi | opus100,ud | 4.87 | 50.81 | -45.94 | [-47.86, -44.05] |
| zh | opus100,ud | 18.40 | 54.67 | -36.27 | [-38.73, -33.77] |
