# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:segtok:default:segtok-1.5.11

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 4.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 83.45 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 67.71 |
| difference A-B (points) | +15.73 |
| percentile 95% CI (points) | [+15.35, +16.33] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 63.61 | 66.85 | -3.24 | [-4.26, +2.90] |
| de | opus100,ud | 84.69 | 84.59 | +0.10 | [-0.88, +1.12] |
| el | opus100,ud | 92.86 | 88.71 | +4.15 | [+2.50, +5.79] |
| en | opus100,ud | 92.61 | 90.81 | +1.79 | [+0.98, +2.64] |
| es | opus100,ud | 90.96 | 93.41 | -2.45 | [-3.37, -1.58] |
| fa | opus100,ud | 77.84 | 67.77 | +10.07 | [+8.78, +11.44] |
| fi | opus100,ud | 90.90 | 92.96 | -2.06 | [-3.18, -0.97] |
| fr | ud | 96.32 | 95.78 | +0.54 | [-0.40, +1.47] |
| he | opus100,ud | 89.57 | 91.60 | -2.03 | [-3.58, -0.70] |
| hi | ersatz,opus100,ud | 79.42 | 25.74 | +53.67 | [+52.58, +54.77] |
| it | opus100,ud | 90.06 | 90.40 | -0.34 | [-1.74, +0.98] |
| ja | ersatz,opus100,ud | 78.87 | 0.00 | +78.87 | [+77.98, +79.76] |
| ko | opus100,ud | 86.88 | 75.94 | +10.94 | [+9.82, +12.07] |
| pl | ersatz,opus100,ud | 88.89 | 91.39 | -2.50 | [-3.07, -1.91] |
| ru | ud | 57.80 | 51.15 | +6.65 | [+1.45, +12.33] |
| ta | ersatz,opus100,ud | 76.64 | 76.30 | +0.34 | [-2.60, +3.55] |
| th | opus100 | 67.14 | 25.84 | +41.30 | [+38.40, +44.19] |
| tr | opus100,ud | 93.54 | 95.11 | -1.57 | [-2.17, -0.99] |
| vi | opus100,ud | 87.89 | 49.95 | +37.94 | [+36.12, +39.76] |
| zh | opus100,ud | 82.45 | 0.00 | +82.45 | [+81.27, +83.61] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 48.71 |
| macro F1 B (tool:segtok:default:segtok-1.5.11) | 3.74 |
| difference A-B (points) | +44.97 |
| percentile 95% CI (points) | [+44.53, +45.82] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 34.31 | 3.77 | +30.55 | [+28.04, +41.31] |
| de | opus100,ud | 46.86 | 2.43 | +44.43 | [+42.65, +46.22] |
| el | opus100,ud | 47.14 | 4.13 | +43.01 | [+40.68, +45.38] |
| en | opus100,ud | 48.96 | 2.45 | +46.52 | [+44.72, +48.38] |
| es | opus100,ud | 39.18 | 3.38 | +35.79 | [+34.33, +37.24] |
| fa | opus100,ud | 62.28 | 2.72 | +59.56 | [+58.00, +61.08] |
| fi | opus100,ud | 40.99 | 2.54 | +38.45 | [+36.75, +40.17] |
| fr | ud | 45.09 | 1.19 | +43.89 | [+41.62, +46.17] |
| he | opus100,ud | 41.89 | 1.93 | +39.96 | [+37.97, +42.01] |
| hi | ersatz,opus100,ud | 69.29 | 1.78 | +67.51 | [+66.55, +68.49] |
| it | opus100,ud | 36.94 | 3.25 | +33.69 | [+31.52, +35.98] |
| ja | ersatz,opus100,ud | 57.35 | 0.00 | +57.35 | [+55.81, +58.90] |
| ko | opus100,ud | 81.82 | 4.59 | +77.24 | [+75.94, +78.50] |
| pl | ersatz,opus100,ud | 37.19 | 3.83 | +33.36 | [+32.20, +34.45] |
| ru | ud | 35.66 | 5.84 | +29.82 | [+25.87, +33.73] |
| ta | ersatz,opus100,ud | 65.91 | 5.22 | +60.69 | [+57.10, +64.58] |
| th | opus100 | 63.17 | 6.97 | +56.20 | [+54.03, +58.39] |
| tr | opus100,ud | 56.36 | 8.66 | +47.70 | [+44.87, +50.59] |
| vi | opus100,ud | 34.93 | 10.05 | +24.88 | [+22.82, +26.97] |
| zh | opus100,ud | 28.86 | 0.00 | +28.86 | [+26.74, +30.93] |
