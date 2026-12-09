# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs tool:syntok:default:syntok-1.4.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 20 languages compared. Computing time: 7.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 85.38 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 69.93 |
| difference A-B (points) | +15.45 |
| percentile 95% CI (points) | [+15.13, +15.87] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 66.88 | 67.71 | -0.83 | [-1.81, +2.62] |
| de | opus100,ud | 89.92 | 83.32 | +6.60 | [+5.75, +7.48] |
| el | opus100,ud | 95.88 | 93.93 | +1.95 | [+0.99, +3.00] |
| en | opus100,ud | 92.81 | 90.84 | +1.97 | [+1.35, +2.62] |
| es | opus100,ud | 94.31 | 93.14 | +1.17 | [+0.53, +1.79] |
| fa | opus100,ud | 76.72 | 70.27 | +6.46 | [+5.36, +7.60] |
| fi | opus100,ud | 94.01 | 92.59 | +1.42 | [+0.55, +2.29] |
| fr | ud | 98.73 | 97.01 | +1.72 | [+1.02, +2.45] |
| he | opus100,ud | 92.61 | 91.34 | +1.27 | [+0.50, +2.12] |
| hi | ersatz,opus100,ud | 82.83 | 26.05 | +56.78 | [+55.77, +57.78] |
| it | opus100,ud | 93.78 | 87.93 | +5.85 | [+3.98, +7.95] |
| ja | ersatz,opus100,ud | 80.77 | 0.00 | +80.77 | [+79.93, +81.58] |
| ko | opus100,ud | 86.57 | 74.80 | +11.77 | [+10.71, +12.83] |
| pl | ersatz,opus100,ud | 93.69 | 92.27 | +1.42 | [+1.02, +1.86] |
| ru | ud | 63.59 | 46.64 | +16.95 | [+12.92, +21.34] |
| ta | ersatz,opus100,ud | 80.09 | 76.06 | +4.03 | [+2.20, +6.28] |
| th | opus100 | 48.72 | 27.10 | +21.62 | [+18.93, +24.43] |
| tr | opus100,ud | 94.92 | 95.06 | -0.14 | [-0.66, +0.37] |
| vi | opus100,ud | 94.43 | 92.47 | +1.96 | [+1.22, +2.70] |
| zh | opus100,ud | 86.32 | 0.09 | +86.23 | [+85.21, +87.22] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 40.63 |
| macro F1 B (tool:syntok:default:syntok-1.4.4) | 1.15 |
| difference A-B (points) | +39.48 |
| percentile 95% CI (points) | [+38.97, +40.08] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 24.44 | 3.64 | +20.80 | [+18.27, +25.85] |
| de | opus100,ud | 46.71 | 0.17 | +46.54 | [+44.27, +48.77] |
| el | opus100,ud | 35.26 | 0.00 | +35.26 | [+32.29, +38.29] |
| en | opus100,ud | 35.15 | 0.00 | +35.15 | [+33.10, +37.18] |
| es | opus100,ud | 26.16 | 0.00 | +26.16 | [+24.36, +27.98] |
| fa | opus100,ud | 54.00 | 2.52 | +51.47 | [+49.77, +53.14] |
| fi | opus100,ud | 34.66 | 0.00 | +34.66 | [+32.58, +36.78] |
| fr | ud | 40.79 | 0.00 | +40.79 | [+37.87, +43.66] |
| he | opus100,ud | 32.83 | 1.73 | +31.10 | [+27.79, +34.26] |
| hi | ersatz,opus100,ud | 71.27 | 1.61 | +69.66 | [+68.59, +70.75] |
| it | opus100,ud | 26.08 | 0.11 | +25.97 | [+23.02, +28.83] |
| ja | ersatz,opus100,ud | 54.23 | 0.00 | +54.23 | [+52.47, +55.97] |
| ko | opus100,ud | 80.95 | 3.94 | +77.01 | [+75.74, +78.25] |
| pl | ersatz,opus100,ud | 26.79 | 0.02 | +26.77 | [+25.34, +28.18] |
| ru | ud | 25.75 | 0.00 | +25.75 | [+22.28, +29.32] |
| ta | ersatz,opus100,ud | 64.60 | 4.81 | +59.79 | [+57.30, +62.37] |
| th | opus100 | 38.95 | 4.18 | +34.77 | [+32.15, +37.38] |
| tr | opus100,ud | 47.87 | 0.16 | +47.71 | [+45.34, +50.10] |
| vi | opus100,ud | 24.37 | 0.06 | +24.31 | [+22.37, +26.19] |
| zh | opus100,ud | 21.77 | 0.00 | +21.77 | [+19.24, +24.26] |
