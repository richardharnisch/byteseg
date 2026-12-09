# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs tool:pysbd:default:pysbd-0.3.4

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 13 languages compared. Computing time: 2.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 84.20 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 66.44 |
| difference A-B (points) | +17.77 |
| percentile 95% CI (points) | [+16.82, +18.82] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 67.65 | 38.88 | +28.77 | [+26.21, +31.60] |
| de | opus100,ud | 87.14 | 56.59 | +30.54 | [+25.48, +36.21] |
| el | opus100,ud | 93.18 | 78.98 | +14.20 | [+11.46, +17.31] |
| en | opus100,ud | 91.03 | 66.67 | +24.36 | [+20.96, +27.87] |
| es | opus100,ud | 93.79 | 87.57 | +6.22 | [+4.60, +8.02] |
| fa | opus100,ud | 74.09 | 71.56 | +2.53 | [+1.16, +3.96] |
| fr | ud | 98.53 | 71.68 | +26.85 | [+21.14, +33.12] |
| hi | ersatz,opus100,ud | 81.61 | 68.46 | +13.15 | [+12.21, +14.08] |
| it | opus100,ud | 92.27 | 73.09 | +19.18 | [+15.37, +23.54] |
| ja | ersatz,opus100,ud | 77.83 | 76.97 | +0.86 | [+0.15, +1.58] |
| pl | ersatz,opus100,ud | 92.27 | 54.77 | +37.50 | [+34.48, +40.67] |
| ru | ud | 58.60 | 34.17 | +24.43 | [+18.50, +30.98] |
| zh | opus100,ud | 86.62 | 84.27 | +2.35 | [+1.73, +2.99] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 14.37 |
| macro F1 B (tool:pysbd:default:pysbd-0.3.4) | 0.77 |
| difference A-B (points) | +13.60 |
| percentile 95% CI (points) | [+13.20, +14.02] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ar | ersatz,opus100,ud | 3.07 | 2.51 | +0.56 | [-0.08, +1.51] |
| de | opus100,ud | 6.81 | 0.14 | +6.67 | [+5.14, +8.26] |
| el | opus100,ud | 7.07 | 1.53 | +5.54 | [+3.32, +7.87] |
| en | opus100,ud | 2.75 | 0.33 | +2.43 | [+1.62, +3.31] |
| es | opus100,ud | 3.84 | 0.57 | +3.27 | [+2.53, +4.06] |
| fa | opus100,ud | 39.31 | 0.44 | +38.87 | [+37.16, +40.58] |
| fr | ud | 2.36 | 0.89 | +1.47 | [+0.45, +2.51] |
| hi | ersatz,opus100,ud | 64.68 | 0.00 | +64.68 | [+63.62, +65.71] |
| it | opus100,ud | 4.05 | 0.79 | +3.27 | [+2.06, +4.66] |
| ja | ersatz,opus100,ud | 40.98 | 0.00 | +40.98 | [+39.21, +42.74] |
| pl | ersatz,opus100,ud | 3.54 | 0.93 | +2.62 | [+2.00, +3.25] |
| ru | ud | 6.95 | 1.84 | +5.11 | [+2.44, +8.12] |
| zh | opus100,ud | 1.36 | 0.00 | +1.36 | [+0.79, +2.04] |
