# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 80.18 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 78.69 |
| difference A-B (points) | +1.49 |
| percentile 95% CI (points) | [-0.36, +3.62] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 94.53 | 93.54 | +0.99 | [+0.34, +1.59] |
| ru | ud | 65.83 | 63.84 | +1.99 | [-1.62, +6.18] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash2-t3l/export) | 25.89 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.00 |
| difference A-B (points) | +25.89 |
| percentile 95% CI (points) | [+23.84, +27.88] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 24.00 | 0.00 | +24.00 | [+22.26, +25.71] |
| ru | ud | 27.78 | 0.00 | +27.78 | [+24.08, +31.52] |
