# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 76.20 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 78.69 |
| difference A-B (points) | -2.49 |
| percentile 95% CI (points) | [-4.78, +0.01] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 93.79 | 93.54 | +0.26 | [-0.41, +0.88] |
| ru | ud | 58.60 | 63.84 | -5.23 | [-9.79, -0.36] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t3l/export) | 5.40 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.00 |
| difference A-B (points) | +5.40 |
| percentile 95% CI (points) | [+3.89, +7.05] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 3.84 | 0.00 | +3.84 | [+3.00, +4.74] |
| ru | ud | 6.95 | 0.00 | +6.95 | [+4.01, +10.15] |
