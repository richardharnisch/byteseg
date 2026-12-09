# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 76.09 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 78.69 |
| difference A-B (points) | -2.60 |
| percentile 95% CI (points) | [-4.83, -0.18] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 93.60 | 93.54 | +0.07 | [-0.57, +0.65] |
| ru | ud | 58.57 | 63.84 | -5.27 | [-9.71, -0.58] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-t12l/export) | 4.62 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.00 |
| difference A-B (points) | +4.62 |
| percentile 95% CI (points) | [+3.11, +6.29] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 2.82 | 0.00 | +2.82 | [+2.10, +3.59] |
| ru | ud | 6.42 | 0.00 | +6.42 | [+3.58, +9.73] |
