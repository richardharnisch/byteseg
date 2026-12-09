# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.5s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 78.95 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 78.69 |
| difference A-B (points) | +0.26 |
| percentile 95% CI (points) | [-1.86, +2.64] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 94.31 | 93.54 | +0.77 | [+0.18, +1.35] |
| ru | ud | 63.59 | 63.84 | -0.25 | [-4.46, +4.44] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-4x-hash-t3l/export) | 25.95 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.00 |
| difference A-B (points) | +25.95 |
| percentile 95% CI (points) | [+24.01, +27.90] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 26.16 | 0.00 | +26.16 | [+24.36, +27.98] |
| ru | ud | 25.75 | 0.00 | +25.75 | [+22.28, +29.32] |
