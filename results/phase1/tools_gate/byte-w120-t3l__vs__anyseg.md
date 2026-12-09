# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.2s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 76.39 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 78.69 |
| difference A-B (points) | -2.30 |
| percentile 95% CI (points) | [-4.74, +0.28] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 93.94 | 93.54 | +0.40 | [-0.37, +1.07] |
| ru | ud | 58.84 | 63.84 | -5.00 | [-9.67, +0.00] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade-src/results/phase1/runs/byte-w120-t3l/export) | 4.99 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.00 |
| difference A-B (points) | +4.99 |
| percentile 95% CI (points) | [+3.51, +6.57] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 2.80 | 0.00 | +2.80 | [+2.06, +3.57] |
| ru | ud | 7.18 | 0.00 | +7.18 | [+4.40, +10.32] |
