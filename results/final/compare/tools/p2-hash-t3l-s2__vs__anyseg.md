# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2 vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.5s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 87.81 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 88.59 |
| difference A-B (points) | -0.78 |
| percentile 95% CI (points) | [-1.54, +0.03] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | ersatz,opus100,ud | 93.59 | 95.32 | -1.73 | [-2.29, -1.15] |
| ru | ersatz,opus100,ud | 82.02 | 81.85 | +0.17 | [-1.24, +1.65] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s2) | 38.75 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.10 |
| difference A-B (points) | +38.65 |
| percentile 95% CI (points) | [+37.82, +39.50] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | ersatz,opus100,ud | 39.24 | 0.00 | +39.24 | [+38.17, +40.32] |
| ru | ersatz,opus100,ud | 38.26 | 0.20 | +38.06 | [+36.79, +39.37] |
