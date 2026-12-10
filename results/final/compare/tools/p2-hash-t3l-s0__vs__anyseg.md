# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0 vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.6s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 87.52 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 88.59 |
| difference A-B (points) | -1.07 |
| percentile 95% CI (points) | [-1.81, -0.29] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | ersatz,opus100,ud | 93.22 | 95.32 | -2.10 | [-2.69, -1.51] |
| ru | ersatz,opus100,ud | 81.82 | 81.85 | -0.04 | [-1.36, +1.37] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s0) | 39.26 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.10 |
| difference A-B (points) | +39.16 |
| percentile 95% CI (points) | [+38.34, +40.00] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | ersatz,opus100,ud | 40.68 | 0.00 | +40.68 | [+39.63, +41.75] |
| ru | ersatz,opus100,ud | 37.84 | 0.20 | +37.64 | [+36.39, +38.95] |
