# Non-inferiority comparison: bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1 vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.6s.

**Overall claim: NOT SHOWN** (non-inferiority is not shown on at least one variant).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 86.72 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 88.59 |
| difference A-B (points) | -1.87 |
| percentile 95% CI (points) | [-2.66, -1.04] |
| margin (points) | +0.00 |
| verdict | **NOT NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | ersatz,opus100,ud | 93.31 | 95.32 | -2.01 | [-2.60, -1.43] |
| ru | ersatz,opus100,ud | 80.12 | 81.85 | -1.73 | [-3.16, -0.23] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (bytestudent:/home/richard/sat-cascade/results/phase2/exports/p2-hash-t3l-s1) | 38.45 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.10 |
| difference A-B (points) | +38.35 |
| percentile 95% CI (points) | [+37.56, +39.17] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | ersatz,opus100,ud | 39.74 | 0.00 | +39.74 | [+38.75, +40.71] |
| ru | ersatz,opus100,ud | 37.16 | 0.20 | +36.97 | [+35.73, +38.28] |
