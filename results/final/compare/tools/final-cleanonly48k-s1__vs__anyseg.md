# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.5s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 91.59 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 88.59 |
| difference A-B (points) | +3.00 |
| percentile 95% CI (points) | [+2.31, +3.72] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | ersatz,opus100,ud | 95.77 | 95.32 | +0.45 | [-0.02, +0.90] |
| ru | ersatz,opus100,ud | 87.40 | 81.85 | +5.54 | [+4.27, +6.93] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 38.45 |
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
