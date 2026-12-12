# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.4s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 91.69 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 88.59 |
| difference A-B (points) | +3.10 |
| percentile 95% CI (points) | [+2.40, +3.85] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | ersatz,opus100,ud | 95.82 | 95.32 | +0.50 | [+0.04, +0.95] |
| ru | ersatz,opus100,ud | 87.56 | 81.85 | +5.71 | [+4.41, +7.11] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 38.30 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.10 |
| difference A-B (points) | +38.21 |
| percentile 95% CI (points) | [+37.49, +38.98] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | ersatz,opus100,ud | 40.44 | 0.00 | +40.44 | [+39.52, +41.39] |
| ru | ersatz,opus100,ud | 36.16 | 0.20 | +35.97 | [+34.88, +37.14] |
