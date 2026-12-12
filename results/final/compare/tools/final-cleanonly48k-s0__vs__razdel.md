# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:razdel:default:razdel-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 1 languages compared. Computing time: 0.2s.

**Overall claim: NON-INFERIOR** (both the clean and the corrupted variant pass their one-sided test at 2.5%).

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 87.56 |
| macro F1 B (tool:razdel:default:razdel-0.5.0) | 85.23 |
| difference A-B (points) | +2.33 |
| percentile 95% CI (points) | [+0.99, +3.77] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ru | ersatz,opus100,ud | 87.56 | 85.23 | +2.33 | [+0.99, +3.77] |

## Variant: corrupted

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 36.16 |
| macro F1 B (tool:razdel:default:razdel-0.5.0) | 0.27 |
| difference A-B (points) | +35.89 |
| percentile 95% CI (points) | [+34.79, +37.06] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ru | ersatz,opus100,ud | 36.16 | 0.27 | +35.89 | [+34.79, +37.06] |
