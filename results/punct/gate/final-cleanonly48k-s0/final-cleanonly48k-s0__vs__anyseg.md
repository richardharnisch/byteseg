# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 88.07 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 86.91 |
| difference A-B (points) | +1.16 |
| percentile 95% CI (points) | [+0.25, +2.10] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 94.11 | 93.54 | +0.57 | [-0.25, +1.31] |
| ru | ersatz,opus100,ud | 82.03 | 80.28 | +1.75 | [+0.12, +3.47] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 37.42 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.02 |
| difference A-B (points) | +37.40 |
| percentile 95% CI (points) | [+36.59, +38.24] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 38.71 | 0.00 | +38.71 | [+37.45, +39.97] |
| ru | ersatz,opus100,ud | 36.13 | 0.04 | +36.09 | [+35.04, +37.16] |
