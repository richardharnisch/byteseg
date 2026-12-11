# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed vs tool:razdel:default:razdel-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 1 languages compared. Computing time: 0.3s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 82.03 |
| macro F1 B (tool:razdel:default:razdel-0.5.0) | 75.78 |
| difference A-B (points) | +6.25 |
| percentile 95% CI (points) | [+4.38, +8.27] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ru | ersatz,opus100,ud | 82.03 | 75.78 | +6.25 | [+4.38, +8.27] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s0/routed) | 36.13 |
| macro F1 B (tool:razdel:default:razdel-0.5.0) | 0.08 |
| difference A-B (points) | +36.05 |
| percentile 95% CI (points) | [+35.00, +37.13] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| ru | ersatz,opus100,ud | 36.13 | 0.08 | +36.05 | [+35.00, +37.13] |
