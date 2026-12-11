# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 88.31 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 86.91 |
| difference A-B (points) | +1.40 |
| percentile 95% CI (points) | [+0.52, +2.35] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 94.18 | 93.54 | +0.65 | [-0.16, +1.35] |
| ru | ersatz,opus100,ud | 82.44 | 80.28 | +2.16 | [+0.56, +3.84] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s2/routed) | 36.98 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.02 |
| difference A-B (points) | +36.96 |
| percentile 95% CI (points) | [+36.19, +37.75] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 37.69 | 0.00 | +37.69 | [+36.46, +38.91] |
| ru | ersatz,opus100,ud | 36.27 | 0.04 | +36.23 | [+35.25, +37.23] |
