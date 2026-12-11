# Non-inferiority comparison: routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed vs tool:anyseg:default:anyseg-0.5.0

Paired bootstrap over blocks of 10 gold sentences, 10000 resamples, seed 0 (per-variant bootstrap seed = seed + the variant's index in (clean, corrupted)); percentile 95% CI; the verdict is a one-sided test at 2.5% (NON-INFERIOR iff the CI's lower bound is above the margin); SaT aggregation (per-language mean over the common datasets, macro over languages); 2 languages compared. Computing time: 0.4s.

Overall claim: none -- an overall verdict is emitted only when both the clean and the corrupted variant are compared; per-variant verdicts below.

## Variant: clean

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 88.21 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 86.91 |
| difference A-B (points) | +1.30 |
| percentile 95% CI (points) | [+0.38, +2.26] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 93.79 | 93.54 | +0.25 | [-0.70, +1.07] |
| ru | ersatz,opus100,ud | 82.63 | 80.28 | +2.35 | [+0.76, +4.05] |

## Variant: sacrene

| measure | value |
|---|---|
| macro F1 A (routed:/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/routed) | 37.47 |
| macro F1 B (tool:anyseg:default:anyseg-0.5.0) | 0.02 |
| difference A-B (points) | +37.45 |
| percentile 95% CI (points) | [+36.66, +38.28] |
| margin (points) | +0.00 |
| verdict | **NON-INFERIOR** |

Per-language differences (points):

| lang | datasets | A | B | A-B | 95% CI |
|---|---|---|---|---|---|
| es | opus100,ud | 37.81 | 0.00 | +37.81 | [+36.59, +39.03] |
| ru | ersatz,opus100,ud | 37.13 | 0.04 | +37.09 | [+36.04, +38.17] |
