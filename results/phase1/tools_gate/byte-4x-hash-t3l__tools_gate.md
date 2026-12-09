# Tools gate: byte-4x-hash-t3l (dev, D34)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool sacrene | student sacrene | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 78.69 | 78.95 | 0.26 [-1.86, 2.64] | 0.00 | 25.95 | 25.95 [24.01, 27.90] |
| tool:blingfire:default:blingfire-0.1.8 | 20 | 77.18 | 85.38 | 8.20 [7.91, 8.56] | 1.27 | 40.63 | 39.36 [38.85, 39.97] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 6 | 81.18 | 87.71 | 6.54 [5.86, 7.17] | 49.91 | 36.34 | -13.57 [-14.77, -12.43] |
| tool:punkt:pretrained:nltk-3.10.4 | 10 | 87.53 | 91.16 | 3.64 [3.19, 4.11] | 0.24 | 34.52 | 34.28 [33.47, 35.06] |
| tool:pysbd:default:pysbd-0.3.4 | 13 | 66.44 | 85.86 | 19.43 [18.49, 20.53] | 0.77 | 37.57 | 36.80 [36.17, 37.58] |
| tool:razdel:default:razdel-0.5.0 | 1 | 48.15 | 63.59 | 15.43 [11.26, 20.07] | 0.00 | 25.75 | 25.75 [22.28, 29.32] |
| tool:segtok:default:segtok-1.5.11 | 20 | 67.71 | 85.38 | 17.66 [17.32, 18.11] | 3.74 | 40.63 | 36.89 [36.36, 37.51] |
| tool:spacy:sentencizer:spacy-3.8.18 | 16 | 81.86 | 87.32 | 5.46 [5.01, 6.02] | 0.47 | 38.38 | 37.91 [37.32, 38.61] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 20 | 69.91 | 85.38 | 15.47 [15.16, 15.80] | 1.60 | 40.63 | 39.03 [38.52, 39.63] |
| tool:syntok:default:syntok-1.4.4 | 20 | 69.93 | 85.38 | 15.45 [15.13, 15.87] | 1.15 | 40.63 | 39.48 [38.97, 40.08] |

Best tool by clean macro: tool:punkt:pretrained:nltk-3.10.4; student beats it on clean (lower bound > 0): True; beats every tool: False.
