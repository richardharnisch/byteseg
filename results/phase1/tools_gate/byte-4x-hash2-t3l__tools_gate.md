# Tools gate: byte-4x-hash2-t3l (dev, D34)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool sacrene | student sacrene | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 78.69 | 80.18 | 1.49 [-0.36, 3.62] | 0.00 | 25.89 | 25.89 [23.84, 27.88] |
| tool:blingfire:default:blingfire-0.1.8 | 20 | 77.18 | 85.33 | 8.14 [7.84, 8.51] | 1.27 | 38.43 | 37.16 [36.63, 37.77] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 6 | 81.18 | 88.17 | 6.99 [6.36, 7.58] | 49.91 | 33.28 | -16.63 [-17.86, -15.44] |
| tool:punkt:pretrained:nltk-3.10.4 | 10 | 87.53 | 91.48 | 3.96 [3.52, 4.43] | 0.24 | 31.99 | 31.74 [30.91, 32.54] |
| tool:pysbd:default:pysbd-0.3.4 | 13 | 66.44 | 86.00 | 19.56 [18.61, 20.65] | 0.77 | 35.36 | 34.59 [33.95, 35.36] |
| tool:razdel:default:razdel-0.5.0 | 1 | 48.15 | 65.83 | 17.68 [13.66, 22.07] | 0.00 | 27.78 | 27.78 [24.08, 31.52] |
| tool:segtok:default:segtok-1.5.11 | 20 | 67.71 | 85.33 | 17.61 [17.25, 18.05] | 3.74 | 38.43 | 34.69 [34.14, 35.32] |
| tool:spacy:sentencizer:spacy-3.8.18 | 16 | 81.86 | 87.48 | 5.62 [5.15, 6.21] | 0.47 | 36.27 | 35.80 [35.19, 36.49] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 20 | 69.91 | 85.33 | 15.42 [15.09, 15.74] | 1.60 | 38.43 | 36.83 [36.30, 37.43] |
| tool:syntok:default:syntok-1.4.4 | 20 | 69.93 | 85.33 | 15.39 [15.07, 15.80] | 1.15 | 38.43 | 37.28 [36.75, 37.88] |

Best tool by clean macro: tool:punkt:pretrained:nltk-3.10.4; student beats it on clean (lower bound > 0): True; beats every tool: False.
