# Tools gate: byte-4x-t12l (dev, D34)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool sacrene | student sacrene | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 78.69 | 76.09 | -2.60 [-4.83, -0.18] | 0.00 | 4.62 | 4.62 [3.11, 6.29] |
| tool:blingfire:default:blingfire-0.1.8 | 20 | 77.18 | 82.53 | 5.34 [5.10, 5.64] | 1.27 | 17.28 | 16.01 [15.68, 16.35] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 6 | 81.18 | 85.84 | 4.66 [3.96, 5.30] | 49.91 | 6.47 | -43.44 [-44.57, -42.31] |
| tool:punkt:pretrained:nltk-3.10.4 | 10 | 87.53 | 89.34 | 1.82 [1.48, 2.18] | 0.24 | 5.57 | 5.32 [4.87, 5.78] |
| tool:pysbd:default:pysbd-0.3.4 | 13 | 66.44 | 84.13 | 17.69 [16.76, 18.74] | 0.77 | 13.22 | 12.45 [12.09, 12.82] |
| tool:razdel:default:razdel-0.5.0 | 1 | 48.15 | 58.57 | 10.41 [7.49, 13.69] | 0.00 | 6.42 | 6.42 [3.58, 9.73] |
| tool:segtok:default:segtok-1.5.11 | 20 | 67.71 | 82.53 | 14.81 [14.53, 15.15] | 3.74 | 17.28 | 13.54 [13.26, 13.85] |
| tool:spacy:sentencizer:spacy-3.8.18 | 16 | 81.86 | 86.00 | 4.14 [3.73, 4.61] | 0.47 | 13.78 | 13.32 [12.93, 13.70] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 20 | 69.91 | 82.53 | 12.62 [12.30, 12.92] | 1.60 | 17.28 | 15.68 [15.35, 16.02] |
| tool:syntok:default:syntok-1.4.4 | 20 | 69.93 | 82.53 | 12.60 [12.34, 12.91] | 1.15 | 17.28 | 16.13 [15.80, 16.47] |

Best tool by clean macro: tool:punkt:pretrained:nltk-3.10.4; student beats it on clean (lower bound > 0): True; beats every tool: False.
