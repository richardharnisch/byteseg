# Tools gate: byte-4x-t3l (dev, D34)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool sacrene | student sacrene | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 78.69 | 76.20 | -2.49 [-4.78, 0.01] | 0.00 | 5.40 | 5.40 [3.89, 7.05] |
| tool:blingfire:default:blingfire-0.1.8 | 20 | 77.18 | 82.74 | 5.56 [5.30, 5.85] | 1.27 | 18.47 | 17.20 [16.85, 17.56] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 6 | 81.18 | 86.04 | 4.86 [4.17, 5.50] | 49.91 | 7.93 | -41.98 [-43.13, -40.85] |
| tool:punkt:pretrained:nltk-3.10.4 | 10 | 87.53 | 89.48 | 1.95 [1.59, 2.32] | 0.24 | 6.89 | 6.64 [6.14, 7.17] |
| tool:pysbd:default:pysbd-0.3.4 | 13 | 66.44 | 84.20 | 17.77 [16.82, 18.82] | 0.77 | 14.37 | 13.60 [13.20, 14.02] |
| tool:razdel:default:razdel-0.5.0 | 1 | 48.15 | 58.60 | 10.45 [7.16, 14.00] | 0.00 | 6.95 | 6.95 [4.01, 10.15] |
| tool:segtok:default:segtok-1.5.11 | 20 | 67.71 | 82.74 | 15.02 [14.74, 15.35] | 3.74 | 18.47 | 14.73 [14.43, 15.05] |
| tool:spacy:sentencizer:spacy-3.8.18 | 16 | 81.86 | 86.02 | 4.16 [3.75, 4.63] | 0.47 | 15.11 | 14.64 [14.24, 15.05] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 20 | 69.91 | 82.74 | 12.83 [12.50, 13.14] | 1.60 | 18.47 | 16.86 [16.51, 17.23] |
| tool:syntok:default:syntok-1.4.4 | 20 | 69.93 | 82.74 | 12.81 [12.56, 13.12] | 1.15 | 18.47 | 17.32 [16.97, 17.68] |

Best tool by clean macro: tool:punkt:pretrained:nltk-3.10.4; student beats it on clean (lower bound > 0): True; beats every tool: False.
