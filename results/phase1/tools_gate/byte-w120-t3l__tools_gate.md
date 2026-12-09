# Tools gate: byte-w120-t3l (dev, D34)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool sacrene | student sacrene | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 78.69 | 76.39 | -2.30 [-4.74, 0.28] | 0.00 | 4.99 | 4.99 [3.51, 6.57] |
| tool:blingfire:default:blingfire-0.1.8 | 20 | 77.18 | 82.86 | 5.67 [5.41, 5.97] | 1.27 | 18.06 | 16.79 [16.42, 17.17] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 6 | 81.18 | 86.21 | 5.03 [4.31, 5.70] | 49.91 | 8.81 | -41.10 [-42.23, -39.96] |
| tool:punkt:pretrained:nltk-3.10.4 | 10 | 87.53 | 89.76 | 2.23 [1.86, 2.62] | 0.24 | 7.17 | 6.93 [6.39, 7.47] |
| tool:pysbd:default:pysbd-0.3.4 | 13 | 66.44 | 84.47 | 18.04 [17.09, 19.09] | 0.77 | 13.59 | 12.83 [12.40, 13.28] |
| tool:razdel:default:razdel-0.5.0 | 1 | 48.15 | 58.84 | 10.69 [7.46, 14.24] | 0.00 | 7.18 | 7.18 [4.40, 10.32] |
| tool:segtok:default:segtok-1.5.11 | 20 | 67.71 | 82.86 | 15.14 [14.84, 15.48] | 3.74 | 18.06 | 14.32 [13.97, 14.69] |
| tool:spacy:sentencizer:spacy-3.8.18 | 16 | 81.86 | 86.31 | 4.45 [4.02, 4.92] | 0.47 | 14.80 | 14.33 [13.91, 14.76] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 20 | 69.91 | 82.86 | 12.95 [12.61, 13.26] | 1.60 | 18.06 | 16.46 [16.08, 16.85] |
| tool:syntok:default:syntok-1.4.4 | 20 | 69.93 | 82.86 | 12.93 [12.65, 13.25] | 1.15 | 18.06 | 16.91 [16.54, 17.29] |

Best tool by clean macro: tool:punkt:pretrained:nltk-3.10.4; student beats it on clean (lower bound > 0): True; beats every tool: False.
