# Tools gate: final-cleanonly48k-s2 (dev, D34)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool sacrene | student sacrene | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 86.91 | 88.31 | 1.40 [0.52, 2.35] | 0.02 | 36.98 | 36.96 [36.19, 37.75] |
| tool:blingfire:default:blingfire-0.1.8 | 80 | 68.69 | 84.97 | 16.29 [15.99, 16.66] | 1.09 | 45.21 | 44.12 [43.84, 44.55] |
| tool:punkt:pretrained:nltk-3.10.4 | 19 | 91.06 | 92.50 | 1.44 [1.23, 1.65] | 0.23 | 42.46 | 42.23 [41.92, 42.55] |
| tool:razdel:default:razdel-0.5.0 | 1 | 75.78 | 82.44 | 6.66 [4.76, 8.66] | 0.08 | 36.27 | 36.19 [35.21, 37.21] |
| tool:segtok:default:segtok-1.5.11 | 81 | 66.41 | 85.00 | 18.59 [18.30, 18.96] | 3.58 | 45.05 | 41.48 [41.20, 41.90] |
| tool:spacy:sentencizer:spacy-3.8.18 | 55 | 73.57 | 86.80 | 13.24 [12.93, 13.58] | 0.31 | 45.14 | 44.83 [44.58, 45.23] |
| tool:spacy:senter:spacy-3.8.18 | 7 | 89.77 | 91.48 | 1.72 [1.32, 2.12] | 1.59 | 39.00 | 37.41 [36.91, 37.92] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 81 | 65.38 | 85.00 | 19.63 [19.32, 20.00] | 1.20 | 45.05 | 43.86 [43.58, 44.29] |
| tool:syntok:default:syntok-1.4.4 | 81 | 65.95 | 85.00 | 19.06 [18.76, 19.44] | 0.90 | 45.05 | 44.16 [43.88, 44.59] |
| tool:udpipe:tokenize:ufal.udpipe-1.4.0.1 | 8 | 90.60 | 91.90 | 1.29 [1.02, 1.59] | 2.44 | 41.18 | 38.73 [38.25, 39.25] |

Best tool by clean macro: tool:punkt:pretrained:nltk-3.10.4; student beats it on clean (lower bound > 0): True; beats every tool: True.
