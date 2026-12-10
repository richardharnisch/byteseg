# Tools gate: p2-hash-t3l-s0-dev20 (dev, D34)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool sacrene | student sacrene | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 78.69 | 74.38 | -4.31 [-6.80, -1.52] | 0.00 | 37.42 | 37.42 [35.94, 38.91] |
| tool:blingfire:default:blingfire-0.1.8 | 20 | 77.18 | 83.45 | 6.27 [5.93, 6.81] | 1.27 | 48.71 | 47.44 [47.04, 48.25] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 6 | 81.18 | 84.57 | 3.39 [2.64, 4.11] | 49.91 | 43.63 | -6.28 [-7.22, -5.36] |
| tool:punkt:pretrained:nltk-3.10.4 | 10 | 87.53 | 87.86 | 0.34 [-0.25, 0.97] | 0.24 | 43.44 | 43.19 [42.58, 43.82] |
| tool:pysbd:default:pysbd-0.3.4 | 13 | 66.44 | 82.80 | 16.36 [15.44, 17.65] | 0.77 | 45.32 | 44.55 [44.04, 45.67] |
| tool:razdel:default:razdel-0.5.0 | 1 | 48.15 | 57.80 | 9.65 [4.15, 15.52] | 0.00 | 35.66 | 35.66 [33.06, 38.33] |
| tool:segtok:default:segtok-1.5.11 | 20 | 67.71 | 83.45 | 15.73 [15.35, 16.33] | 3.74 | 48.71 | 44.97 [44.53, 45.82] |
| tool:spacy:sentencizer:spacy-3.8.18 | 16 | 81.86 | 84.26 | 2.40 [1.94, 3.13] | 0.47 | 46.06 | 45.59 [45.11, 46.56] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 20 | 69.91 | 83.45 | 13.54 [13.21, 14.02] | 1.60 | 48.71 | 47.11 [46.70, 47.91] |
| tool:syntok:default:syntok-1.4.4 | 20 | 69.93 | 83.45 | 13.52 [13.17, 14.09] | 1.15 | 48.71 | 47.56 [47.16, 48.36] |

Best tool by clean macro: tool:punkt:pretrained:nltk-3.10.4; student beats it on clean (lower bound > 0): False; beats every tool: False.
