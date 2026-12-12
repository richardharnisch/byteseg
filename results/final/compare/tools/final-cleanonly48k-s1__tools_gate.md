# Tools gate: final-cleanonly48k-s1 (test)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool corrupted | student corrupted | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 88.59 | 91.59 | 3.00 [2.31, 3.72] | 0.10 | 38.45 | 38.35 [37.56, 39.17] |
| tool:blingfire:default:blingfire-0.1.8 | 81 | 68.36 | 85.09 | 16.73 [16.53, 16.96] | 0.91 | 44.74 | 43.83 [43.60, 44.07] |
| tool:ersatz:default:ersatz-1.0.0 | 8 | 90.79 | 93.10 | 2.31 [2.00, 2.62] | 0.39 | 42.36 | 41.96 [41.46, 42.49] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 9 | 86.12 | 92.52 | 6.40 [6.02, 6.77] | 50.84 | 43.98 | -6.86 [-7.46, -6.25] |
| tool:punkt:pretrained:nltk-3.10.4 | 19 | 91.36 | 92.99 | 1.63 [1.42, 1.83] | 0.30 | 43.79 | 43.49 [43.16, 43.83] |
| tool:pysbd:default:pysbd-0.3.4 | 23 | 63.91 | 86.07 | 22.16 [21.39, 23.17] | 0.69 | 47.60 | 46.91 [46.43, 47.46] |
| tool:razdel:default:razdel-0.5.0 | 1 | 85.23 | 87.40 | 2.17 [0.83, 3.57] | 0.27 | 37.16 | 36.89 [35.65, 38.19] |
| tool:segtok:default:segtok-1.5.11 | 81 | 65.57 | 85.09 | 19.52 [19.29, 19.77] | 3.41 | 44.74 | 41.33 [41.09, 41.59] |
| tool:spacy:sentencizer:spacy-3.8.18 | 55 | 73.88 | 87.69 | 13.81 [13.46, 14.20] | 0.31 | 45.70 | 45.39 [45.09, 45.71] |
| tool:spacy:senter:spacy-3.8.18 | 7 | 90.96 | 92.82 | 1.86 [1.53, 2.18] | 1.41 | 39.48 | 38.07 [37.51, 38.67] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 81 | 64.74 | 85.09 | 20.35 [20.12, 20.61] | 1.01 | 44.74 | 43.72 [43.49, 43.97] |
| tool:stanza:tokenize:stanza-1.15.1 | 8 | 92.63 | 93.10 | 0.47 [0.21, 0.73] | 2.31 | 42.36 | 40.04 [39.50, 40.61] |
| tool:syntok:default:syntok-1.4.4 | 81 | 65.35 | 85.09 | 19.74 [19.53, 19.97] | 0.79 | 44.74 | 43.95 [43.72, 44.19] |
| tool:udpipe:tokenize:ufal.udpipe-1.4.0.1 | 8 | 90.83 | 93.10 | 2.27 [2.01, 2.53] | 2.60 | 42.36 | 39.75 [39.20, 40.32] |

Best tool by clean macro: tool:stanza:tokenize:stanza-1.15.1; student beats it on clean (lower bound > 0): True; beats every tool: True.
