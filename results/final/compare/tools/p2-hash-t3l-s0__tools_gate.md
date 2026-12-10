# Tools gate: p2-hash-t3l-s0 (test)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool corrupted | student corrupted | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 88.59 | 87.52 | -1.07 [-1.81, -0.29] | 0.10 | 39.26 | 39.16 [38.34, 40.00] |
| tool:blingfire:default:blingfire-0.1.8 | 81 | 68.36 | 82.30 | 13.94 [13.73, 14.18] | 0.91 | 44.75 | 43.84 [43.60, 44.09] |
| tool:ersatz:default:ersatz-1.0.0 | 8 | 90.79 | 89.87 | -0.92 [-1.28, -0.56] | 0.39 | 43.28 | 42.89 [42.33, 43.46] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 9 | 86.12 | 89.62 | 3.49 [3.09, 3.89] | 50.84 | 45.17 | -5.67 [-6.26, -5.07] |
| tool:punkt:pretrained:nltk-3.10.4 | 19 | 91.36 | 90.39 | -0.97 [-1.20, -0.73] | 0.30 | 44.20 | 43.90 [43.54, 44.26] |
| tool:pysbd:default:pysbd-0.3.4 | 23 | 63.91 | 83.71 | 19.80 [19.02, 20.82] | 0.69 | 48.65 | 47.96 [47.49, 48.49] |
| tool:razdel:default:razdel-0.5.0 | 1 | 85.23 | 81.82 | -3.42 [-4.80, -1.97] | 0.27 | 37.84 | 37.57 [36.31, 38.87] |
| tool:segtok:default:segtok-1.5.11 | 81 | 65.57 | 82.30 | 16.73 [16.50, 16.99] | 3.41 | 44.75 | 41.35 [41.10, 41.61] |
| tool:spacy:sentencizer:spacy-3.8.18 | 55 | 73.88 | 85.06 | 11.18 [10.83, 11.58] | 0.31 | 46.28 | 45.97 [45.66, 46.29] |
| tool:spacy:senter:spacy-3.8.18 | 7 | 90.96 | 89.53 | -1.43 [-1.80, -1.05] | 1.41 | 40.36 | 38.95 [38.32, 39.60] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 81 | 64.74 | 82.30 | 17.56 [17.34, 17.83] | 1.01 | 44.75 | 43.74 [43.50, 43.99] |
| tool:stanza:tokenize:stanza-1.15.1 | 8 | 92.63 | 89.87 | -2.76 [-3.08, -2.45] | 2.31 | 43.28 | 40.97 [40.36, 41.58] |
| tool:syntok:default:syntok-1.4.4 | 81 | 65.35 | 82.30 | 16.95 [16.75, 17.19] | 0.79 | 44.75 | 43.96 [43.72, 44.21] |
| tool:udpipe:tokenize:ufal.udpipe-1.4.0.1 | 8 | 90.83 | 89.87 | -0.96 [-1.28, -0.65] | 2.60 | 43.28 | 40.68 [40.07, 41.28] |

Best tool by clean macro: tool:stanza:tokenize:stanza-1.15.1; student beats it on clean (lower bound > 0): False; beats every tool: False.
