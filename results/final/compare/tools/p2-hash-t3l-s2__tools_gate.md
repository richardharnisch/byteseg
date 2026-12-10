# Tools gate: p2-hash-t3l-s2 (test)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool corrupted | student corrupted | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 88.59 | 87.81 | -0.78 [-1.54, 0.03] | 0.10 | 38.75 | 38.65 [37.82, 39.50] |
| tool:blingfire:default:blingfire-0.1.8 | 81 | 68.36 | 82.14 | 13.78 [13.57, 14.02] | 0.91 | 44.49 | 43.57 [43.31, 43.84] |
| tool:ersatz:default:ersatz-1.0.0 | 8 | 90.79 | 89.71 | -1.08 [-1.45, -0.71] | 0.39 | 42.66 | 42.27 [41.71, 42.82] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 9 | 86.12 | 89.40 | 3.28 [2.88, 3.68] | 50.84 | 44.79 | -6.05 [-6.64, -5.44] |
| tool:punkt:pretrained:nltk-3.10.4 | 19 | 91.36 | 90.18 | -1.18 [-1.41, -0.94] | 0.30 | 44.03 | 43.73 [43.36, 44.09] |
| tool:pysbd:default:pysbd-0.3.4 | 23 | 63.91 | 83.72 | 19.81 [19.06, 20.79] | 0.69 | 48.41 | 47.72 [47.23, 48.25] |
| tool:razdel:default:razdel-0.5.0 | 1 | 85.23 | 82.02 | -3.21 [-4.66, -1.68] | 0.27 | 38.26 | 37.98 [36.72, 39.29] |
| tool:segtok:default:segtok-1.5.11 | 81 | 65.57 | 82.14 | 16.57 [16.34, 16.83] | 3.41 | 44.49 | 41.08 [40.80, 41.35] |
| tool:spacy:sentencizer:spacy-3.8.18 | 55 | 73.88 | 84.94 | 11.05 [10.70, 11.44] | 0.31 | 45.80 | 45.49 [45.15, 45.84] |
| tool:spacy:senter:spacy-3.8.18 | 7 | 90.96 | 89.37 | -1.59 [-1.97, -1.20] | 1.41 | 39.81 | 38.41 [37.78, 39.04] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 81 | 64.74 | 82.14 | 17.40 [17.17, 17.67] | 1.01 | 44.49 | 43.47 [43.20, 43.74] |
| tool:stanza:tokenize:stanza-1.15.1 | 8 | 92.63 | 89.71 | -2.92 [-3.25, -2.59] | 2.31 | 42.66 | 40.35 [39.75, 40.95] |
| tool:syntok:default:syntok-1.4.4 | 81 | 65.35 | 82.14 | 16.79 [16.58, 17.03] | 0.79 | 44.49 | 43.69 [43.43, 43.96] |
| tool:udpipe:tokenize:ufal.udpipe-1.4.0.1 | 8 | 90.83 | 89.71 | -1.12 [-1.45, -0.79] | 2.60 | 42.66 | 40.06 [39.48, 40.67] |

Best tool by clean macro: tool:stanza:tokenize:stanza-1.15.1; student beats it on clean (lower bound > 0): False; beats every tool: False.
