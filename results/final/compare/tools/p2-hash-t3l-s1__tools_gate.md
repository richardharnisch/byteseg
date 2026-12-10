# Tools gate: p2-hash-t3l-s1 (test)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool corrupted | student corrupted | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 88.59 | 86.72 | -1.87 [-2.66, -1.04] | 0.10 | 38.45 | 38.35 [37.56, 39.17] |
| tool:blingfire:default:blingfire-0.1.8 | 81 | 68.36 | 81.64 | 13.28 [13.07, 13.53] | 0.91 | 44.93 | 44.01 [43.79, 44.26] |
| tool:ersatz:default:ersatz-1.0.0 | 8 | 90.79 | 89.01 | -1.78 [-2.17, -1.39] | 0.39 | 42.36 | 41.96 [41.46, 42.49] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 9 | 86.12 | 88.61 | 2.49 [2.06, 2.90] | 50.84 | 43.98 | -6.86 [-7.46, -6.25] |
| tool:punkt:pretrained:nltk-3.10.4 | 19 | 91.36 | 89.62 | -1.74 [-1.98, -1.49] | 0.30 | 43.79 | 43.49 [43.16, 43.83] |
| tool:pysbd:default:pysbd-0.3.4 | 23 | 63.91 | 82.98 | 19.08 [18.31, 20.08] | 0.69 | 48.19 | 47.50 [47.03, 48.04] |
| tool:razdel:default:razdel-0.5.0 | 1 | 85.23 | 80.12 | -5.11 [-6.60, -3.54] | 0.27 | 37.16 | 36.89 [35.65, 38.19] |
| tool:segtok:default:segtok-1.5.11 | 81 | 65.57 | 81.64 | 16.07 [15.84, 16.34] | 3.41 | 44.93 | 41.52 [41.28, 41.78] |
| tool:spacy:sentencizer:spacy-3.8.18 | 55 | 73.88 | 84.35 | 10.47 [10.11, 10.88] | 0.31 | 45.95 | 45.64 [45.34, 45.95] |
| tool:spacy:senter:spacy-3.8.18 | 7 | 90.96 | 88.65 | -2.31 [-2.71, -1.89] | 1.41 | 39.48 | 38.07 [37.51, 38.67] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 81 | 64.74 | 81.64 | 16.90 [16.67, 17.18] | 1.01 | 44.93 | 43.91 [43.68, 44.16] |
| tool:stanza:tokenize:stanza-1.15.1 | 8 | 92.63 | 89.01 | -3.62 [-3.97, -3.27] | 2.31 | 42.36 | 40.04 [39.50, 40.61] |
| tool:syntok:default:syntok-1.4.4 | 81 | 65.35 | 81.64 | 16.29 [16.08, 16.54] | 0.79 | 44.93 | 44.14 [43.91, 44.39] |
| tool:udpipe:tokenize:ufal.udpipe-1.4.0.1 | 8 | 90.83 | 89.01 | -1.82 [-2.16, -1.48] | 2.60 | 42.36 | 39.75 [39.20, 40.32] |

Best tool by clean macro: tool:stanza:tokenize:stanza-1.15.1; student beats it on clean (lower bound > 0): False; beats every tool: False.
