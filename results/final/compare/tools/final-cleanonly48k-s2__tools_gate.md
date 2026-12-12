# Tools gate: final-cleanonly48k-s2 (test)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool corrupted | student corrupted | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 88.59 | 91.71 | 3.13 [2.43, 3.86] | 0.10 | 37.75 | 37.65 [36.91, 38.42] |
| tool:blingfire:default:blingfire-0.1.8 | 81 | 68.36 | 85.14 | 16.78 [16.58, 17.01] | 0.91 | 45.25 | 44.34 [44.11, 44.59] |
| tool:ersatz:default:ersatz-1.0.0 | 8 | 90.79 | 93.12 | 2.33 [2.00, 2.66] | 0.39 | 41.81 | 41.41 [40.93, 41.91] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 9 | 86.12 | 92.61 | 6.49 [6.10, 6.87] | 50.84 | 43.73 | -7.11 [-7.70, -6.52] |
| tool:punkt:pretrained:nltk-3.10.4 | 19 | 91.36 | 93.04 | 1.68 [1.47, 1.90] | 0.30 | 43.34 | 43.04 [42.72, 43.39] |
| tool:pysbd:default:pysbd-0.3.4 | 23 | 63.91 | 86.07 | 22.16 [21.42, 23.15] | 0.69 | 47.92 | 47.23 [46.77, 47.75] |
| tool:razdel:default:razdel-0.5.0 | 1 | 85.23 | 87.65 | 2.42 [1.08, 3.86] | 0.27 | 36.54 | 36.27 [35.12, 37.44] |
| tool:segtok:default:segtok-1.5.11 | 81 | 65.57 | 85.14 | 19.57 [19.34, 19.83] | 3.41 | 45.25 | 41.85 [41.60, 42.11] |
| tool:spacy:sentencizer:spacy-3.8.18 | 55 | 73.88 | 87.83 | 13.95 [13.61, 14.32] | 0.31 | 45.85 | 45.54 [45.26, 45.86] |
| tool:spacy:senter:spacy-3.8.18 | 7 | 90.96 | 92.81 | 1.85 [1.51, 2.19] | 1.41 | 39.14 | 37.73 [37.19, 38.31] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 81 | 64.74 | 85.14 | 20.40 [20.18, 20.66] | 1.01 | 45.25 | 44.24 [44.00, 44.49] |
| tool:stanza:tokenize:stanza-1.15.1 | 8 | 92.63 | 93.12 | 0.49 [0.21, 0.76] | 2.31 | 41.81 | 39.49 [38.96, 40.04] |
| tool:syntok:default:syntok-1.4.4 | 81 | 65.35 | 85.14 | 19.79 [19.59, 20.02] | 0.79 | 45.25 | 44.46 [44.23, 44.71] |
| tool:udpipe:tokenize:ufal.udpipe-1.4.0.1 | 8 | 90.83 | 93.12 | 2.29 [2.01, 2.57] | 2.60 | 41.81 | 39.20 [38.68, 39.76] |

Best tool by clean macro: tool:stanza:tokenize:stanza-1.15.1; student beats it on clean (lower bound > 0): True; beats every tool: True.
