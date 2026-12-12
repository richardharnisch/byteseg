# Tools gate: final-cleanonly48k-s0 (test)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool corrupted | student corrupted | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:anyseg:default:anyseg-0.5.0 | 2 | 88.59 | 91.69 | 3.10 [2.40, 3.85] | 0.10 | 38.30 | 38.21 [37.49, 38.98] |
| tool:blingfire:default:blingfire-0.1.8 | 81 | 68.36 | 85.22 | 16.86 [16.65, 17.09] | 0.91 | 45.25 | 44.34 [44.12, 44.58] |
| tool:ersatz:default:ersatz-1.0.0 | 8 | 90.79 | 93.06 | 2.27 [1.94, 2.59] | 0.39 | 42.25 | 41.85 [41.36, 42.38] |
| tool:nnsplit:default:nnsplit-0.5.9-post0 | 9 | 86.12 | 92.62 | 6.50 [6.12, 6.88] | 50.84 | 44.06 | -6.78 [-7.37, -6.17] |
| tool:punkt:pretrained:nltk-3.10.4 | 19 | 91.36 | 93.03 | 1.67 [1.45, 1.88] | 0.30 | 43.47 | 43.16 [42.84, 43.51] |
| tool:pysbd:default:pysbd-0.3.4 | 23 | 63.91 | 86.33 | 22.42 [21.66, 23.41] | 0.69 | 47.55 | 46.86 [46.41, 47.35] |
| tool:razdel:default:razdel-0.5.0 | 1 | 85.23 | 87.56 | 2.33 [0.99, 3.77] | 0.27 | 36.16 | 35.89 [34.79, 37.06] |
| tool:segtok:default:segtok-1.5.11 | 81 | 65.57 | 85.22 | 19.65 [19.42, 19.90] | 3.41 | 45.25 | 41.85 [41.61, 42.09] |
| tool:spacy:sentencizer:spacy-3.8.18 | 55 | 73.88 | 87.96 | 14.08 [13.72, 14.47] | 0.31 | 45.99 | 45.68 [45.41, 45.98] |
| tool:spacy:senter:spacy-3.8.18 | 7 | 90.96 | 92.76 | 1.80 [1.46, 2.15] | 1.41 | 39.51 | 38.10 [37.54, 38.69] |
| tool:spacy:xx_sent_ud:spacy-3.8.18 | 81 | 64.74 | 85.22 | 20.48 [20.25, 20.74] | 1.01 | 45.25 | 44.24 [44.02, 44.48] |
| tool:stanza:tokenize:stanza-1.15.1 | 8 | 92.63 | 93.06 | 0.43 [0.15, 0.70] | 2.31 | 42.25 | 39.93 [39.38, 40.50] |
| tool:syntok:default:syntok-1.4.4 | 81 | 65.35 | 85.22 | 19.87 [19.66, 20.10] | 0.79 | 45.25 | 44.46 [44.24, 44.70] |
| tool:udpipe:tokenize:ufal.udpipe-1.4.0.1 | 8 | 90.83 | 93.06 | 2.23 [1.94, 2.51] | 2.60 | 42.25 | 39.64 [39.10, 40.21] |

Best tool by clean macro: tool:stanza:tokenize:stanza-1.15.1; student beats it on clean (lower bound > 0): True; beats every tool: True.
