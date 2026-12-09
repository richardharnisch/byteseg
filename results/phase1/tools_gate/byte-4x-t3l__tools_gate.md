# Tools gate: byte-4x-t3l (dev, D34)

Student minus tool, macro F1 x 100 over the languages the tool supports, paired block bootstrap 95% CI.

| tool | langs | tool clean | student clean | diff [95% CI] | tool sacrene | student sacrene | diff [95% CI] |
|---|---|---|---|---|---|---|---|
| tool:blingfire:default:blingfire-0.1.8 | 20 | 77.18 | 82.74 | 5.56 [5.30, 5.85] | 1.27 | 18.47 | 17.20 [16.85, 17.56] |
| tool:punkt:pretrained:nltk-3.10.4 | 10 | 87.53 | 89.48 | 1.95 [1.59, 2.32] | 0.24 | 6.89 | 6.64 [6.14, 7.17] |

Best tool by clean macro: tool:punkt:pretrained:nltk-3.10.4; student beats it on clean (lower bound > 0): True; beats every tool: True.
