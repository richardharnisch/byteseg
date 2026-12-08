# distill0 evaluation tables, dev split (nonpara macro F1, thr 0.25)

## bench_s256 (arms: A0, A1, A2)

### clean

| arm | macro F1 | 95% CI |
|---|---:|---|
| A0 | 97.14 | [92.57, 97.92] |
| A1 | 96.91 | [92.72, 97.71] |
| A2 | 96.94 | [93.08, 97.72] |

| pair | delta | 95% CI | P(delta<=0) |
|---|---:|---|---:|
| A1-A0 | -0.23 | [-0.46, 0.36] | 0.7931 |
| A2-A0 | -0.21 | [-0.45, 0.83] | 0.7387 |
| A1-A2 | -0.02 | [-0.51, 0.06] | 0.7610 |

### nopunct_all_lower

| arm | macro F1 | 95% CI |
|---|---:|---|
| A0 | 53.08 | [48.09, 54.55] |
| A1 | 54.08 | [48.89, 55.64] |
| A2 | 54.87 | [49.26, 56.44] |

| pair | delta | 95% CI | P(delta<=0) |
|---|---:|---|---:|
| A1-A0 | 1.00 | [-0.28, 2.05] | 0.0625 |
| A2-A0 | 1.79 | [0.10, 2.80] | 0.0184 |
| A1-A2 | -0.79 | [-1.69, 0.53] | 0.8603 |

### oracle-threshold diagnostic (macro)

| variant | A0 | A1 | A2 |
|---|---:|---:|---:|
| clean | 98.01 | 98.10 | 98.07 |
| nopunct_all_lower | 55.95 | 57.40 | 57.86 |

### per-set nonpara F1

| set | A0 | A1 | A2 |
|---|---:|---:|---:|
| English-EWT__clean | 93.02 | 93.57 | 93.57 |
| French-GSD__clean | 97.89 | 97.89 | 97.89 |
| German-GSD__clean | 96.59 | 96.21 | 96.21 |
| Hindi-HDTB__clean | 98.67 | 98.67 | 98.67 |
| Italian-ISDT__clean | 93.03 | 92.57 | 92.57 |
| Korean-Kaist__clean | 99.62 | 99.87 | 99.87 |
| Polish-PDB__clean | 99.68 | 99.68 | 99.68 |
| Russian-SynTagRus__clean | 96.42 | 94.60 | 94.60 |
| Spanish-AnCora__clean | 99.15 | 98.71 | 98.71 |
| Turkish-IMST__clean | 97.35 | 97.36 | 97.59 |
| English-EWT__nopunct_all_lower | 33.86 | 35.06 | 37.43 |
| French-GSD__nopunct_all_lower | 48.63 | 50.79 | 41.67 |
| German-GSD__nopunct_all_lower | 54.21 | 54.62 | 57.61 |
| Hindi-HDTB__nopunct_all_lower | 87.43 | 87.80 | 87.87 |
| Italian-ISDT__nopunct_all_lower | 31.91 | 31.12 | 35.91 |
| Korean-Kaist__nopunct_all_lower | 98.51 | 98.77 | 98.64 |
| Polish-PDB__nopunct_all_lower | 60.31 | 61.51 | 61.95 |
| Russian-SynTagRus__nopunct_all_lower | 28.46 | 31.83 | 34.98 |
| Spanish-AnCora__nopunct_all_lower | 32.56 | 34.45 | 34.55 |
| Turkish-IMST__nopunct_all_lower | 54.90 | 54.83 | 58.11 |

### gate verdict (D1)

- verdict: **FAIL** - noisy gain +1.00 points (< +5)
- noisy (nopunct_all_lower): A0 53.08 -> A1 54.08 (gain +1.00 points; PASS needs >= +10, FAIL < +5)
- clean: A0 97.14 -> A1 96.91 (delta -0.23 points; PASS needs >= -0.3)
- D1 (docs/STATUS.md): PASS if A1 noisy dev F1 >= A0 + 10 points and A1 clean dev F1 >= A0 - 0.3 points; FAIL if the noisy gain < 5 points; else CONTINUE

## bench_s64 (arms: A0, A1, A2)

### clean

| arm | macro F1 | 95% CI |
|---|---:|---|
| A0 | 97.21 | [92.62, 97.98] |
| A1 | 96.94 | [92.73, 97.74] |
| A2 | 96.94 | [93.08, 97.73] |

| pair | delta | 95% CI | P(delta<=0) |
|---|---:|---|---:|
| A1-A0 | -0.26 | [-0.49, 0.31] | 0.8269 |
| A2-A0 | -0.26 | [-0.49, 0.79] | 0.7609 |
| A1-A2 | 0.00 | [-0.51, 0.09] | 0.6317 |

### nopunct_all_lower

| arm | macro F1 | 95% CI |
|---|---:|---|
| A0 | 53.61 | [48.46, 55.10] |
| A1 | 54.07 | [48.86, 55.61] |
| A2 | 54.91 | [49.33, 56.50] |

| pair | delta | 95% CI | P(delta<=0) |
|---|---:|---|---:|
| A1-A0 | 0.46 | [-0.73, 1.49] | 0.2261 |
| A2-A0 | 1.30 | [-0.31, 2.44] | 0.0611 |
| A1-A2 | -0.84 | [-1.77, 0.38] | 0.8962 |

### per-set nonpara F1

| set | A0 | A1 | A2 |
|---|---:|---:|---:|
| English-EWT__clean | 92.75 | 93.57 | 93.57 |
| French-GSD__clean | 97.89 | 97.89 | 97.89 |
| German-GSD__clean | 96.59 | 96.21 | 96.21 |
| Hindi-HDTB__clean | 98.67 | 98.67 | 98.67 |
| Italian-ISDT__clean | 93.03 | 92.35 | 92.35 |
| Korean-Kaist__clean | 99.87 | 99.87 | 99.87 |
| Polish-PDB__clean | 99.68 | 99.68 | 99.68 |
| Russian-SynTagRus__clean | 96.10 | 94.90 | 94.90 |
| Spanish-AnCora__clean | 100.00 | 98.71 | 98.71 |
| Turkish-IMST__clean | 97.47 | 97.59 | 97.59 |
| English-EWT__nopunct_all_lower | 33.52 | 33.92 | 38.23 |
| French-GSD__nopunct_all_lower | 49.46 | 50.83 | 42.19 |
| German-GSD__nopunct_all_lower | 57.08 | 56.45 | 56.80 |
| Hindi-HDTB__nopunct_all_lower | 87.50 | 87.40 | 88.05 |
| Italian-ISDT__nopunct_all_lower | 34.88 | 33.92 | 37.02 |
| Korean-Kaist__nopunct_all_lower | 98.76 | 98.77 | 98.77 |
| Polish-PDB__nopunct_all_lower | 60.93 | 62.73 | 62.82 |
| Russian-SynTagRus__nopunct_all_lower | 25.40 | 28.47 | 35.10 |
| Spanish-AnCora__nopunct_all_lower | 32.54 | 33.00 | 32.12 |
| Turkish-IMST__nopunct_all_lower | 56.06 | 55.26 | 58.05 |

### gate verdict (D1)

- verdict: **FAIL** - noisy gain +0.46 points (< +5)
- noisy (nopunct_all_lower): A0 53.61 -> A1 54.07 (gain +0.46 points; PASS needs >= +10, FAIL < +5)
- clean: A0 97.21 -> A1 96.94 (delta -0.26 points; PASS needs >= -0.3)
- D1 (docs/STATUS.md): PASS if A1 noisy dev F1 >= A0 + 10 points and A1 clean dev F1 >= A0 - 0.3 points; FAIL if the noisy gain < 5 points; else CONTINUE

## full_s256 (arms: A0, A1, A2)

### clean

| arm | macro F1 | 95% CI |
|---|---:|---|
| A0 | 96.96 | [96.22, 97.37] |
| A1 | 96.44 | [95.71, 96.90] |
| A2 | 96.48 | [95.75, 96.94] |

| pair | delta | 95% CI | P(delta<=0) |
|---|---:|---|---:|
| A1-A0 | -0.52 | [-0.68, -0.35] | 0.9988 |
| A2-A0 | -0.48 | [-0.65, -0.29] | 0.9927 |
| A1-A2 | -0.04 | [-0.10, 0.01] | 0.9387 |

### nopunct_all_lower

| arm | macro F1 | 95% CI |
|---|---:|---|
| A0 | 50.91 | [48.78, 53.22] |
| A1 | 53.79 | [51.57, 55.84] |
| A2 | 52.90 | [50.73, 54.70] |

| pair | delta | 95% CI | P(delta<=0) |
|---|---:|---|---:|
| A1-A0 | 2.88 | [2.30, 3.35] | 0.0000 |
| A2-A0 | 1.99 | [1.16, 2.46] | 0.0000 |
| A1-A2 | 0.89 | [0.45, 1.45] | 0.0001 |

### per-set nonpara F1

| set | A0 | A1 | A2 |
|---|---:|---:|---:|
| English-EWT__clean | 87.56 | 87.65 | 87.67 |
| French-GSD__clean | 97.91 | 97.88 | 97.88 |
| German-GSD__clean | 97.94 | 97.57 | 97.57 |
| Hindi-HDTB__clean | 99.49 | 98.80 | 98.89 |
| Italian-ISDT__clean | 96.64 | 96.05 | 96.14 |
| Korean-Kaist__clean | 99.78 | 99.90 | 99.88 |
| Polish-PDB__clean | 97.89 | 96.10 | 96.18 |
| Russian-SynTagRus__clean | 98.41 | 97.55 | 97.69 |
| Spanish-AnCora__clean | 97.22 | 96.78 | 96.78 |
| Turkish-IMST__clean | 96.73 | 96.09 | 96.09 |
| English-EWT__nopunct_all_lower | 40.65 | 43.08 | 44.08 |
| French-GSD__nopunct_all_lower | 42.59 | 48.25 | 34.53 |
| German-GSD__nopunct_all_lower | 51.99 | 52.83 | 54.75 |
| Hindi-HDTB__nopunct_all_lower | 86.10 | 88.21 | 87.90 |
| Italian-ISDT__nopunct_all_lower | 37.53 | 36.76 | 39.38 |
| Korean-Kaist__nopunct_all_lower | 97.60 | 97.52 | 97.44 |
| Polish-PDB__nopunct_all_lower | 39.33 | 41.92 | 43.84 |
| Russian-SynTagRus__nopunct_all_lower | 32.88 | 41.09 | 41.62 |
| Spanish-AnCora__nopunct_all_lower | 30.78 | 38.60 | 33.93 |
| Turkish-IMST__nopunct_all_lower | 49.67 | 49.67 | 51.51 |

## full_s64 (arms: A0, A1, A2)

### clean

| arm | macro F1 | 95% CI |
|---|---:|---|
| A0 | 97.02 | [96.29, 97.43] |
| A1 | 96.45 | [95.67, 96.95] |
| A2 | 96.47 | [95.73, 96.96] |

| pair | delta | 95% CI | P(delta<=0) |
|---|---:|---|---:|
| A1-A0 | -0.57 | [-0.79, -0.36] | 0.9991 |
| A2-A0 | -0.55 | [-0.78, -0.32] | 0.9934 |
| A1-A2 | -0.02 | [-0.09, 0.03] | 0.7706 |

### nopunct_all_lower

| arm | macro F1 | 95% CI |
|---|---:|---|
| A0 | 51.21 | [49.02, 53.44] |
| A1 | 54.07 | [51.80, 56.14] |
| A2 | 52.82 | [50.61, 54.66] |

| pair | delta | 95% CI | P(delta<=0) |
|---|---:|---|---:|
| A1-A0 | 2.86 | [2.32, 3.32] | 0.0000 |
| A2-A0 | 1.61 | [0.92, 2.05] | 0.0001 |
| A1-A2 | 1.25 | [0.81, 1.77] | 0.0000 |

### per-set nonpara F1

| set | A0 | A1 | A2 |
|---|---:|---:|---:|
| English-EWT__clean | 87.90 | 87.90 | 88.02 |
| French-GSD__clean | 97.95 | 97.88 | 97.92 |
| German-GSD__clean | 97.75 | 97.57 | 97.57 |
| Hindi-HDTB__clean | 99.46 | 99.01 | 99.06 |
| Italian-ISDT__clean | 96.55 | 95.97 | 95.97 |
| Korean-Kaist__clean | 99.88 | 99.90 | 99.88 |
| Polish-PDB__clean | 97.93 | 96.21 | 96.16 |
| Russian-SynTagRus__clean | 98.50 | 97.51 | 97.60 |
| Spanish-AnCora__clean | 97.45 | 96.81 | 96.78 |
| Turkish-IMST__clean | 96.88 | 95.79 | 95.74 |
| English-EWT__nopunct_all_lower | 41.25 | 44.24 | 44.68 |
| French-GSD__nopunct_all_lower | 43.00 | 48.27 | 33.91 |
| German-GSD__nopunct_all_lower | 52.92 | 52.96 | 54.55 |
| Hindi-HDTB__nopunct_all_lower | 86.35 | 88.62 | 88.20 |
| Italian-ISDT__nopunct_all_lower | 38.56 | 37.22 | 38.47 |
| Korean-Kaist__nopunct_all_lower | 97.70 | 97.54 | 97.42 |
| Polish-PDB__nopunct_all_lower | 38.96 | 42.70 | 43.94 |
| Russian-SynTagRus__nopunct_all_lower | 31.98 | 41.06 | 41.81 |
| Spanish-AnCora__nopunct_all_lower | 31.04 | 38.20 | 33.56 |
| Turkish-IMST__nopunct_all_lower | 50.36 | 49.92 | 51.68 |
