# Smoke-test summary (first ~20k chars of each test set)

| Tool | n_sets | F1 mean | F1 min..max | total seg wall (s) | map mode | venv |
|---|---:|---:|---|---:|---|---|
| anySeg (ru, es) | 6 | 0.9839 | 0.9575..1.0000 | 0.0 | native-offsets | main .venv |
| Blingfire text_to_sentences | 14 | 0.9392 | 0.7671..0.9966 | 0.0 | strict | main .venv |
| Ersatz (monolingual models) | 14 | 0.9693 | 0.8812..1.0000 | 137.8 | aligned,strict | envs/ersatz (py3.9) |
| NNSplit | 9 | 0.8840 | 0.7848..0.9639 | 4.6 | strict | envs/nnsplit (py3.10) |
| NLTK Punkt, fit on treebank train | 11 | 0.9293 | 0.7917..0.9951 | 0.1 | strict | main .venv |
| NLTK Punkt, NLTK pretrained per-language | 14 | 0.9385 | 0.7808..0.9967 | 0.1 | strict | main .venv |
| PySBD | 13 | 0.9261 | 0.6526..1.0000 | 4.6 | strict | main .venv |
| razdel sentenize (ru) | 3 | 0.9314 | 0.8053..1.0000 | 0.0 | native-offsets | main .venv |
| SaT-12l-sm (wtpsplit) | 14 | 0.9869 | 0.9354..1.0000 | 1381.2 | strict | main .venv |
| SaT-12l (wtpsplit) | 14 | 0.9597 | 0.7698..1.0000 | 903.2 | strict | main .venv |
| SaT-1l-sm (wtpsplit) | 14 | 0.9712 | 0.9352..0.9984 | 112.5 | strict | main .venv |
| SaT-1l (wtpsplit) | 14 | 0.9410 | 0.7772..0.9967 | 51.5 | strict | main .venv |
| SaT-3l-sm ONNX (onnxruntime) | 14 | 0.9843 | 0.9278..1.0000 | 216.8 | strict | main .venv |
| SaT-3l-sm (wtpsplit) | 14 | 0.9842 | 0.9264..1.0000 | 315.6 | strict | main .venv |
| SaT-3l (wtpsplit) | 14 | 0.9569 | 0.7494..0.9984 | 149.4 | strict | main .venv |
| segtok split_single | 14 | 0.9681 | 0.9169..1.0000 | 0.2 | strict | main .venv |
| spaCy per-language *_sm parser | 13 | 0.9438 | 0.7862..0.9984 | 2.8 | native-offsets | main .venv |
| spaCy sentencizer (rule) | 14 | 0.9110 | 0.7605..0.9984 | 0.4 | native-offsets | main .venv |
| spaCy per-language *_sm senter | 13 | 0.9256 | 0.7013..0.9984 | 6.7 | native-offsets | main .venv |
| spaCy xx_sent_ud_sm | 14 | 0.9419 | 0.7751..0.9967 | 0.4 | native-offsets | main .venv |
| Stanza tokenize (default packages) | 14 | 0.9861 | 0.9470..1.0000 | 23.1 | native-offsets | main .venv |
| syntok segmenter | 14 | 0.9657 | 0.8554..1.0000 | 0.1 | native-offsets | main .venv |
| Trankit v1 adapters (UD 2.5) | 14 | 0.9835 | 0.9243..1.0000 | 1114.2 | native-offsets | envs/trankit (py3.10) |
| UDPipe 1.2, UD 2.5 models | 14 | 0.9791 | 0.8956..0.9985 | 6.3 | native-offsets | main .venv |

## Per-treebank smoke F1

| Treebank | anySeg (ru, es) | Blingfire text_to_sentences | Ersatz (monolingual models) | NNSplit | NLTK Punkt, fit on treebank train | NLTK Punkt, NLTK pretrained per-language | PySBD | razdel sentenize (ru) | SaT-12l-sm (wtpsplit) | SaT-12l (wtpsplit) | SaT-1l-sm (wtpsplit) | SaT-1l (wtpsplit) | SaT-3l-sm ONNX (onnxruntime) | SaT-3l-sm (wtpsplit) | SaT-3l (wtpsplit) | segtok split_single | spaCy per-language *_sm parser | spaCy sentencizer (rule) | spaCy per-language *_sm senter | spaCy xx_sent_ud_sm | Stanza tokenize (default packages) | syntok segmenter | Trankit v1 adapters (UD 2.5) | UDPipe 1.2, UD 2.5 models |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| English-EWT | - | 0.8738 | 0.9748 | 0.8496 | 0.8795 | 0.8769 | 0.9667 | - | 0.9783 | 0.9674 | 0.9519 | 0.9068 | 0.9544 | 0.9544 | 0.9372 | 0.9553 | 0.8761 | 0.8667 | 0.8291 | 0.8554 | 0.9779 | 0.9692 | 0.9863 | 0.9728 |
| English-GUM | - | 0.9132 | 0.9286 | 0.8511 | 0.8391 | 0.8418 | 0.9309 | - | 0.9701 | 0.9006 | 0.9352 | 0.8760 | 0.9820 | 0.9820 | 0.9480 | 0.9226 | 0.8428 | 0.8418 | 0.7013 | 0.8599 | 0.9726 | 0.9235 | 0.9440 | 0.9493 |
| English-PUD | - | 0.9913 | 1.0000 | 0.8971 | - | 0.9886 | 0.9971 | - | 1.0000 | 1.0000 | 0.9665 | 0.9351 | 1.0000 | 1.0000 | 0.9943 | 0.9971 | 0.9971 | 0.9133 | 0.8839 | 0.9794 | 1.0000 | 1.0000 | 1.0000 | 0.9943 |
| French-GSD | - | 0.9565 | 0.9803 | 0.9639 | 0.9803 | 0.9769 | 0.7429 | - | 0.9804 | 0.9744 | 0.9711 | 0.9415 | 0.9870 | 0.9870 | 0.9808 | 0.9247 | 0.9259 | 0.9735 | 0.9773 | 0.9705 | 0.9837 | 0.9495 | 0.9869 | 0.9837 |
| German-GSD | - | 0.9516 | 0.9595 | 0.9305 | 0.9510 | 0.9574 | 0.9331 | - | 0.9902 | 0.9591 | 0.9606 | 0.9385 | 0.9844 | 0.9844 | 0.9550 | 0.9600 | 0.9441 | 0.9429 | 0.9606 | 0.9680 | 0.9761 | 0.9497 | 0.9845 | 0.9657 |
| Italian-ISDT | - | 0.8199 | 0.8812 | - | 0.9222 | 0.8964 | 0.6526 | - | 0.9918 | 0.9430 | 0.9681 | 0.9501 | 0.9733 | 0.9733 | 0.9192 | 0.9169 | 0.9918 | 0.8711 | 0.9837 | 0.8605 | 0.9945 | 0.8554 | 0.9918 | 0.9890 |
| Polish-PDB | - | 0.9951 | 0.9984 | - | 0.9951 | 0.9967 | 0.9984 | - | 0.9984 | 0.9984 | 0.9984 | 0.9967 | 0.9967 | 0.9967 | 0.9984 | 0.9984 | 0.9984 | 0.9984 | 0.9984 | 0.9967 | 0.9984 | 0.9967 | 0.9967 | 0.9984 |
| Russian-PUD | 1.0000 | 0.9966 | 1.0000 | 0.8882 | - | 0.9932 | 1.0000 | 1.0000 | 1.0000 | 0.9966 | 0.9966 | 0.9867 | 1.0000 | 1.0000 | 0.9899 | 1.0000 | 0.9966 | 0.9054 | 0.9966 | 0.9801 | 1.0000 | 1.0000 | 1.0000 | 0.9932 |
| Russian-SynTagRus | 0.9915 | 0.9886 | 0.9888 | 0.9587 | 0.9860 | 0.9888 | 0.9831 | 0.9888 | 0.9944 | 0.9859 | 0.9888 | 0.9542 | 0.9972 | 0.9972 | 0.9779 | 0.9860 | 0.9915 | 0.9748 | 0.9888 | 0.9944 | 0.9944 | 0.9887 | 0.9972 | 0.9944 |
| Russian-Taiga | 0.9575 | 0.7671 | 0.9437 | 0.7848 | 0.7917 | 0.7808 | 0.9055 | 0.8053 | 0.9354 | 0.7698 | 0.9661 | 0.7772 | 0.9278 | 0.9264 | 0.7494 | 0.9524 | 0.7862 | 0.7605 | 0.7926 | 0.7751 | 0.9470 | 0.9453 | 0.9243 | 0.8956 |
| Spanish-AnCora | 0.9959 | 0.9918 | 0.9919 | - | 0.9835 | 0.9835 | 0.9879 | - | 0.9918 | 0.9878 | 0.9606 | 0.9760 | 0.9959 | 0.9959 | 0.9919 | 0.9879 | 0.9835 | 0.9218 | 0.9793 | 0.9918 | 0.9959 | 0.9877 | 0.9959 | 0.9959 |
| Spanish-GSD | 0.9655 | 0.9547 | 0.9556 | - | 0.9517 | 0.9485 | 0.9448 | - | 0.9932 | 0.9733 | 0.9627 | 0.9597 | 0.9829 | 0.9829 | 0.9733 | 0.9553 | 0.9488 | 0.9420 | 0.9517 | 0.9796 | 0.9726 | 0.9730 | 0.9724 | 0.9796 |
| Spanish-PUD | 0.9931 | 0.9861 | 0.9931 | - | - | 0.9931 | 0.9965 | - | 0.9966 | 0.9966 | 0.9898 | 0.9932 | 1.0000 | 1.0000 | 0.9932 | 1.0000 | 0.9861 | 0.9931 | 0.9896 | 0.9790 | 0.9966 | 0.9861 | 0.9931 | 0.9966 |
| Turkish-IMST | - | 0.9628 | 0.9740 | 0.8322 | 0.9417 | 0.9161 | - | - | 0.9955 | 0.9836 | 0.9802 | 0.9824 | 0.9985 | 0.9985 | 0.9882 | 0.9970 | - | 0.8493 | - | 0.9955 | 0.9955 | 0.9955 | 0.9955 | 0.9985 |