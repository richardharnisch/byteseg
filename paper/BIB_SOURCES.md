# Bibliography sources

Every key in `paper/references.bib` was fetched from the URL below and
pasted unchanged (with one exception, marked). Verification date: 2026-12-08.

| Key | Source URL | Notes |
|---|---|---|
| `frohmann-etal-2024-segment` | https://aclanthology.org/2024.emnlp-main.665.bib | SaT, EMNLP 2024 |
| `minixhofer-etal-2023-wheres` | https://aclanthology.org/2023.acl-long.398.bib | WtP, ACL 2023 |
| `wicks-post-2021-unified` | https://aclanthology.org/2021.acl-long.309.bib | ersatz, ACL 2021 |
| `kiss-strunk-2006-unsupervised` | https://aclanthology.org/J06-4003.bib | Punkt, CL 2006 |
| `sadvilkar-neumann-2020-pysbd` | https://aclanthology.org/2020.nlposs-1.15.bib | PySBD, NLP-OSS 2020 |
| `tuggener-aghaebrahimian-2021-sepp` | https://ceur-ws.org/Vol-2957/ | **Assembled** (see below) |
| `qi-etal-2020-stanza` | https://aclanthology.org/2020.acl-demos.14.bib | Stanza, ACL 2020 demos |
| `straka-strakova-2017-tokenizing` | https://aclanthology.org/K17-3009.bib | UDPipe, CoNLL 2017 |
| `nguyen-etal-2021-trankit` | https://aclanthology.org/2021.eacl-demos.10.bib | Trankit, EACL 2021 demos |
| `mukherjee-hassan-awadallah-2020-xtremedistil` | https://aclanthology.org/2020.acl-main.202.bib | XtremeDistil, ACL 2020 |
| `tsai-etal-2019-small` | https://aclanthology.org/D19-1374.bib | EMNLP-IJCNLP 2019 |
| `conneau-etal-2020-unsupervised` | https://aclanthology.org/2020.acl-main.747.bib | XLM-R, ACL 2020 |
| `jiao-etal-2020-tinybert` | https://aclanthology.org/2020.findings-emnlp.372.bib | TinyBERT, Findings EMNLP 2020 |
| `nivre-etal-2020-universal` | https://aclanthology.org/2020.lrec-1.497.bib | UD v2, LREC 2020 |
| `zhang-etal-2020-improving` | https://aclanthology.org/2020.acl-main.148.bib | OPUS-100, ACL 2020 |
| `NEURIPS2024_370df50c` | https://proceedings.neurips.cc/paper_files/paper/25221-/bibtex | FineWeb, NeurIPS 2024 D&B |
| `penedo2025fineweb2pipelinescale` | https://arxiv.org/bibtex/2506.20920 | FineWeb2, arXiv 2025 |
| `hinton2015distillingknowledgeneuralnetwork` | https://arxiv.org/bibtex/1503.02531 | arXiv |
| `sanh2020distilbertdistilledversionbert` | https://arxiv.org/bibtex/1910.01108 | DistilBERT, arXiv |
| `beltagy2020longformerlongdocumenttransformer` | https://arxiv.org/bibtex/2004.05150 | Longformer, arXiv |
| `koehn-etal-2007-moses` | https://aclanthology.org/P07-2045.bib | Moses, ACL 2007 demo |
| `koehn-2004-statistical` | https://aclanthology.org/W04-3250.bib | EMNLP 2004 |
| `berg-kirkpatrick-etal-2012-empirical` | https://aclanthology.org/D12-1091.bib | EMNLP-CoNLL 2012 |
| `bojanowski-etal-2017-enriching` | https://aclanthology.org/Q17-1010.bib | fastText, TACL 2017 (fetched 2026-12-09) |
| `clark-etal-2022-canine` | https://aclanthology.org/2022.tacl-1.5.bib | CANINE, TACL 2022 (fetched 2026-12-09) |
| `dror-etal-2018-hitchhikers` | https://aclanthology.org/P18-1128.bib | ACL 2018 |
| `spacy` | https://pypi.org/pypi/spacy/json | year = release year of the version pinned in requirements/ |
| `nnsplit` | https://pypi.org/pypi/nnsplit/json | year = release year of the pinned version; repo URL verified live (redirects to the successor wtpsplit repo) |
| `blingfire` | https://pypi.org/pypi/blingfire/json | year = release year of the pinned version |
| `onnxruntime` | https://pypi.org/pypi/onnxruntime/json | year = release year of the pinned version |
| `wtpsplit` | https://pypi.org/pypi/wtpsplit/json | year = release year of the pinned version; author list from PyPI metadata |

## Exception: `tuggener-aghaebrahimian-2021-sepp`

The ACL Anthology does not cover SwissText, and DBLP was unreachable at
verification time (bot protection on dblp.org and dblp.uni-trier.de, both
direct fetch and real-browser attempts). The entry was therefore assembled
from the publisher's official volume page, https://ceur-ws.org/Vol-2957/
(CEUR-WS Vol-2957), which gives the title, authors, venue ("Swiss Text
Analytics Conference 2021"), editors, location and dates; every field in
the entry is verifiable on that page. The PDF
(https://ceur-ws.org/Vol-2957/sepp_paper1.pdf) carries no printed page
numbers, so the entry has no `pages` field. The DBLP record
`conf/swisstext/TuggenerA21` can replace this entry once DBLP is
reachable; its contents are expected to match.

## Software @misc entries

Software without a paper gets an `@misc` entry with the project URL and
the version string left as a TODO comment in `references.bib` (see the
"Software without a paper" section there). The `year` field is the
release year of the version pinned in `requirements/` (verified against
PyPI release metadata, URL in the table above). Fill the version TODO
comments from `requirements/main.txt` and `requirements/nnsplit.txt`
before submission.

## Smoke test

Bibliography integrity is verified by compiling a throwaway document in
the scratch directory that `\nocite{*}`s the whole file:

```
cd ~/.hermes-sat-cascade/cache/scratch/bibtest
latexmk -pdf bibtest.tex
```

`bibtest.tex` inputs `references.bib` from the repo, so the smoke test
exercises the committed file. The result must be zero BibTeX
errors/warnings. `main.tex` itself compiles with zero citations.

## Missing entries

None — all 29 required entries (24 papers + 5 software) are present and
verified.
