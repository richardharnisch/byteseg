# Baseline sentence-segmenter audit (smoke tests only)

Date: 2026-11-25. Machine: 12 shared CPU cores; every process capped at 4
threads (OMP/MKL/OPENBLAS/NUMEXPR=4 via env, `torch.set_num_threads(4)` in
torch-using adapters). Local inference only - no benchmark text left this
machine; package/model downloads only. `SaT.split(...)` results always
wrapped in `list()` (lazy generator). No `pkill`/`killall` was used; the one
process I had to stop was ended by its own PID.

## Smoke protocol (identical for every tool; NOT the full benchmark)

- Input: `data/built/<Treebank>/test/text.txt`, first ~20,000 characters.
  The slice is cut at the last paragraph boundary (`\n\n`) fully inside
  20,000 chars if that boundary lies within the last 1,000 chars, else right
  after the last whitespace char <= 20,000. Actual cuts: 19,464-20,000 chars
  (`cut_mode` per set in the JSON; 5 sets paragraph-mode, 9 whitespace-mode;
  in whitespace mode the final sentence of the slice is a fragment and its
  gold end (>= cut) is excluded, as intended).
- Gold: sentence-end offsets restricted to `< cut` (== "offsets < 20000"
  within 0-545 chars). Offset semantics everywhere: position AFTER the last
  non-whitespace character of the sentence (the definition the gold builder
  and `src/microsplit/ud_text.py:segments_to_offsets` use).
- Pred offsets: string-output tools go through strict
  `segments_to_offsets` (raises if the tool altered the text); tools with
  native char offsets (spaCy, Stanza, UDPipe ranges mode, Trankit `dspan`,
  razdel, anySeg, syntok) use them directly, snapped back over trailing
  whitespace. Tools that altered text fell back to a difflib alignment
  adapter (`common.offsets_aligned`, used only by Ersatz).
- Score: `src/microsplit/evalx.py:prf` (boundary-token F1).
- Timing: wall time of the segment call on the ~20k slice (model load and
  download excluded). One variant per process.
- Confound: our test treebanks are UD `master` clones (2026-11-10), i.e.
  NEWER than the UD 2.5/2.8 releases most tools trained on. "Same treebank"
  overlap therefore means same treebank, different release generation.

Everything was executed by `scripts/baselines/run_smoke.py <adapter>`;
per-set numbers in `results/baselines/smoke_*.json`, high-level tables in
`results/baselines/summary_tables.md` (regenerate:
`python scripts/baselines/make_audit_tables.py`).

## Summary (smoke tests; F1 are sanity checks, NOT benchmark results)

| Tool | version | venv | langs | training data (overlap with our UD sets) | works | smoke F1 (mean, min..max over its supported test sets) | notes |
|---|---|---|---|---|---|---|---|
| SaT-1l / 3l / 12l (wtpsplit) | wtpsplit 2.2.2 | main `.venv` | all 8 | web-scale multilingual corpus (mC4-derived), NOT UD; separate `loras/ud/*` exist (unused) | yes | 0.9410 [0.7772..0.9967] / 0.9569 [0.7494..0.9984] / 0.9597 [0.7698..1.0000] | strict mapping OK |
| SaT-1l-sm / 3l-sm / 12l-sm | wtpsplit 2.2.2 | main `.venv` | all 8 | like above + fine-tuned on diverse multilingual sentence-segmented mixture (incl. UD-style data) | yes | 0.9712 [0.9352..0.9984] / 0.9842 [0.9264..1.0000] / 0.9869 [0.9354..1.0000] | `-sm` = "general sentence segmentation" variant |
| SaT-3l-sm via ONNX | onnxruntime 1.32.0 | main `.venv` | all 8 | same weights as sat-3l-sm | yes | 0.9843 [0.9278..1.0000] | `SaT("sat-3l-sm", ort_providers=["CPUExecutionProvider"])`; repos ship `model.onnx` + `model_optimized.onnx`; 1.4x faster than PyTorch (216.8s vs 315.6s over the 14 slices) at equal F1 |
| NLTK Punkt, fit per treebank | nltk 3.10.4 | main `.venv` | 11 sets (no PUD train split) | unsupervised fit on the SAME treebank's train text (direct train overlap; recipe = `scripts/run_eval.py run_punkt`) | yes | 0.9293 [0.7917..0.9951] | strict mapping OK |
| NLTK Punkt, pretrained | nltk 3.10.4 | main `.venv` | all 8 | NLTK-distributed per-language pickles (Kiss & Strunk 2006 method); corpora per language undocumented - unverified | yes | 0.9385 [0.7808..0.9967] | all 8 languages exist incl. ru, tr |
| PySBD | 0.3.4 | main `.venv` | en,de,fr,it,pl,ru,es (no Turkish rules module) | none - rules (Python port of Pragmatic Segmenter) | yes | 0.9261 [0.6526..1.0000] | per-paragraph, `clean=False`, like run_eval.py |
| spaCy sentencizer (rule) | spaCy 3.8.18 | main `.venv` | all 8 | none - punctuation rules | yes | 0.9110 [0.7605..0.9984] | native offsets |
| spaCy per-language *_sm, senter | spaCy 3.8.18, models 3.8.0 | main `.venv` | en,de,fr,it,pl,ru,es (no tr model) | per-model sources (meta.json): en OntoNotes 5; de TIGER; fr UD-Sequoia 2.8; it UD-ISDT 2.8; pl UD-PDB 2.8; ru Nerus; es UD-AnCora 2.8 => direct treebank overlap for it, pl, es sets | yes | 0.9256 [0.7013..0.9984] | senter ships disabled in config; explicit `enable_pipe` needed |
| spaCy per-language *_sm, parser | spaCy 3.8.18 | main `.venv` | en,de,fr,it,pl,ru,es | same sources as above; boundaries from the parser | yes | 0.9438 [0.7862..0.9984] | native offsets |
| spaCy xx_sent_ud_sm | 3.8.0 | main `.venv` | all 8 (multilingual tokenizer) | senter trained on UD v2.8 subset incl. UD_English-EWT, UD_French-GSD, UD_German-GSD, UD_Russian-GSD, UD_Russian-Taiga, UD_Spanish-GSD (direct overlap with 5 of our sets) | yes | 0.9419 [0.7751..0.9967] | senter-only pipeline; empty vocab |
| Stanza tokenize (defaults) | stanza 1.15.1 | main `.venv` | all 8 | defaults from stanza resources.json: en "combined" = EWT+GUM+GUMReddit+PUD+Pronouns; de "combined" = GSD; fr = GSD+ParisStories+Rhapsodie+Sequoia; it = ISDT+VIT+PoSTWITA+TWITTIRO; es = AnCora+GSD (Stanza docs "Combined models"); pl = PDB; ru = SynTagRus; tr = IMST | yes | 0.9861 [0.9470..1.0000] | **English-PUD was trained on**: en-combined includes UD-PUD => the 1.0000 on English-PUD is contaminated; direct train overlap on 13/14 sets |
| Blingfire | 0.1.8 | main `.venv` | generic (1 model) | none - default sbd.bin is pattern-based (ldbsrc/sbd), no published training corpus | yes | 0.9392 [0.7671..0.9966] | `text_to_sentences`; strict mapping OK |
| syntok | 1.4.4 | main `.venv` | generic rules | none - hand-written rules | yes | 0.9657 [0.8554..1.0000] | token.offset resets per paragraph (docstring is wrong); per-paragraph base-offset workaround |
| segtok | 1.5.11 | main `.venv` | regex-based, latin-script oriented | none - hand-written regexes | yes | 0.9681 [0.9169..1.0000] | strict mapping OK |
| razdel | 0.5.0 | main `.venv` | ru | rule-based, tuned to mimic SynTagRus/OpenCorpora/GICRYA/RNC segmentation (repo README) | yes | 0.9314 [0.8053..1.0000] | native spans |
| anySeg | anyseg 0.5.0 (Rust wheel) | main `.venv` | ru, es | none - rules + per-language lists, follows UD conventions; text never altered | yes | 0.9839 [0.9575..1.0000] | excellent ru/es numbers |
| Ersatz | ersatz 1.0.0, torch 1.7.1+cpu | `envs/ersatz` (py3.9) | en,de,es,fr,pl,ru,tr (+it via multilingual model) | monolingual models w/ documented data (ersatz.utils.MODELS): en English News Commentary; de German NC+Wikipedia; es Spanish NC; fr French NC+Wikipedia; pl News Crawl+Global Voices+Wikipedia; ru Russian NC+Wikipedia; tr Global Voices+Wikipedia+News Crawl; it -> default-multilingual ("wmtlangs"). No UD treebanks | yes | 0.9693 [0.8812..1.0000] | alters text on ru/es-GSD/es-PUD slices -> diff-alignment fallback; py3.9 only (torch 1.7.1 pin); numpy<2 pin |
| nnsplit | 0.5.9.post0, onnxruntime 1.12.0 | `envs/nnsplit` (py3.10) | de,en,fr,ru,tr of our set (+no,sv,uk,zh) | byte-level RNN (<4MB); training corpora undocumented - unverified | yes | 0.8840 [0.7848..0.9639] | py3.12 impossible: <=0.2.2 yanked, newer wheels only up to cp310; numpy<2 pin |
| Trankit (v1 adapter pipelines) | trankit 1.1.2 | `envs/trankit` (py3.10) | all 8 | per-language default treebank (docs table): en->EWT, de->GSD, fr->GSD, it->ISDT, pl->PDB, ru->SynTagRus, es->AnCora, tr->IMST; trained on UD 2.5 => ALL 8 languages overlap our test treebanks | yes | 0.9835 [0.9243..1.0000] (1114s total) | model host nlp.uoregon.edu is down; used the official HF mirror uonlp/trankit; pinned transformers 4.45.2 + adapters 1.0.1 |
| UDPipe 1 | ufal.udpipe 1.4.0.1 | main `.venv` | all 8 (14 models) | UD 2.5 model bundle (LINDAT 11234/1-3131), trained solely on that treebank's UD 2.5 train split; treebank-matched model for 11 sets; PUD sets borrow en-ewt / ru-syntagrus / es-ancora | yes | 0.9791 [0.8956..0.9985] | `Model.TOKENIZER_RANGES` gives native CHAR offsets (verified vs multibyte chars) |
| UDPipe 2 | - | - | - | - | **N/A** | - | official page: UDPipe 2 "is Python-only, it does not perform tokenization" (CoNLL-U input only) => cannot segment raw text; local sources exist (udpipe-2 branch) but models are served via REST; not run |

(F1 mean/min..max per tool and the full per-treebank matrix:
`results/baselines/summary_tables.md`, generated from the smoke JSONs.)

Working tools by mean smoke F1 over the sets each supports:

| rank | tool | mean F1 |
|---|---|---|
| 1 | sat-12l-sm | 0.9869 |
| 2 | stanza tokenize (defaults) | 0.9861 |
| 3 | sat-3l-sm ONNX | 0.9843 |
| 4 | sat-3l-sm | 0.9842 |
| 5 | anySeg (ru, es only) | 0.9839 |
| 6 | trankit (UD2.5 adapters) | 0.9835 |
| 7 | UDPipe 1 (UD2.5 models) | 0.9791 |
| 8 | sat-1l-sm | 0.9712 |
| 9 | ersatz | 0.9693 |
| 10 | segtok | 0.9681 |
| 11 | syntok | 0.9657 |
| 12 | sat-12l | 0.9597 |
| 13 | sat-3l | 0.9569 |
| 14 | spacy *_sm parser | 0.9438 |
| 15 | spacy xx_sent_ud_sm | 0.9419 |
| 16 | sat-1l | 0.9410 |
| 17 | blingfire | 0.9392 |
| 18 | punkt pretrained | 0.9385 |
| 19 | razdel (ru only) | 0.9314 |
| 20 | punkt fit-per-treebank | 0.9293 |
| 21 | pysbd | 0.9261 |
| 22 | spacy *_sm senter | 0.9256 |
| 23 | spacy sentencizer | 0.9110 |
| 24 | nnsplit | 0.8840 |

Ordering caveat: the neural UD-trained tools (stanza, trankit, udpipe,
spaCy UD models) benefit from train-split overlap on these very treebanks;
stanza's English-PUD 1.0000 is outright contaminated (UD-PUD is part of the
combined en tokenizer's training data). The SaT `-sm` cluster
(0.984-0.987) is trained on web corpora + multilingual sentence-segmented
mixtures and is the cleanest high-score reference. UDPipe 2 is N/A.

Wall time on the ~20k-char slices (segmentation only, 4 threads, all 14
sets unless noted): rules / small models ~0.0-0.7s; udpipe 6.3s; spacy
0.4-6.7s; stanza 23.1s; nnsplit 4.6s (9 sets); pysbd 4.6s (13 sets);
ersatz 137.8s (py3.9/torch1.7); sat-1l 51.5s; sat-3l 149.4s; sat-12l
903.2s; sat-1l-sm 112.5s; sat-3l-sm 315.6s; sat-3l-sm ONNX 216.8s;
sat-12l-sm 1381.2s; trankit 1114.2s (XLM-R-base adapters on CPU).

## Install commands actually used

Main venv `sat-cascade/.venv` (python 3.12.9, torch 2.7.1+cpu,
transformers 4.51.3 pinned - NOT upgraded; before/after `uv pip list`
diffed: 35 packages added, 0 replaced):

```bash
# already present: wtpsplit 2.2.2, nltk 3.10.4, pysbd 0.3.4, onnxruntime 1.32.0
uv pip install --python .venv/bin/python syntok segtok razdel blingfire anyseg ufal.udpipe
uv pip install --python .venv/bin/python spacy stanza   # no upgrades of existing pins
for m in en_core_web_sm de_core_news_sm fr_core_news_sm it_core_news_sm \
         pl_core_news_sm ru_core_news_sm es_core_news_sm xx_sent_ud_sm; do
  uv pip install --python .venv/bin/python \
    "https://github.com/explosion/spacy-models/releases/download/${m}-3.8.0/${m}-3.8.0-py3-none-any.whl"
done
python -c "import nltk; nltk.download('punkt_tab')"     # pretrained Punkt pickles
```

Separate venvs (conflicting pins):

```bash
# ersatz: requires torch==1.7.1 (wheels stop at py3.9)
uv venv envs/ersatz --python 3.9
uv pip install --python envs/ersatz/bin/python ersatz "numpy<2"
# nnsplit: <=0.2.2 yanked; 0.3+ wheels only cp38/cp39/cp310
uv venv envs/nnsplit --python 3.10
uv pip install --python envs/nnsplit/bin/python nnsplit "numpy<2"
# trankit: torch 2.0.1 pin + transformers/adapters version dance (see failures)
uv venv envs/trankit --python 3.10
uv pip install --python envs/trankit/bin/python trankit \
  "transformers==4.45.2" "adapters==1.0.1" "tokenizers==0.20.3" "numpy<2"
```

Models / datasets downloaded (all local):

```bash
# UDPipe 1 models, UD 2.5 release 191206 (LINDAT handle 11234/1-3131)
python scripts/baselines/download_udpipe_models.py    # 11 .udpipe files
# Trankit v1 adapters from the official HF mirror (nlp.uoregon.edu is down)
python scripts/baselines/download_trankit_models.py   # 8 languages
# Punkt fitted per treebank on train splits (11 treebanks; PUDs have no train)
python scripts/baselines/fit_punkt.py
```

Run pattern (one variant per process, thread caps set before imports):

```bash
cd scripts/baselines
../../.venv/bin/python run_smoke.py adapter_sat --variant sat-3l-sm
../../.venv/bin/python run_smoke.py adapter_spacy                 # all variants
../../envs/trankit/bin/python run_smoke.py adapter_trankit
...
```

## Failures, workarounds and caveats (exact errors)

1. **SaT `from_pretrained` does not exist (wtpsplit 2.2.2).**
   `AttributeError: type object 'SaT' has no attribute 'from_pretrained'`.
   This classmethod is not in wtpsplit 2.2.2; the constructor fetches
   `segment-any-text/<name>` itself. ONNX: `SaT("sat-3l-sm",
   ort_providers=["CPUExecutionProvider"])` - verified that all six repos
   (segment-any-text/sat-{1l,3l,12l}{,-sm}) contain `model.onnx` AND
   `model_optimized.onnx`; wtpsplit loads `model_optimized.onnx` and never
   touches the pytorch weights in ONNX mode.
2. **nnsplit cannot install on Python 3.12.**
   `uv: nnsplit<=0.2.2 was yanked (reason: unsupported legacy version) ...
   no wheels with a matching Python ABI tag (e.g., cp312) ... wheels for
   v0.5.9.post0 with cp38, cp39, cp310`. Fix: `envs/nnsplit` (py3.10).
3. **Old compiled wheels vs numpy 2 (ersatz/nnsplit/trankit venvs).**
   `AttributeError: _ARRAY_API not found / ImportError: numpy.core.multiarray
   failed to import` (torch 1.7.1, onnxruntime 1.12, torch 2.0.1 are all
   numpy-1.x builds). Fix: `numpy<2` (1.26.4) in each venv.
4. **Ersatz pins torch==1.7.1** (py3.9-only wheels) - cannot share the main
   venv; `envs/ersatz` created.
5. **`ersatz.split(...)` is not callable**: `TypeError: 'module' object is
   not callable` - the package attribute resolves to the SUBMODULE
   ersatz.split, shadowing the function in `ersatz/__init__.py`. Workaround:
   call `ersatz.split.split(DummyArgs(...))` directly.
6. **Ersatz alters text on 5 of 14 slices** (strict mapping raised
   `segment mismatch ... expected '.', got '...'`). Example from
   Russian-PUD: ersatz mixes '.' and U+2026 so the joined output no longer
   equals the input. `common.offsets_aligned` (difflib equal-block
   alignment, monotone, whitespace-snapped) recovers the offsets; the
   tool's own JSON records `map_modes: [aligned, strict]`.
7. **Trankit model server is down.** `requests.exceptions.ConnectTimeout:
   HTTPConnectionPool(host='nlp.uoregon.edu', port=80): Max retries
   exceeded with url: /download/trankit/v1.0.0/xlm-roberta-base/english.zip`.
   Their README confirms (July 2025 note): "We currently have a problem
   with our server ... It will download the models from:
   https://huggingface.co/uonlp/trankit". Workaround:
   `download_trankit_models.py` fills trankit's expected cache layout
   (`<cache>/xlm-roberta-base/<lang>/ ... + <lang>.downloaded`) from the HF
   mirror.
8. **Trankit/transformers/adapters version matrix** (envs/trankit):
   - as resolved: `transformers==4.57.6` -> `ImportError: cannot import name
     'AdamW' from 'transformers'` (removed in recent versions);
   - downgrading to 4.21.3 -> `cannot import name '_CAN_RECORD_REGISTRY'
     from 'transformers.utils.generic'` (adapters 1.3.0 needs newer);
   - working pins: `transformers==4.45.2 + adapters==1.0.1 +
     tokenizers==0.20.3` (plus `numpy<2`; torch stays at trankit's pin
     2.0.1+cpu).
9. **Trankit API drift**: `Pipeline.__init__() got an unexpected keyword
   argument 'lang_name'` (use `lang=`, full language names, not ISO codes);
   no `sentence_split()` method in 1.1.2 - `ssplit(text)` returns a dict
   with `sentences[].dspan` native char offsets (used directly).
10. **syntok offsets are per-paragraph.** Token docstring says "offset ... in
    the original text", but offsets restart at 0 for every paragraph
    (verified). Without the per-paragraph base-offset workaround, smoke F1
    collapsed to 0.0125-0.44 on multi-paragraph slices.
11. **razdel has no `segment` function**: `AttributeError: module 'razdel'
    has no attribute 'segment'. Did you mean: 'segmenters'?` - the function
    is `razdel.sentenize` (yields Substring(start, stop, text)).
12. **Stanza default model identities are recorded from resources.json**
    (`~/.cache/stanza/1.15.0/resources/resources.json`; stanza 1.15 uses
    `~/.cache/stanza`, not `~/stanza_resources`), not from pipeline
    internals (the `nlp.processors["tokenize"]._pipeline[0].model_dict`
    path changed). Defaults: en/de/fr/it/es `combined_nocharlm`, pl
    `pdb_nocharlm`, ru `syntagrus_nocharlm`, tr `imst_nocharlm`.
    **Stanza "combined" models train on combinations that include our test
    treebanks - and English-PUD is part of the combined training data**,
    so its 1.0000 there must not be read as a clean score.
13. **spaCy sm models ship `senter` DISABLED** in `config.cfg`
    (`disabled = ["senter"]`); excluding the parser does not auto-enable
    it - `nlp.enable_pipe("senter")` is required. Without senter, sentence
    boundaries come from the parser.
14. **ufal.udpipe binding differs from upstream docs**: no
    `model.newTokenizer(Model.NO)` (attribute is `Model.DEFAULT` /
    `Model.TOKENIZER_RANGES`), and `nextSentence` needs a `udpipe.Sentence`.
    In `Model.TOKENIZER_RANGES` mode the word's `misc` carries
    `TokenRange=start:end` and `getTokenRangeStart/End()` return native
    CHAR offsets (verified against multi-byte characters: H+e+2-byte 'é'
    tokens count single chars, not bytes).
15. **UDPipe 2 cannot segment raw text.** Official ÚFAL page: "Compared to
    UDPipe 1, it is Python-only, it does not perform tokenization" - it
    expects pretokenized CoNLL-U; running it locally would require building
    the udpipe-2 branch and the models are distributed for their REST
    service. Recorded as NOT APPLICABLE for this task, not attempted
    further.

## Machine-rule compliance

- Thread caps in `common.py` (env vars set before any native import) and
  `torch.set_num_threads(4)` in the SaT/Stanza/Trankit adapters; the SaT
  batch script exports the same env vars.
- Processes were started and ended by PID only (one `kill 1583551` of my own
  trankit smoke run after an adapter fix). No pattern kills.
- All inference local; the only network traffic was package/model
  downloads (pip, HF, LINDAT) and doc pages for the audit citations.

## Files created (all new; nothing outside sat-cascade/ modified)

- `scripts/baselines/`: `common.py`, `run_smoke.py`, `make_audit_tables.py`,
  `fit_punkt.py`, `download_udpipe_models.py`, `download_trankit_models.py`,
  `run_sat_all.sh`, and adapters: `adapter_sat.py`, `adapter_nltk_punkt.py`,
  `adapter_pysbd.py`, `adapter_spacy.py`, `adapter_stanza.py`,
  `adapter_blingfire.py`, `adapter_syntok.py`, `adapter_segtok.py`,
  `adapter_razdel.py`, `adapter_anyseg.py`, `adapter_ersatz.py`,
  `adapter_nnsplit.py`, `adapter_trankit.py`, `adapter_udpipe.py`.
- `results/baselines/`: `smoke_*.json` (one per tool/variant),
  `punkt_models/*.pkl` (11 fitted Punkt models), `udpipe_models/*.udpipe`
  (11 models), `trankit_models/` (8 languages + hf cache layout),
  `logs/sat_smoke.log`, `logs/trankit_smoke.log`,
  `logs/trankit_download.log`, `summary_tables.md`, this `AUDIT.md`.
- New venvs: `envs/ersatz` (py3.9), `envs/nnsplit` (py3.10),
  `envs/trankit` (py3.10).
