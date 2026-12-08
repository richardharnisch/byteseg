# SETUP: fresh-clone setup guide (sat-cascade)

This repository is self-contained: everything needed to continue the work on
a new machine is either **in git**, **re-fetchable at a pinned version**
(`scripts/setup/fetch_assets.sh`, checksums in `ASSETS.sha256` /
`ASSETS.home.sha256`), or **rebuildable by a committed script**
(`scripts/setup/rebuild_caches.sh`). One item (the SEPP-NLG data zip) is
preserved as a **release asset** of this private repo because its official
download is an anonymous WebDAV share with no availability guarantee.

**Order: clone -> make_envs -> fetch_assets -> rebuild_caches -> tests.**

```bash
git clone git@github.com:richardharnisch/sat-cascade.git && cd sat-cascade
bash scripts/setup/make_envs.sh                    # 8 Python envs via uv (~6 GB)
bash scripts/setup/fetch_assets.sh                 # third-party assets (~30 GB)
bash scripts/setup/fetch_assets.sh check            # dry-run: sources resolve?
bash scripts/setup/rebuild_caches.sh                # regenerable caches (~21 GB)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 \
    .venv/bin/python -m pytest tests -q             # expect: 294 passed, 3 skipped
```

`fetch_assets.sh` and `rebuild_caches.sh` take a section name to run a
single part (e.g. `fetch_assets.sh sepp`, `rebuild_caches.sh decontam`;
unknown arguments are rejected with a usage message and a non-zero exit,
`--check` is an alias of `check`); both are idempotent/resumable. `gh` (logged in) is required for the SEPP
release asset; `perl` for `scripts/check_port.py`; `unzip` for SEPP.

## Disk needs (approx., measured on the source machine 2026-12-07)

| step | disk |
|---|---:|
| git clone (working tree 2.2 GB + packed .git, see below) | ~2.5-3 GB |
| `make_envs.sh` (8 envs incl. torch wheels) | ~6 GB |
| `fetch_assets.sh` (all sections) | ~30 GB |
| `rebuild_caches.sh` (all sections) | ~21 GB |
| **total** | **~60 GB** |

## What is in git (working-tree sizes; 5,409 files, 2.23 GB total)

| path | size | content |
|---|---:|---|
| `data/v219/` | 1,184 MB | UD 2.19 train/dev/test text, 6 corruption variants |
| `data/sateval/evalsets*/` | 305 MB | rebuilt SaT evaluation suite, 85 languages + code-switching (sha256 in `MANIFEST.json`) |
| `data/distill_pilot/` | 265 MB | distill0 corpus + teacher targets for en/de/fr (es was half-written; regenerate - see below), raw FineWeb-2/FineWeb streams (dataset revisions in `raw/progress.json`), smoke + decontam data |
| `data/built/` | 99 MB | UD-master text + gold + candidate ceiling |
| `data/corpus/` (meta/samples/decontam JSONs) | 8 MB | FineWeb-2 manifests, sampling configs, decontam registry |
| `results/pilot/` | 123 MB | earlier masked-model pilot incl. probability dumps |
| `results/` rest | ~200 MB | all run summaries, logs, small checkpoints (`micro_cnn.pt` 232 KB, ONNX fp32/int8 students of the pilot), baselines audit + fitted Punkt models, SEPP/sateval/speed/speed2/corpus/distill0 state, `eval_final.json` |
| `src/`, `scripts/`, `tests/`, `reports/`, `research_notes/` | ~1.5 MB | code + docs |
| `requirements/`, `ASSETS*.sha256`, `scripts/setup/` | <1 MB | environment pins, asset checksums, setup scripts |

## What is NOT in git, and how to get it back (category table)

`F` = fetch at pinned version (`fetch_assets.sh`, verify with `ASSETS.sha256` /
`ASSETS.home.sha256`), `R` = rebuild with a committed script
(`rebuild_caches.sh`), `A` = release asset of this repo (private), `G` = in
git already.

| excluded item | on-disk size | cat | source / command |
|---|---:|---|---|
| UD master clones, 14 repos (`data/ud/`) | 0.7 GB | F | GitHub, per-repo pinned commits |
| UD 2.19 clones, 24 repos (`data/ud219/`) | 0.9 GB | F | GitHub, per-repo pinned commits (r2.19 tag or newest tag <= r2.19) |
| UD tools `conllu_to_text.pl` (`data/ud-tools/`) | 6 MB | F | GitHub `UniversalDependencies/tools` @ `41e70016` (used by `scripts/check_port.py`) |
| wtpsplit source clone (`data/sateval/wtpsplit_repo/`) | 92 MB | F | GitHub @ `3ef928c8` (SaT authors' released results live here) |
| ersatz-test-suite (`data/sateval/external/ersatz-test-suite/`) | 28 MB | F | GitHub @ `062b4dc8` |
| MultiLegalSBD (`data/sateval/external/MultiLegalSBD/`) | 579 MB | F | GitHub @ `cd96f979` |
| CanVEC, Denglisch (`.../code-switching/`) | 200 MB | F | GitHub @ `7059d2a8` / `09101305` |
| Miami es-en conllu (`.../code-switching/UD_Spanish_English-Miami/`) | 1 MB | F | GitHub raw URL + sha256 |
| UD v2.10 + v2.13 official tarballs (`.../ud_official/`) | 985 MB | F | LINDAT bitstream content URLs, handles 11234/1-4758 (v2.10), 11234/1-5287 (v2.13) + sha256 |
| per-treebank eval UD (`.../ud/v2.10, v2.13`) | 666 MB | F | `scripts/sateval/fetch_ud.py` (GitHub tags r2.10 / r2.13) |
| OPUS100 parquet (`.../hf_cache/`) | 160 MB | F | HF `opus100` @ `805090dc`; sha256 in `evalsets/MANIFEST.json` |
| TED-2020 mono `.txt.gz` (`.../hf_cache/ted2020/`) | 190 MB | F | object.pouta.csc.fi + sha256 (`ASSETS.sha256`) |
| tweets sr/sl (`.../short-sequences/`) | 40 MB | F | CLARIN.SI bitstream URLs (handles 11356/1794, 11356/1732) + sha256 |
| SEPP-NLG official zip (`data/sepp/raw/`) | 482 MB | **A** | `gh release download artifacts-2026-12` (fallback: SWITCHdrive WebDAV, `scripts/sepp/download.sh`) |
| SEPP extracted TSVs (`data/sepp/extracted/`) | 2.0 GB | R | `scripts/sepp/download.sh` (unzips the zip) |
| sat-{1l,3l,12l}{,-sm} HF models (default HF cache) | 7 GB | F | HF revisions pinned in `fetch_assets.sh hf` (respects `HF_HOME`); also writes `refs/main` while the Hub `main` == the pin, so `HF_HUB_OFFLINE=1` loads that resolve `main` work |
| sat-1l, sat-1l-sm, xlm-roberta-base files (`data/sateval/hf_home/`) | 2.3 GB | F | `fetch_assets.sh hf-sateval` (pinned revisions) |
| fullstop-punctuation model (`oliverguhr/fullstop-...`) | 1.3 GB | F | HF @ `345e80ad` (envs/fullpunct) |
| stanza models, 8 languages | 8 GB | F | HF @ pinned revisions (`fetch_assets.sh stanza`) |
| trankit adapter models (`results/baselines/trankit_models/`) | 2.5 GB | F | `download_trankit_models.py` from HF `uonlp/trankit` @ `1add34e` |
| UDPipe 1 models (`results/baselines/udpipe_models/`) | 216 MB | F | LINDAT bitstream content URLs, handle 11234/1-3131 + sha256 |
| NLTK punkt_tab (`~/nltk_data/`) | 1 MB | F | `nltk.download('punkt_tab')` |
| spaCy model wheels (8 models) | 500 MB | F | direct GitHub URLs inside `requirements/main.txt` |
| ersatz runtime models (`~/.ersatz/`) | 99 MB | F | rewicks/ersatz-models + sha256 (`ASSETS.home.sha256`) |
| nnsplit runtime models (`~/.cache/nnsplit/`) | 20 MB | F | bminixhofer/nnsplit tag `0.5.9` + sha256 |
| stanza resources.json (`~/.cache/stanza/`) | small | F | stanza's own downloader, first use |
| FineWeb / FineWeb-2 training streams | 0 (streamed) | F | `scripts/distill0/fetch_data.py`; revisions pinned in `data/distill_pilot/raw/progress.json` (in git) |
| `data/built/`, `data/v219/` | 1.3 GB | **G** | in git; also rebuildable from the UD clones (`build_ud.py`, `build_v219.py`) |
| lexical feature cache (`results/lexical/cache/`) | 4.6 GB | R | `featurize.py --all` (minutes) |
| SEPP converted splits (`data/sepp/{en,de,fr,it}/`) | 5.2 GB | R | `convert.py` (~12 min) |
| SEPP round-trip prediction TSVs (`results/sepp/roundtrip/preds/`) | 1.6 GB | R | `roundtrip.py` (summaries + official scorer outputs are in git) |
| decontamination index arrays (`data/corpus/decontam/*.npy`, `parts/`) | 1.3 GB | R | `build_decontam_index.py` (~2 min) |
| int8 SaT ONNX (`results/speed2/int8/`) | 3.8 GB | R | `quantize_sat.py` |
| student ONNX exports (`results/speed2/students/`) | 1.9 GB | R | `students_prep.py` |
| distill0 smoke checkpoints/exports (`results/distill0/smoke/**`) | 3.9 GB | R | `run_smoke.sh` (JSON summaries are in git) |
| probe-ladder stride-64 caches (`results/probes/stride64/`) | 101 MB | R | `scripts/probes/run_full.sh` |
| `corr_train_map.npz` (en/de/fr; 61-63 MB each, over the 50 MB limit) | 186 MB | R | `scripts/distill0/rebuild_corr_maps.py` - deterministic, verified element-identical on 2026-12-07 (train + dev, 6/6 maps) |
| distill0 `es` teacher targets (`data/distill_pilot/targets/es/`) | (half-written) | R | rerun `scripts/distill0/teacher.py --view clean --langs es` (or the whole `run_full.sh`); raw/corpus data for es is in git |

## Environments (make_envs.sh)

`requirements/<name>.txt` are exact `uv pip freeze` pins; each header records
the Python version. torch is installed first from the PyTorch CPU-wheel
index (`download.pytorch.org/whl/cpu`) because the pins are `+cpu` builds.
`main` = `.venv` (tests, most scripts); the others exist because of
conflicting pins (see `results/baselines/AUDIT.md` "Install commands").

## Home-directory caches on restricted machines

Three baseline tools auto-download their models into the user's home
directory by default, and `fetch_assets.sh` pre-fetches them there
(`nltk` and `home-models` sections, checksums in `ASSETS.home.sha256`).
On a machine where `$HOME` must stay read-only except for `~/.cache`,
redirect all three into `~/.cache` - both for `fetch_assets.sh` AND for
every baseline run that uses these tools (the tools and the fetcher must
agree on the location):

```bash
export NLTK_DATA=~/.cache/nltk_data          # Punkt (nltk), default ~/nltk_data
export ERSATZ=~/.cache/sat-cascade-home/.ersatz   # ersatz, default ~/.ersatz
# nnsplit already caches under ~/.cache/nnsplit (no variable needed);
# NNSPLIT_CACHE overrides it if ever required.
```

- **nltk** (`adapter_nltk_punkt.py`): `nltk.download` honours `NLTK_DATA`;
  the directory must exist and must not be group/world-writable (modern
  nltk refuses such locations; `chmod go-w` it). Lookups search
  `nltk.data.path`, which starts with `$NLTK_DATA`, so the export is
  enough for Punkt baselines.
- **ersatz** (`adapter_ersatz.py`): the package reads
  `ERSATZ_DIR = os.environ.get("ERSATZ", ~/.ersatz)` at import time, so
  `ERSATZ` is the supported override (no `HOME` trick needed); export it
  whenever the ersatz adapter runs.
- `fetch_assets.sh`'s `nltk` / `home-models` sections honour the same
  variables (defaults unchanged), and `fetch_assets.sh verify` rewrites
  the `.ersatz/` and `.cache/nnsplit/` paths of `ASSETS.home.sha256` to
  the override locations, so checksum verification works there too.

## Tests and known environment-dependent behaviour

- `.venv/bin/python -m pytest tests -q` (2 threads): **294 passed, 3
  skipped** on the source machine. The 3 skips need data/envs not present
  in a bare clone (see the `-rs` output of your run).
- `tests/test_model_correctness.py` reads pre-change baseline dumps from
  `/tmp/opencode/` (scratch, outside the repo); those tests SKIP when the
  files are absent - this is expected on a new machine.
- `scripts/check_port.py` needs `perl` and `data/ud-tools/` (fetch_assets).
- Tests that read `data/ud/` or excluded caches skip or fail identically
  before/after setup; run them after `fetch_assets.sh`/`rebuild_caches.sh`.

## Absolute paths (audit)

The code had no hard-coded paths *inside* the project (all resolve from
`__file__`). Fixed for portability: `scripts/check_port.py` now uses
`data/ud-tools/conllu_to_text.pl` relative to the repo root (was
`/tmp/opencode/ud-tools/`, wiped by reboot); `scripts/sateval/fetch_ud.py`,
`fetch_ersatz.sh` and `fetch_assets.sh` fall back to the system temp dir
when `/tmp/opencode` does not exist. Remaining intentional `/tmp/opencode`
references: the two baseline-dump paths in `tests/test_model_correctness.py`
(scratch evidence files; the tests skip when missing - regenerating them
requires the pre-change model, see the test docstring).

## Data licences (read before making anything public)

This repository must stay **private** while it contains the following data.
Nothing here may be published, redistributed or used to train deployed
models without checking the terms per source.

- **UD treebanks** (source of `data/built`, `data/v219`, the UD parts of
  `data/sateval/evalsets`, and all UD-derived results): per-treebank
  licences - each treebank's `README.txt` (in the fetched clones) states its
  own terms (mostly CC BY-SA 4.0 variants, some NC). Decontamination ensures
  UD dev/test sentences do not leak into training data.
- **SEPP-NLG 2021** (`data/sepp/`, `results/sepp/`): task data = OPUS
  Europarl v8 XML, lower-cased, punctuation removed, relabelled; the
  archive carries no licence file; the task paper is CC BY 4.0, the
  organizers' code MIT (see `results/sepp/SEPP.md` section 1). The
  surprise_test split is **TED** material: TED's terms apply, and
  **TED content is evaluation-only - it must not be used for training**.
- **TED-2020** (in `data/sateval/evalsets`, the `ted2020*` files): TED
  content, CC BY-NC-ND via OPUS; evaluation only, **no training use**.
- **FineWeb-2 / FineWeb** (source of `data/distill_pilot/` and
  `data/corpus/samples/`): **ODC-By v1.0** licence - attribution required
  for derivatives; see the HF dataset cards.
- **OPUS100**: HF card states `license: unknown` (unverified) - treated as
  evaluation-only.
- **Ersatz test suite**: no LICENSE file in the repo; content derived from
  WMT news test sets - research use, do not redistribute.
- **MultiLegalSBD**: dual licence (`LICENSE`, `LICENSE-CODE`,
  `LICENSE-MODELS`; CC BY 4.0 claimed in arXiv 2305.01211).
- **CLARIN.SI items** (ReLDI-NormTagNER-sr 3.0, Janes-Tag 3.0): CLARIN.SI
  repository terms per handle (11356/1794, 11356/1732).
- **SaT / wtpsplit released results** (in the pinned wtpsplit clone): MIT.
- WASABI lyrics were never downloaded (requires a signed research
  agreement) and are not needed by anything in git.

## Private-clone quick start (only the light subset)

If you only want to run the unit tests and read the results: `make_envs.sh`
+ `pytest tests -q` is enough; no assets, caches or release downloads are
required for the 294 passing tests.
