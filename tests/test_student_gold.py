"""Tests for Q11: gold UD decontamination (A), UD dev in model selection
(B) and batched view building (D).

Everything here runs on SYNTHETIC data in tmp_path:

- A: a tiny decontamination index built with the index's OWN builder
  (``corpus.DecontamIndex.build``, kind "sateval" over a toy evalset
  jsonl) proves that contaminated gold sentences are dropped (exact
  and 13-gram channels), that the joining of the survivors is
  unchanged, that the manifest carries the counts and the index
  provenance, and that the hash-backend guard refuses a mismatched
  index instead of silently querying it.
- B: a toy UD treebank + toy benchmark evalsets prove the UD dev pack
  (SaT's join, gold = sentence ends, views through make_views with the
  training alignment), the overlap assertion against the benchmark
  test sets (an ELIGIBLE overlap refuses the pack; a sub-eligible
  fragment overlap - the measured en GUM dev situation - is reported
  but not fatal, per the index's own eligibility policy), and the
  two-source dev criterion (web and UD macro F1 combined by the
  documented mix).
- D: build_language's batched path (ONE make_views call per (lang,
  kind)) is byte-identical to the per-piece path on the same data.

Run (light-job rules: 1 thread):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15 \
        .venv/bin/python -m pytest -q tests/test_student_gold.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import corpus as C  # noqa: E402
from microsplit import distill0 as d0  # noqa: E402
from microsplit import student_data as sd  # noqa: E402
from microsplit import student_train as st  # noqa: E402
from microsplit import views as views_module  # noqa: E402

# applied per test by tests/conftest.py (a module-level set_num_threads
# is dead in a suite run: collection imports every module first)
TORCH_THREADS = 1

BUILD_BLOCKS = ROOT / "scripts" / "student" / "build_blocks.py"
TRAIN_STUDENT = ROOT / "scripts" / "student" / "train_student.py"

TOY_TEXT = ("The quick brown fox jumps over the lazy dog. Meanwhile the "
            "cat slept. Birds flew south! Winter came early this year. "
            "Nobody noticed the change. It happened quietly. ")
TOY_TEXT = TOY_TEXT * 12


# ---------------------------------------------------------------------------
# synthetic data helpers
# ---------------------------------------------------------------------------
def write_toy_corpus(root: Path, lang: str = "en", n_chars: int = 4000
                     ) -> Path:
    """corpus/<lang>/{train,dev}.txt + targets/<lang>/... (the layout
    load_dev_pack and build_blocks expect); returns the data root."""
    corpus = root / "corpus" / lang
    tdir = root / "targets" / lang
    corpus.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    text = TOY_TEXT[:n_chars]
    (corpus / "train.txt").write_text(text, encoding="utf-8")
    (corpus / "dev.txt").write_text(text[:1200], encoding="utf-8")
    probs = np.zeros(len(text), dtype=np.float64)
    for i, ch in enumerate(text):
        if ch in ".!":
            probs[i] = 1.0
    t_u8 = d0.quantize_u8(d0.spread_full(probs, text))
    t_u8.tofile(tdir / "clean_train_targets.u8")
    gold = d0.boundary_offsets(d0.dequantize_u8(t_u8)[:1200], 0.25)
    (tdir / "dev_gold.json").write_text(
        json.dumps({"gold_clean": gold}), encoding="utf-8")
    return root


def write_conllu(path: Path, sentences: list[str]) -> Path:
    """A minimal CoNLL-U file whose '# text = ...' metadata lines carry
    `sentences` (all student_data needs from a gold/dev file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for i, s in enumerate(sentences):
        out.append("# newdoc\n")
        out.append(f"# sent_id = toy-{i + 1}\n")
        out.append(f"# text = {s}\n")
        out.append(f"1\t{s.split()[0]}\t_\tNOUN\t_\t_\t0\troot\t_\t_\n")
        out.append("\n")
    path.write_text("".join(out), encoding="utf-8")
    return path


def build_toy_index(tmp_path: Path, eval_sentences: list[str],
                    name: str = "toytest") -> C.DecontamIndex:
    """A decontamination index built with the index's OWN builder over a
    toy evalset jsonl (kind sateval: one JSON string per line)."""
    src = tmp_path / "evalsrc" / "en"
    src.mkdir(parents=True, exist_ok=True)
    (src / "ud.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n"
                for s in eval_sentences), encoding="utf-8")
    index_dir = tmp_path / "index"
    idx = C.DecontamIndex(index_dir, load=False)
    idx.build({name: {"kind": "sateval",
                      "globs": [f"evalsrc/en/*.jsonl"],
                      "lang": "en"}},
              index_dir, root=tmp_path)
    return C.DecontamIndex(index_dir)


# the toy evaluation sentences (5+ words: eligible for exact-sentence
# protection) and the toy gold sentences around them.
EVAL_EXACT = "The quick brown fox jumps over the lazy dog."
EVAL_LONG = ("When the winter finally arrived everyone in the small "
             "village agreed that it was the coldest season ever "
             "recorded in the whole region")
GOLD_CLEAN_1 = "It purred softly on the warm kitchen floor."
GOLD_CLEAN_2 = "Then it left through the open window."
GOLD_NGRAM = (EVAL_LONG + " and nobody could remember anything like it")


def toy_gold_dir(tmp_path: Path, sentences: list[str],
                 treebank: str = "UD_English-TOY") -> Path:
    gold_root = tmp_path / "goldud"
    f = write_conllu(gold_root / treebank / "en_toy-ud-train.conllu",
                     sentences)
    assert f.exists()
    return gold_root


def build_gold_blocks(tmp_path: Path, gold_root: Path, lang: str = "en",
                      decontam_index=None, views=None, piece_chars=800,
                      gold_weight: float = 0.5):
    views = views or {"clean": 0.5, "nopunct_lower": 0.5}
    return sd.build_language(
        lang, tmp_path / "corpus", tmp_path / "targets", views,
        piece_chars, 64, None,
        sd.find_gold_files(gold_root, [lang])[lang], gold_weight, 0,
        decontam_index=decontam_index)


# ---------------------------------------------------------------------------
# A: gold decontamination
# ---------------------------------------------------------------------------
def test_gold_decontam_drops_exact_and_ngram(tmp_path):
    """Sentences measured with the index's own rules: an exact eval
    sentence and a 13-gram-overlapping sentence are dropped, a clean
    sentence is kept; the manifest carries read/exact/ngram/kept."""
    write_toy_corpus(tmp_path)
    idx = build_toy_index(tmp_path, [EVAL_EXACT, EVAL_LONG])
    gold_root = toy_gold_dir(
        tmp_path, [EVAL_EXACT, GOLD_NGRAM, GOLD_CLEAN_1, GOLD_CLEAN_2])

    arrays, manifest = build_gold_blocks(tmp_path, gold_root,
                                         decontam_index=idx)
    dec = manifest["gold"]["decontam"]
    assert dec["enabled"] is True
    assert dec["sentences_read"] == 4
    assert dec["dropped_exact"] == 1      # EVAL_EXACT
    assert dec["dropped_ngram"] == 1     # GOLD_NGRAM shares EVAL_LONG's grams
    assert dec["kept"] == 2
    # the joining of the survivors is exactly gold_text_and_targets of
    # the kept sentences
    kept_text, kept_targets = sd.gold_text_and_targets(
        [GOLD_CLEAN_1, GOLD_CLEAN_2], "en")
    assert manifest["gold"]["sentences"] == 4
    assert manifest["gold"]["chars"] == len(kept_text)
    # hard labels only at the two kept sentence ends (the dropped
    # sentences are gone from the joined gold text)
    assert list(np.flatnonzero(kept_targets == 255)) == [
        len(GOLD_CLEAN_1) - 1,
        len(GOLD_CLEAN_1) + 1 + len(GOLD_CLEAN_2) - 1]
    gold_rows = arrays["source"] == sd.SOURCE_GOLD
    assert gold_rows.any()
    # provenance of the index is recorded
    assert dec["index_built_at"] == idx.meta["built_at"]
    assert dec["index_sha256"] == hashlib.sha256(
        (Path(idx.index_dir) / "index.json").read_bytes()).hexdigest()
    assert dec["index_dir"] == str(Path(idx.index_dir))


def test_gold_decontam_joining_unchanged_for_kept(tmp_path):
    """Blocks from [contaminated, S2, S3] with decontamination ON are
    identical to blocks from [S2, S3] with decontamination OFF: the
    filter changes nothing but the dropped sentence."""
    write_toy_corpus(tmp_path)
    idx = build_toy_index(tmp_path, [EVAL_EXACT])
    dirty = toy_gold_dir(tmp_path, [EVAL_EXACT, GOLD_CLEAN_1,
                                    GOLD_CLEAN_2])
    clean = toy_gold_dir(tmp_path, [GOLD_CLEAN_1, GOLD_CLEAN_2])
    a_dirty, m_dirty = build_gold_blocks(tmp_path, dirty,
                                         decontam_index=idx)
    a_clean, m_clean = build_gold_blocks(tmp_path, clean,
                                         decontam_index=None)
    assert a_dirty["ids"].shape == a_clean["ids"].shape
    assert (a_dirty["ids"] == a_clean["ids"]).all()
    assert (a_dirty["targets"] == a_clean["targets"]).all()
    assert (a_dirty["view"] == a_clean["view"]).all()
    assert (a_dirty["source"] == a_clean["source"]).all()
    assert m_dirty["gold"]["chars"] == m_clean["gold"]["chars"]
    assert m_dirty["gold"]["repetitions"] == m_clean["gold"]["repetitions"]


def test_gold_decontam_disabled_keeps_everything(tmp_path):
    """decontam_index=None (the --gold-no-decontam ablation): nothing is
    dropped and the manifest says so."""
    write_toy_corpus(tmp_path)
    idx_unused = build_toy_index(tmp_path, [EVAL_EXACT])  # noqa: F841
    gold_root = toy_gold_dir(tmp_path, [EVAL_EXACT, GOLD_CLEAN_1])
    _arrays, manifest = build_gold_blocks(tmp_path, gold_root,
                                          decontam_index=None)
    dec = manifest["gold"]["decontam"]
    assert dec == {"enabled": False, "sentences_read": 2,
                   "dropped_exact": 0, "dropped_ngram": 0, "kept": 2}
    assert manifest["gold"]["chars"] == len(
        sd.gold_text_and_targets([EVAL_EXACT, GOLD_CLEAN_1], "en")[0])


def test_load_decontam_index_refuses_backend_mismatch(tmp_path):
    """An index built with a different hash backend must raise, not
    silently report zero contamination."""
    write_toy_corpus(tmp_path)
    idx = build_toy_index(tmp_path, [EVAL_EXACT])
    assert idx.meta["hash"] == C.HASH_BACKEND   # consistent in-process
    monkey = pytest.MonkeyPatch()
    monkey.setattr(C, "HASH_BACKEND", "a-different-backend")
    with pytest.raises(RuntimeError, match="not interchangeable"):
        sd.load_decontam_index(Path(idx.index_dir))
    monkey.undo()
    assert sd.load_decontam_index(Path(idx.index_dir)) is not None


def test_build_blocks_cli_records_gold_decontam(tmp_path):
    """build_blocks.py end to end: default ON drops the contaminated
    sentence and records counts + index provenance; --gold-no-decontam
    is logged and keeps everything."""
    write_toy_corpus(tmp_path)
    idx = build_toy_index(tmp_path, [EVAL_EXACT])
    gold_root = toy_gold_dir(tmp_path, [EVAL_EXACT, GOLD_CLEAN_1])

    def run(extra: list[str]) -> dict:
        out = tmp_path / ("blocks" + ("_dirty" if extra else "_clean"))
        r = subprocess.run(
            [sys.executable, str(BUILD_BLOCKS), "--langs", "en",
             "--corpus-root", str(tmp_path / "corpus"),
             "--targets-root", str(tmp_path / "targets"),
             "--views", "clean:0.5,nopunct_lower:0.5",
             "--piece-chars", "300", "--block-tokens", "32",
             "--gold-ud", str(gold_root), "--gold-weight", "0.5",
             "--seed", "0", "--threads", "1",
             "--decontam-index", str(idx.index_dir), "--out", str(out)]
            + extra,
            capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout + r.stderr
        return json.loads((out / "manifest.json").read_text(
            encoding="utf-8"))

    m_on = run([])
    top = m_on["gold_decontam"]
    assert top["enabled"] is True
    assert top["index_built_at"] == idx.meta["built_at"]
    assert top["index_sha256"] == hashlib.sha256(
        (Path(idx.index_dir) / "index.json").read_bytes()).hexdigest()
    dec = m_on["per_lang"]["en"]["gold"]["decontam"]
    assert dec["sentences_read"] == 2
    assert dec["dropped_exact"] == 1
    assert dec["kept"] == 1
    # only the clean sentence survives: the gold text has exactly one
    # boundary hard label per repetition piece
    assert m_on["per_lang"]["en"]["gold"]["chars"] == len(GOLD_CLEAN_1)
    assert m_on["per_lang"]["en"]["gold"]["sentences"] == 2

    m_off = run(["--gold-no-decontam"])
    assert m_off["gold_decontam"]["enabled"] is False
    dec_off = m_off["per_lang"]["en"]["gold"]["decontam"]
    assert dec_off["enabled"] is False
    assert dec_off["kept"] == 2 and dec_off["dropped_exact"] == 0
    assert m_off["per_lang"]["en"]["gold"]["chars"] == len(
        EVAL_EXACT) + 1 + len(GOLD_CLEAN_1)


# ---------------------------------------------------------------------------
# B: UD dev in model selection
# ---------------------------------------------------------------------------
def test_ud_treebank_for_lang_matches_the_benchmark():
    """The treebank map is the benchmark's own (language_info.csv):
    en -> UD_English-GUM, ko -> UD_Korean-Kaist (SATEVAL.md 1/3)."""
    assert st.ud_treebank_for_lang("en") == "UD_English-GUM"
    assert st.ud_treebank_for_lang("ko") == "UD_Korean-Kaist"
    with pytest.raises(KeyError):
        st.ud_treebank_for_lang("not-a-lang")


def write_toy_ud_dev(tmp_path: Path, sentences: list[str],
                     treebank: str = "UD_English-TOY") -> Path:
    root = tmp_path / "ud213"
    write_conllu(root / treebank / "en_toy-ud-dev.conllu", sentences)
    return root


def write_toy_evalsets(tmp_path: Path, lang: str,
                       sentences: list[str]) -> Path:
    d = tmp_path / "evalsets" / lang
    d.mkdir(parents=True, exist_ok=True)
    (d / "ud.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in
                sentences), encoding="utf-8")
    # a corrupted variant: present on disk, must be IGNORED by the
    # clean-file reader (rule C)
    (d / "ud-corrupted-asr-mosesne.jsonl").write_text(
        "".join(json.dumps(s.lower(), ensure_ascii=False) + "\n"
                for s in sentences), encoding="utf-8")
    return tmp_path / "evalsets"


def test_load_ud_dev_pack_joins_and_views(tmp_path):
    """The pack: SaT's join (preprocess + ' '), gold = sentence ends,
    views through make_views with the training offset alignment."""
    ud_root = write_toy_ud_dev(tmp_path, ["Cats sleep.", "  Dogs run!  "])
    evalsets = write_toy_evalsets(tmp_path, "en",
                                 [EVAL_EXACT, GOLD_CLEAN_1])
    got = st.load_ud_dev_pack(
        ud_root, "en", views=["clean", "nopunct_lower", "moses_lower"],
        treebank="UD_English-TOY", evalsets_dir=evalsets)
    assert got is not None
    pack, prov = got
    assert pack["clean"]["text"] == "Cats sleep. Dogs run!"
    assert pack["clean"]["gold"] == [11, 21]
    # clean view is always included even if not in `views`
    assert set(pack) == {"clean", "nopunct_lower", "moses_lower"}
    # the noisy views are make_views of the same text and the gold is
    # mapped through the SAME alignment the training targets use
    v = views_module.make_views([pack["clean"]["text"]],
                                "nopunct_lower", "en")[0]
    assert pack["nopunct_lower"]["text"] == v.text == "cats sleep dogs run"
    assert pack["nopunct_lower"]["gold"] == d0.map_offsets_clean_to_corr(
        [11, 21], v, 21)
    assert pack["nopunct_lower"]["gold"] == [10, 19]
    assert prov["treebank"] == "UD_English-TOY"
    assert prov["sentences"] == 2
    assert prov["separator"] == " "
    assert prov["evalset_overlap"]["overlap"] == 0
    assert prov["evalset_overlap"]["test_sentences"] == 2
    assert "ud-corrupted-asr-mosesne.jsonl" not in \
        prov["evalset_overlap"]["files"]


def test_load_ud_dev_pack_no_space_join(tmp_path):
    """zh/ja/km/my join with '' (SaT's separator for scripts without
    spaces) and the sentence ends are offsets in that joined text."""
    ud_root = tmp_path / "ud213"
    write_conllu(ud_root / "UD_Chinese-TOY" / "zh_toy-ud-dev.conllu",
                 ["猫が鳴いた。", "空は青い。"])
    evalsets = write_toy_evalsets(tmp_path, "zh", [GOLD_CLEAN_1])
    got = st.load_ud_dev_pack(
        ud_root, "zh", views=["clean"], treebank="UD_Chinese-TOY",
        evalsets_dir=evalsets)
    pack, prov = got
    assert pack["clean"]["text"] == "猫が鳴いた。空は青い。"
    assert pack["clean"]["gold"] == [6, 11]
    assert prov["separator"] == ""


def test_ud_dev_overlap_assertion(tmp_path):
    """An ELIGIBLE UD dev sentence (the index's own >=5-word rule) that
    occurs in a benchmark test set refuses the pack; the counts are
    reported for the clean case."""
    ud_root = write_toy_ud_dev(tmp_path, ["Cats sleep.",
                                          "THE QUICK BROWN FOX jumps "
                                          "over the lazy dog!!"])
    evalsets = write_toy_evalsets(tmp_path, "en", [EVAL_EXACT])
    with pytest.raises(AssertionError, match="evaluation-clean"):
        st.load_ud_dev_pack(ud_root, "en", views=["clean"],
                            treebank="UD_English-TOY",
                            evalsets_dir=evalsets)
    counts = st.assert_ud_dev_not_in_evalsets(
        "en", ["Cats sleep.", "totally unrelated text here"], evalsets)
    assert counts["overlap"] == 0
    assert counts["overlap_eligible"] == 0
    assert counts["ud_dev_sentences"] == 2
    assert counts["test_sentences"] == 1
    assert counts["distinct_normalized_test_sentences"] == 1


def test_ud_dev_fragment_overlap_reported_not_fatal(tmp_path):
    """A SUB-eligible fragment overlap ('Oh.' - the measured en GUM dev
    situation, 40 such fragments) does not refuse the pack: the index's
    own eligibility rule says those sentences are too generic to
    protect, and the counts report the raw overlap anyway."""
    ud_root = write_toy_ud_dev(tmp_path, ["Oh.", "Cats sleep on mats."])
    evalsets = write_toy_evalsets(tmp_path, "en", ["Oh."])
    got = st.load_ud_dev_pack(ud_root, "en", views=["clean"],
                              treebank="UD_English-TOY",
                              evalsets_dir=evalsets)
    assert got is not None
    pack, prov = got
    ov = prov["evalset_overlap"]
    assert ov["overlap"] == 1            # 'Oh.' really is in the test set
    assert ov["overlap_eligible"] == 0    # but too generic to protect
    assert pack["clean"]["text"] == "Oh. Cats sleep on mats."
    assert ov["overlap_examples"][0]["sentence"] == "Oh."


def test_ud_dev_pack_missing_dev_file(tmp_path):
    """No dev conllu under the treebank -> None (caller skips)."""
    root = tmp_path / "ud213"
    (root / "UD_English-TOY").mkdir(parents=True)
    assert st.load_ud_dev_pack(
        root, "en", views=["clean"], treebank="UD_English-TOY",
        evalsets_dir=tmp_path / "evalsets") is None


def test_dev_criterion_two_source_combinations():
    """The documented combination: default = MEAN of the web and UD
    macro criteria (each the original rule over its own languages);
    'web'/'ud'/weights select or weight the sources."""
    grid = [0.1, 0.2, 0.3]
    web = {"en": {"clean": {"f1_by_threshold": [0.9, 0.95, 0.8]},
                  "nopunct_lower": {"f1_by_threshold": [0.7, 0.8, 0.6]}}}
    ud = {"en": {"clean": {"f1_by_threshold": [0.5, 0.6, 0.4]},
                 "moses_lower": {"f1_by_threshold": [0.3, 0.4, 0.2]}}}
    # web macro at t: [.8, .875, .7]; ud macro at t: [.4, .5, .3]
    crit = st.dev_criterion(web, grid=grid, ud_per_lang_grid=ud)
    assert crit["threshold"] == 0.2
    assert abs(crit["criterion"] - 0.6875) < 1e-9
    assert crit["per_source_criterion_by_threshold"]["web"] == \
        pytest.approx([0.8, 0.875, 0.7])
    assert crit["per_source_criterion_by_threshold"]["ud"] == \
        pytest.approx([0.4, 0.5, 0.3])
    assert st.dev_criterion(web, grid=grid, ud_per_lang_grid=ud,
                            mix="web")["criterion"] == pytest.approx(0.875)
    assert st.dev_criterion(web, grid=grid, ud_per_lang_grid=ud,
                            mix="ud")["criterion"] == pytest.approx(0.5)
    crit_w = st.dev_criterion(web, grid=grid, ud_per_lang_grid=ud,
                              mix="web:3,ud:1")
    assert crit_w["criterion"] == pytest.approx((3 * 0.875 + 0.5) / 4)
    # web only (no ud grid): the original single-source behavior
    crit_web_only = st.dev_criterion(web, grid=grid)
    assert crit_web_only["criterion"] == pytest.approx(0.875)
    assert crit_web_only["threshold"] == 0.2


def test_parse_dev_mix():
    assert st.parse_dev_mix("mean") == {"web": 1.0, "ud": 1.0}
    assert st.parse_dev_mix(None) == {"web": 1.0, "ud": 1.0}
    assert st.parse_dev_mix("web") == {"web": 1.0, "ud": 0.0}
    assert st.parse_dev_mix("ud") == {"ud": 1.0, "web": 0.0}
    assert st.parse_dev_mix("web:2,ud:1") == {"web": 2.0, "ud": 1.0}
    with pytest.raises(ValueError):
        st.parse_dev_mix("web:1,opus:2")
    with pytest.raises(ValueError):
        st.parse_dev_mix("web:-1")


def test_evaluate_dev_reports_sources_separately(tmp_path):
    """evaluate_dev: web and UD grids/summaries stay separate; the
    criterion combines them; the summaries name lang/view per source."""
    from microsplit.students import LocalSubwordTransformer, S1Config

    write_toy_corpus(tmp_path)
    ud_root = write_toy_ud_dev(tmp_path, ["Cats sleep.", "Dogs run!"])
    evalsets = write_toy_evalsets(tmp_path, "en", [EVAL_EXACT])
    torch.manual_seed(0)
    cfg = S1Config("toy_2L_d32_w16", layers=2, d_model=32, window=16,
                   chunk=128, vocab=250002, threshold=0.5)
    model = LocalSubwordTransformer(cfg)
    web_pack = st.load_dev_pack(tmp_path, "en", dev_chars=400,
                                views=["clean", "nopunct_lower"])
    got = st.load_ud_dev_pack(
        ud_root, "en", views=["clean", "nopunct_lower", "moses_lower"],
        treebank="UD_English-TOY", evalsets_dir=evalsets)
    ud_pack, _prov = got
    res = st.evaluate_dev(model, {"en": web_pack}, {"en": ud_pack},
                          mix="mean")
    assert set(res["per_lang"]) == {"en"}
    assert set(res["ud_per_lang"]) == {"en"}
    assert "en/clean" in res["views_summary"]
    assert "en/clean" in res["ud_views_summary"]
    assert res["mix"] == {"web": 1.0, "ud": 1.0}
    assert res["threshold"] in st.THRESHOLD_GRID
    web_crit = st.dev_criterion(res["per_lang"])
    ud_crit = st.dev_criterion(res["ud_per_lang"])
    i = st.THRESHOLD_GRID.index(res["threshold"])
    assert res["criterion"] == pytest.approx(
        0.5 * (web_crit["criterion_by_threshold"][i]
               + ud_crit["criterion_by_threshold"][i]))
    # mix="web" selects on the web macro alone (its own argmax)
    res_web = st.evaluate_dev(model, {"en": web_pack}, {"en": ud_pack},
                              mix="web")
    assert res_web["criterion"] == pytest.approx(web_crit["criterion"])
    assert res_web["threshold"] == web_crit["threshold"]


# ---------------------------------------------------------------------------
# D: batched views (ONE make_views call per (lang, kind))
# ---------------------------------------------------------------------------
def test_batched_views_identical_to_per_piece(tmp_path):
    """build_language through ONE make_views call per (lang, kind) is
    byte-identical to the per-piece make_view path: same arrays, same
    manifest (gold included, all five view kinds)."""
    write_toy_corpus(tmp_path, n_chars=4200)
    gold_root = toy_gold_dir(
        tmp_path, [GOLD_CLEAN_1, GOLD_CLEAN_2, EVAL_EXACT])
    views = {"clean": 0.2, "nopunct_lower": 0.2, "moses_lower": 0.2,
             "lower": 0.2, "moses_nopunct": 0.2}
    common = dict(
        lang="en", corpus_root=tmp_path / "corpus",
        targets_root=tmp_path / "targets", views=views,
        piece_chars=1500, block_tokens=32, chars_cap=None,
        gold_files=sd.find_gold_files(gold_root, ["en"])["en"],
        gold_weight=0.2, seed=0)
    a_batched, m_batched = sd.build_language(**common)
    a_piece, m_piece = sd.build_language(**common,
                                         make_view=views_module.make_view)
    assert a_batched["ids"].shape == a_piece["ids"].shape
    assert np.array_equal(a_batched["ids"], a_piece["ids"])
    assert np.array_equal(a_batched["targets"], a_piece["targets"])
    assert np.array_equal(a_batched["view"], a_piece["view"])
    assert np.array_equal(a_batched["source"], a_piece["source"])
    assert (a_batched["source"] == sd.SOURCE_GOLD).any()
    assert m_batched == m_piece


def test_map_piece_targets_matches_piece_targets():
    """The extracted per-piece mapping used by the batched path equals
    the original piece_targets for every kind."""
    text = "Cats sleep. Dogs run! It's fine; İstanbul'da 200 kişi."
    n = len(text)
    t_u8 = np.zeros(n, dtype=np.uint8)
    for i, ch in enumerate(text):
        if ch in ".!;" and i + 1 < n:
            t_u8[i] = 255
    for kind in views_module.VIEW_KINDS:
        view = views_module.make_view(text, kind, "en")
        got = sd.map_piece_targets(text, 0, n, t_u8, view)
        want = sd.piece_targets(text, 0, n, t_u8,
                                views_module.make_view, kind, "en")
        assert got[0] == want[0]
        np.testing.assert_array_equal(got[1], want[1])


# ---------------------------------------------------------------------------
# CLI: train_student.py with the UD dev source
# ---------------------------------------------------------------------------
def test_train_student_cli_ud_dev(tmp_path):
    """train_student.py end to end on toy data: UD dev packs load, the
    overlap check runs, dev_log carries BOTH sources and the combined
    criterion, run_config records the UD provenance."""
    write_toy_corpus(tmp_path)
    # toy blocks with a manifest train_student.py can read
    # (block_tokens 512 > window 128 of s1_6L_d192_w128, so the edge
    # mask is non-empty)
    views = {"clean": 0.5, "nopunct_lower": 0.5}
    arrays, lang_manifest = sd.build_language(
        "en", tmp_path / "corpus", tmp_path / "targets", views,
        300, 512, None, [], 0.0, 0)
    data_dir = tmp_path / "student"
    data_dir.mkdir(parents=True, exist_ok=True)
    sd.savez_atomic(data_dir / "en.npz", **arrays)
    manifest = dict(lang_manifest)
    manifest.update({
        "langs": ["en"], "block_tokens": 512,
        "corpus_root": str(tmp_path / "corpus"),
        "targets_root": str(tmp_path / "targets"),
        "views": views,
        "view_kinds": sd.view_kinds_order(views)})
    (data_dir / "manifest.json").write_text(json.dumps(manifest),
                                             encoding="utf-8")

    ud_root = write_toy_ud_dev(tmp_path, ["Cats sleep.", "Dogs run!"],
                               treebank="UD_English-GUM")
    evalsets = write_toy_evalsets(tmp_path, "en", [EVAL_EXACT])
    out = tmp_path / "run"
    r = subprocess.run(
        [sys.executable, str(TRAIN_STUDENT),
         "--config", "s1_6L_d192_w128", "--data", str(data_dir),
         "--out", str(out), "--seed", "0", "--threads", "1",
         "--batch", "2", "--max-steps", "2", "--warmup", "1",
         "--embed-init", "random", "--save-every", "2",
         "--eval-every", "0", "--dev-langs", "en", "--dev-chars",
         "400", "--ud-dev-root", str(ud_root), "--evalsets-dir",
         str(evalsets), "--dev-criterion-mix", "mean", "--fresh"],
        capture_output=True, text=True, timeout=590)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[ud-dev en]" in r.stdout
    assert "overlap check: 0 eligible / 0 raw of" in r.stdout
    dev = [json.loads(line) for line in
           (out / "dev_log.jsonl").read_text(encoding="utf-8")
           .splitlines()]
    assert dev and dev[0]["step"] == 0
    rec = dev[0]
    assert "views_summary" in rec and "ud_views_summary" in rec
    assert "en/clean" in rec["views_summary"]
    assert "en/clean" in rec["ud_views_summary"]
    # UD dev evaluates every TRAINED view (here clean + nopunct_lower)
    assert "en/nopunct_lower" in rec["ud_views_summary"]
    assert rec["threshold"] in st.THRESHOLD_GRID
    assert "per_source_f1_by_threshold" in rec
    run_cfg = json.loads((out / "run_config.json").read_text(
        encoding="utf-8"))
    prov = run_cfg["ud_dev_provenance"]["en"]
    assert prov["treebank"] == "UD_English-GUM"
    assert prov["evalset_overlap"]["overlap"] == 0
    assert run_cfg["dev_criterion_mix"] == "mean"
