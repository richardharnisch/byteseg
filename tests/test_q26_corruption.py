"""Q26b: the sacrene corruption build (sacremoses 0.1.0, no escaping).

Pins the two Perl-Moses artefacts sacrene removes
(results/sateval/q26/Q26_CORRUPTED.md): the Perl tokenizer splits
Devanagari conjuncts at every virama and the Perl detokenizer joins all
Korean words; sacremoses does neither.  Also pins: sacrene's determinism
and its two character-removal rules (the authors' code: separator-''
languages and sacremoses construction failures), the Moses view kinds'
backend switch (``microsplit.views.MOSES_BACKEND``) with the SAME
last-kept-character target rule as the Perl backend, and the sacrene
variant plumbing (final_eval dataset names, run_eval/compare CLI,
phase1 scripts, run_repro's --corrupt-suffix) plus the trainer's
--moses-backend flag recorded in config.json and run_spec.

The Perl backend of the Moses view kinds is D16's decided default; this
file must not change it (the lead decides).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microsplit import distill0 as d0  # noqa: E402
from microsplit import views  # noqa: E402
from microsplit import final_eval as fe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILD_EVALSETS = ROOT / "scripts" / "sateval" / "build_evalsets.py"


def load_builder():
    """scripts/sateval/build_evalsets.py as a module (cached by views)."""
    spec = importlib.util.spec_from_file_location("build_evalsets",
                                                  BUILD_EVALSETS)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("build_evalsets", mod)
    spec.loader.exec_module(mod)
    return mod


def load_script(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def backend():
    """Restore microsplit.views.MOSES_BACKEND after a switching test."""
    saved = views.MOSES_BACKEND
    try:
        yield saved
    finally:
        views.MOSES_BACKEND = saved


# ---------------------------------------------------------------------------
# the two artefacts (Q26_CORRUPTED.md section 1)
# ---------------------------------------------------------------------------
HI = "इसके अतिरिक्त, “क्षेत्रीय विकास” की योजना बनी।"
KO = "그는 집에 갔다."
RU = "Москва—Питер — это далеко."
HI_PERL = "इसके अतिरिक ् त क ् षेत ् रीय विकास की योजना बनी"
HI_SACRE = "इसके अतिरिक्त क्षेत्रीय विकास की योजना बनी"


def test_perl_splits_the_hindi_conjunct_and_sacrene_does_not():
    be = load_builder()
    perl = be.corrupt_asr_moses([HI], "hi", no_escape=True)[0]
    sacre = be.corrupt_asr_sacrene([HI], "hi")[0]
    assert perl == HI_PERL        # the virama artefact: ' ् ' everywhere
    assert " ् " in perl and " ् " not in sacre
    assert sacre == HI_SACRE      # क्षेत्रीय keeps its conjuncts


def test_perl_joins_korean_words_and_sacrene_does_not():
    be = load_builder()
    perl = be.corrupt_asr_moses([KO], "ko", no_escape=True)[0]
    sacre = be.corrupt_asr_sacrene([KO], "ko")[0]
    assert perl == "그는집에갔다"  # the CJK rule applied to Hangul
    assert sacre == "그는 집에 갔다"


def test_ru_agrees_between_the_backends():
    be = load_builder()
    perl = be.corrupt_asr_moses([RU], "ru", no_escape=True)[0]
    sacre = be.corrupt_asr_sacrene([RU], "ru")[0]
    assert perl == sacre == "москва питер это далеко"


# ---------------------------------------------------------------------------
# sacrene determinism and the authors' character-removal rules
# ---------------------------------------------------------------------------
SENTS = {
    "hi": [HI, "मैं घर गया। वह बाज़ार गई।"],
    "ko": [KO, "서울은 한국의 수도이다."],
    "ru": [RU, "Как дела? Хорошо, спасибо."],
    "en": ["Mr. Smith went to Washington; he didn't stay.",
           "İstanbul'a gidelim."],
    "tr": ["İstanbul'a gidelim.", "Bugün hava çok güzel."],
}


def test_sacrene_determinism():
    be = load_builder()
    for lang, sents in SENTS.items():
        first = be.corrupt_asr_sacrene(sents, lang)
        # a second run through FRESH objects (clear the pair cache)
        be.corrupt_asr_sacrene.__defaults__[-1].clear()
        second = be.corrupt_asr_sacrene(sents, lang)
        assert first == second, lang


def test_sacrene_no_whitespace_langs_use_character_removal():
    """ja/zh (separator '') follow the authors' code: character removal,
    not Moses - and lower=False is the same removal without .lower()."""
    be = load_builder()
    sents = ["これは、テストです。", "你好世界！"]
    for lang in ("ja", "zh"):
        assert be.corrupt_asr_sacrene(sents, lang) == \
            be.corrupt_asr_char(sents, lang)
        assert be.corrupt_asr_sacrene(sents, lang, lower=False) == [
            be.preprocess_sentence(
                "".join(c for c in s if c not in be.PUNCT_CHARS))
            for s in sents]


def test_sacrene_construction_failure_falls_back(monkeypatch, capsys):
    """A language whose sacremoses objects fail to construct uses
    character removal (the language is printed), as in the authors'
    code.  The lazy import is made to fail; the language 'xx' has no
    cached pair."""
    be = load_builder()
    monkeypatch.setitem(sys.modules, "sacremoses.tokenize", None)
    sents = ["One two three.", "Four five!"]
    got = be.corrupt_asr_sacrene(sents, "xx")
    assert got == be.corrupt_asr_char(sents, "xx")
    assert "xx" in capsys.readouterr().out
    assert be.corrupt_asr_sacrene(sents, "xx", lower=False) == [
        be.preprocess_sentence(
            "".join(c for c in s if c not in be.PUNCT_CHARS))
        for s in sents]


def test_sacrene_no_whitespace_cache_is_per_language():
    """The no-whitespace rule fires before the cache, so a cached pair
    from another language never leaks a Moses corruption into ja/zh."""
    be = load_builder()
    be.corrupt_asr_sacrene(["Just warming the cache."], "en")
    assert " " in be.corrupt_asr_sacrene(["그는 집에"], "ko")[0]
    sents = ["これは、テストです。"]
    assert be.corrupt_asr_sacrene(sents, "ja") == be.corrupt_asr_char(
        sents, "ja")


# ---------------------------------------------------------------------------
# the view backend switch and its target mapping
# ---------------------------------------------------------------------------
def _last_kept_pos(view, clean_idx):
    return max((int(p) for p, k in zip(view.corr_pos_of_kept,
                                      view.kept_clean_idx)
                if k <= clean_idx), default=-1)


def _lands_on_last_kept(view, clean, clean_idx, value=1.0):
    """One boundary after clean character `clean_idx`: mapped through
    views.map_clean_probs_view + spread_full it must sit (with `value`)
    on the LAST kept view character at or before the clean index."""
    probs = np.zeros(len(clean))
    probs[clean_idx] = value
    spread = d0.spread_full(
        views.map_clean_probs_view(probs, view, len(clean)), str(view))
    last = _last_kept_pos(view, clean_idx)
    assert last >= 0
    assert spread[last] == value
    # nothing before the last kept position carries the boundary
    assert (spread[:last] == 0).all()
    return int(spread.argmax()), last


def test_default_backend_is_perl(backend):
    assert backend == "perl" == views.MOSES_BACKEND
    be = load_builder()
    hi_view = views.make_view(HI, "moses_lower", "hi")
    assert str(hi_view) == HI_PERL      # D16's decided build is the default


def test_backend_switch_changes_the_moses_kinds_only(backend):
    be = load_builder()
    hi_view = views.make_view(HI, "moses_lower", "hi")
    clean_view = views.make_view(HI, "clean", "hi")
    lower_view = views.make_view(HI, "lower", "hi")
    np_view = views.make_view(HI, "nopunct_lower", "hi")
    views.MOSES_BACKEND = "sacre"
    hi_view2 = views.make_view(HI, "moses_lower", "hi")
    assert str(hi_view2) == HI_SACRE == \
        be.corrupt_asr_sacrene([HI], "hi")[0]
    assert str(hi_view) != str(hi_view2)
    # every other kind is backend-free
    assert views.make_view(HI, "clean", "hi") == clean_view
    assert views.make_view(HI, "lower", "hi") == lower_view
    assert views.make_view(HI, "nopunct_lower", "hi") == np_view
    # moses_nopunct under sacre = the sacrene pipeline minus .lower()
    tr = "İstanbul'a gidelim."
    assert str(views.make_view(tr, "moses_nopunct", "tr")) == \
        be.corrupt_asr_sacrene([tr], "tr", lower=False)[0]
    assert str(views.make_view(tr, "moses_lower", "tr")) == \
        be.corrupt_asr_sacrene([tr], "tr")[0]
    views.MOSES_BACKEND = "nonsense"
    with pytest.raises(ValueError, match="MOSES_BACKEND"):
        views.make_view(KO, "moses_lower", "ko")


@pytest.mark.parametrize("lang,text", [
    ("hi", HI), ("ko", KO), ("ru", RU), ("tr", "İstanbul'a gidelim."),
    ("en", "Mr. Smith went to Washington; he didn't stay."),
])
def test_sacrene_view_alignment_invariants(lang, text, backend):
    """Under the sacre backend both Moses kinds carry the CorruptView
    alignment: one entry per NON-SPACE view character, non-decreasing
    clean indices, and every view character's key occurs in its clean
    source's key (the _align_view contract, Q6)."""
    views.MOSES_BACKEND = "sacre"
    for kind in ("moses_lower", "moses_nopunct"):
        v = views.make_view(text, kind, lang)
        n_ns = sum(1 for c in str(v) if not c.isspace())
        assert len(v.corr_pos_of_kept) == n_ns == len(v.kept_clean_idx)
        assert (np.diff(v.kept_clean_idx) >= 0).all()
        for cpos, cidx in zip(v.corr_pos_of_kept, v.kept_clean_idx):
            vk = views._kd(str(v)[cpos])
            ck = views._kd(text[cidx])
            assert vk and (vk in ck or ck in vk), (kind, lang, cpos)


@pytest.mark.parametrize("lang,text,idx", [
    # a boundary right at a dropped punctuation token and one mid-word
    ("hi", HI, 14),          # the ',' after अतिरिक्त is dropped
    ("hi", HI, 12),
    ("ko", KO, 3),
    ("ru", RU, 6),
    ("tr", "İstanbul'a gidelim.", 0),   # an expansion (İ -> i + U+0307)
])
def test_sacrene_targets_land_on_the_last_kept_character(lang, text, idx,
                                                          backend):
    """The sacre backend maps targets through the SAME rule as the Perl
    backend: a boundary after clean character i lands on the LAST kept
    view character at or before i, and an expansion's value lands on the
    LAST view character of the run (map_clean_probs_view)."""
    views.MOSES_BACKEND = "sacre"
    v = views.make_view(text, "moses_lower", lang)
    argmax, last = _lands_on_last_kept(v, text, idx)
    assert argmax == last
    if lang == "tr":       # İ expands to i + U+0307: only U+0307 carries it
        exp = [int(p) for p, k in zip(v.corr_pos_of_kept, v.kept_clean_idx)
               if k == 0]
        assert len(exp) == 2 and argmax == exp[-1]
        probs = np.zeros(len(text))
        probs[0] = 1.0
        spread = d0.spread_full(
            views.map_clean_probs_view(probs, v, len(text)), str(v))
        assert (spread[exp[:-1]] == 0).all() and spread[exp[-1]] == 1.0


def test_target_rule_is_the_same_under_the_perl_backend(backend):
    """The same one-hot probe under the perl backend obeys the same
    last-kept-character rule (so the backend switch changes the view
    text, not the target convention)."""
    text = "Good day, sir!"
    views.MOSES_BACKEND = "perl"
    v = views.make_view(text, "moses_lower", "en")
    comma = text.index(",")
    assert _lands_on_last_kept(v, text, comma) == _lands_on_last_kept(
        v, text, comma - 1)
    views.MOSES_BACKEND = "sacre"
    v2 = views.make_view(text, "moses_lower", "en")
    assert _lands_on_last_kept(v2, text, comma) == _lands_on_last_kept(
        v2, text, comma - 1)


# ---------------------------------------------------------------------------
# variant plumbing: sacrene accepted wherever mosesne is
# ---------------------------------------------------------------------------
def test_final_eval_dataset_names():
    assert fe.dataset_filename("ud", "sacrene") == \
        "ud-corrupted-asr-sacrene.jsonl"
    # D19: "corrupted" is the adopted build, sacrene (was mosesne, D16)
    assert fe.dataset_filename("ud", "corrupted") == \
        fe.dataset_filename("ud", "sacrene") == \
        "ud-corrupted-asr-sacrene.jsonl"
    assert fe.dataset_filename("ud", "mosesne") == \
        "ud-corrupted-asr-mosesne.jsonl"
    assert fe.dataset_filename("ud", "moses") == \
        "ud-corrupted-asr-moses.jsonl"
    assert fe.DEFAULT_VARIANTS == ["clean", "corrupted"]
    with pytest.raises(ValueError, match="unknown variant 'sacrene2'"):
        fe.dataset_filename("ud", "sacrene2")
    root = Path("/x")
    assert fe.evalset_path(root, "hi", "opus100", "sacrene") == \
        Path("/x/hi/opus100-corrupted-asr-sacrene.jsonl")


def test_compare_variant_seed_table():
    cmp = load_script("final_eval_compare",
                      "scripts/final_eval/compare.py")
    assert "sacrene" in cmp.VARIANT_ORDER
    assert cmp.VARIANT_SEED_INDEX["sacrene"] == 3
    assert cmp.VARIANT_SEED_INDEX["clean"] == 0
    assert cmp.VARIANT_SEED_INDEX["mosesne"] == \
        cmp.VARIANT_SEED_INDEX["corrupted"] == 1
    assert cmp.VARIANT_SEED_INDEX["moses"] == 2


def test_run_eval_and_run_repro_accept_sacrene():
    """--variants sacrene (run_eval) and --corrupt-suffix sacrene
    (run_repro) are accepted CLI values."""
    for script, needle in (
            ("scripts/final_eval/run_eval.py", "--variants"),
            ("scripts/sateval/run_repro.py", "--corrupt-suffix")):
        r = subprocess.run([sys.executable, str(ROOT / script), "--help"],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, script
        assert needle in r.stdout
        assert "sacrene" in r.stdout, script


def test_phase1_sh_accepts_sacrene():
    sh = (ROOT / "scripts/student/run_pipeline.sh").read_text(encoding="utf-8")
    assert "mosesne|moses|sacrene)" in sh
    r = subprocess.run(["bash", "-n", str(ROOT / "scripts/student/run_pipeline.sh")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


def test_phase1_required_data_knows_sacrene():
    prd = load_script("phase1_required_data",
                      "scripts/student/phase1_required_data.py")
    assert "sacrene" in prd.DEV_VARIANTS
    assert prd.DEV_VARIANTS[:3] == ("clean", "mosesne", "moses")


def test_phase1_candidate_recall_measures_sacrene_cells(tmp_path):
    """--variants sacrene reads the cells' own -corrupted-asr-sacrene
    files (the same measurement path as mosesne)."""
    root = tmp_path / "devsets"
    lang_dir = root / "a"
    lang_dir.mkdir(parents=True)
    sents = ["Alpha beta gamma.", "Delta epsilon!", "Zeta eta theta."]
    for variant in ("", "-corrupted-asr-mosesne", "-corrupted-asr-sacrene"):
        p = lang_dir / f"ud{variant}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for s in sents:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    out = tmp_path / "recall.json"
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/student/phase1_candidate_recall.py"),
         "--devsets-root", str(root), "--langs", "a", "--datasets", "ud",
         "--variants", "clean", "mosesne", "sacrene", "--out", str(out)],
        capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    doc = json.loads(out.read_text(encoding="utf-8"))
    cells = doc["records"]
    sac = next(c for c in cells if c["variant"] == "sacrene")
    mos = next(c for c in cells if c["variant"] == "mosesne")
    assert sac["chars"] == mos["chars"]        # same sentences, same text
    assert sac["gold"] == mos["gold"] == 2


# ---------------------------------------------------------------------------
# the trainer's --moses-backend flag
# ---------------------------------------------------------------------------
def load_trainer():
    spec = importlib.util.spec_from_file_location(
        "train_byte_student",
        ROOT / "scripts/student/train_byte_student.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_byte_student"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_trainer_flag_default_and_choices():
    trainer = load_trainer()
    a = trainer.parse_args(["--name", "x", "--data", "{}"])
    assert a.moses_backend == "perl"          # the default is unchanged
    b = trainer.parse_args(["--name", "x", "--data", "{}",
                            "--moses-backend", "sacre"])
    assert b.moses_backend == "sacre"
    with pytest.raises(SystemExit):
        trainer.parse_args(["--name", "x", "--data", "{}",
                            "--moses-backend", "bogus"])


WORDS = ["abra", "kad", "zol", "mir", "tash", "vel", "om", "sus"]


def _tiny_trainer_args(tmp_path, extra=()):
    """A minimal synthetic corpus for a 2-step training run."""
    import random

    from microsplit import byte_student as bs
    from microsplit import distill0 as d0
    from microsplit.corpus import TargetStoreWriter

    rng = random.Random(3)
    work = tmp_path / "work"
    docs = [(f"syn-{i:02d}",
             " ".join(" ".join(rng.choice(WORDS) for _ in range(6))
                      .capitalize() + "." for _ in range(4)), [])
            for i in range(4)]
    tdir = work / "syn.web-00000.targets"
    w = TargetStoreWriter(tdir, teacher="synthetic",
                          shard_meta={"shard": "syn.web-00000.jsonl"})
    lines = []
    for did, text, pb in docs:
        raw = np.full(len(text), 0.02)
        for i, c in enumerate(text):
            if c == "." and (i + 1 == len(text) or text[i + 1] == " "):
                raw[i] = 1.0
        w.add(did, d0.quantize_u8(d0.spread_full(raw, text)))
        lines.append(json.dumps({"id": did, "text": text, "pb": pb}))
    w.close()
    shard = work / "syn.web-00000.jsonl"
    shard.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tb = work / "ud" / "UD_Synthetic-Synth"
    tb.mkdir(parents=True, exist_ok=True)
    with open(tb / "sy_syn-ud-train.conllu", "w", encoding="utf-8") as f:
        for i in range(8):
            f.write(f"# text = Abra kad zol mir. Tash vel om {i}.\n"
                    "1\tw\t_\t_\n\n")
    with open(tb / "sy_syn-ud-dev.conllu", "w", encoding="utf-8") as f:
        for i in range(4):
            f.write(f"# text = Sus rat vel om. Kad dun far {i}.\n"
                    "1\tw\t_\t_\n\n")
    data = {"web": [{"lang": "syn",
                     "shards": [{"targets_dir": str(tdir),
                                 "text_shard": str(shard)}], "chars": 0}],
            "gold": [{"lang": "syn",
                      "files": [str(tb / "sy_syn-ud-train.conllu")]}]}
    (work / "data.json").write_text(json.dumps(data), encoding="utf-8")
    return (["--name", "q26b", "--dim", "16", "--width", "24",
             "--dilations", "1,2,4,8,16,32", "--device", "cpu",
             "--steps", "2", "--batch", "4", "--lr", "3e-3",
             "--warmup", "1", "--window", "512",
             "--views", "clean:0.5,moses_lower:0.5",
             "--data", str(work / "data.json"),
             "--ud-root", str(work / "ud"),
             "--dev-treebank", "syn=UD_Synthetic-Synth",
             "--dev-views", "clean", "--dev-criterion", "clean",
             "--eval-every", "0", "--save-every", "1",
             "--log-every", "1000", "--threads", "2",
             "--out", str(tmp_path / "runs")] + list(extra)), work


def test_trainer_records_backend_and_resume_refuses(tmp_path, monkeypatch):
    """--moses-backend sacre is recorded in config.json AND in run_spec,
    and a resume with a different backend is refused (R3 issue 2's
    rule extends to the backend)."""
    from microsplit import byte_student as bs

    def fake_filter(sentences, lang):
        return sentences, {"kept": len(sentences), "read": len(sentences),
                           "note": "stub (tests)"}

    monkeypatch.setattr(bs, "load_selection_filter",
                        lambda strict=True: fake_filter)
    trainer = load_trainer()
    args, _work = _tiny_trainer_args(tmp_path)
    assert trainer.main(args + ["--moses-backend", "sacre"]) == 0
    run = tmp_path / "runs" / "q26b"
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["moses_backend"] == "sacre"
    import torch
    st = torch.load(run / "last.pt", map_location="cpu",
                    weights_only=False)
    assert st["run_spec"]["moses_backend"] == "sacre"
    # resume with another backend: refused, exactly like any other
    # run_spec difference
    r = trainer.main(args + ["--moses-backend", "sacre", "--resume",
                             "--stop-after", "2"])
    assert r == 0                      # same backend: resume is fine
    with pytest.raises(SystemExit, match="moses_backend"):
        trainer.main(args + ["--moses-backend", "perl", "--resume"])
