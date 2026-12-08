"""Release checks (Q28): the secrets scan over the whole git history,
the anonymity scan of paper/, and the privacy verdict.

Synthetic git repositories in tmp_path carry made-up secrets (all
values below are fake) planted in an OLD commit that the tip no longer
contains, proving the history scan finds, masks and allow-lists them.
The anonymity checks run on a synthetic .tex tree and tiny
hand-crafted PDFs.  No test touches the network: check_private is
exercised through its pure status-to-verdict mapping.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "release"
PY = sys.executable

# --- made-up secrets (never real) ------------------------------------------

GHP = b"ghp_FAKE0123456789abcdefghij"
HFT = b"hf_FAKE0123456789abcdefghijklmnopqrst"
KEY_BLOCK = b"-----BEGIN RSA PRIVATE KEY-----\nMIIEpA fake key material\n" \
            b"-----END RSA PRIVATE KEY-----"
SK = b"sk-ant-FAKE0123456789abcdefghij"
AWS = b"AKIAFAKE0123456789AB"
URL = b"https://alice:secretpw@example.com/path"
ASSIGNED = b'MISTRAL_API_KEY = "FAKE0123456789abcdefghij23"'
PWD = b'password = "FAKEpassw0rd12345678"'

MASKS = {
    "github_token": "ghp_***",
    "hf_token": "hf_F***",
    "private_key": "----***",
    "sk_key": "sk-a***",
    "aws_key": "AKIA***",
    "url_credentials": "alic***",
    "assigned_secret": "FAKE***",
}


# --- helpers ---------------------------------------------------------------

def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    return repo


def commit(repo: Path, message: str) -> str:
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=Test", "-c", "user.email=t@example.com",
        "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD").strip()


def write(repo: Path, rel: str, data: bytes) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def run_secrets(repo: Path, allowlist: Path | None = None,
                extra: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    cmd = [PY, str(SCRIPTS / "check_secrets.py"), "--repo", str(repo),
           *extra]
    cmd += ["--allowlist",
            str(allowlist if allowlist else repo / "allowlist.json")]
    return subprocess.run(cmd, capture_output=True, text=True)


def secrets_json(proc: subprocess.CompletedProcess) -> dict:
    return json.loads(proc.stdout)


def run_anonymity(paper: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PY, str(SCRIPTS / "check_anonymity.py"),
         "--paper-dir", str(paper)],
        capture_output=True, text=True)


def make_pdf(path: Path, text: str, author: str = "") -> None:
    """A minimal valid one-page PDF with /Author metadata and text."""

    def esc(s: str) -> str:
        return s.replace("\\", r"\\").replace("(", r"\(") \
               .replace(")", r"\)")

    stream = f"BT /F1 12 Tf 72 720 Td ({esc(text)}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        "/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Author ({esc(author)}) /Producer (pytest) >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj.encode() + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R "
            f"/Info 6 0 R >>\nstartxref\n{xref_at}\n%%EOF").encode()
    path.write_bytes(bytes(out))


def plant_old_secrets(repo: Path) -> tuple[str, str]:
    """A first commit full of fake secrets, removed by the second."""
    content = (b"# old local config\n"
               b"github token: " + GHP + b"\n"
               b"hf token: " + HFT + b"\n"
               b"aws: " + AWS + b"\n"
               b"endpoint: " + URL + b"\n"
               + KEY_BLOCK + b"\n"
               + ASSIGNED + b"\n"
               + PWD + b"\n"
               b"openai: " + SK + b"\n")
    write(repo, "config/secret.txt", content)
    write(repo, "README.md", b"# clean readme\n")
    old = commit(repo, "old: local secrets (must be found later)")
    # the tip no longer contains any of it
    shutil.rmtree(repo / "config")
    (repo / "README.md").write_bytes(b"# clean readme only\n")
    tip = commit(repo, "remove local secrets")
    return old, tip


def findings_by_rule(report: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for f in report["findings"]:
        out.setdefault(f["rule"], []).append(f)
    return out


# --- secrets: history scan, masking, allow-list ----------------------------

def test_history_scan_finds_removed_secrets_masked(tmp_path):
    repo = init_repo(tmp_path)
    old, tip = plant_old_secrets(repo)

    proc = run_secrets(repo)
    assert proc.returncode == 1, proc.stderr
    report = secrets_json(proc)
    assert report["result"] == "FAIL"
    assert report["head"] == tip

    by_rule = findings_by_rule(report)
    for rule in ("github_token", "hf_token", "private_key", "sk_key",
                 "aws_key", "url_credentials", "assigned_secret"):
        assert rule in by_rule, f"{rule} not found: {report['findings']}"
        f = by_rule[rule][0]
        # masked: first 4 characters then ***, never the full value
        assert f["excerpt"] == MASKS[rule], f["excerpt"]
        assert not f["in_head"]                    # tip is clean
        assert f["commit"] == old                  # introducing commit
        assert f["paths"] and f["paths"][0] == "config/secret.txt"
    # the secrets file existed at line-known positions; line numbers 1-based
    assert by_rule["github_token"][0]["line"] == 2
    assert by_rule["hf_token"][0]["line"] == 3
    # no full secret value anywhere in the JSON report or the summary
    whole = proc.stdout + proc.stderr
    for value in (GHP, HFT, SK, AWS, URL.split(b"://")[1], b"secretpw",
                  b"FAKE0123456789abcdefghij23", b"FAKEpassw0rd12345678",
                  b"MIIEpA"):
        assert value.decode() not in whole


def test_allowlist_suppresses_reviewed_findings(tmp_path):
    repo = init_repo(tmp_path)
    plant_old_secrets(repo)

    report = secrets_json(run_secrets(repo))
    entries = [{"blob": f["blob"], "rule": f["rule"],
                "reason": "reviewed: fake test value"}
               for f in report["findings"]]
    allowlist = tmp_path / "allow.json"
    allowlist.write_text(json.dumps(entries, indent=1))

    proc = run_secrets(repo, allowlist=allowlist)
    assert proc.returncode == 0, proc.stderr
    report = secrets_json(proc)
    assert report["result"] == "PASS"
    assert report["findings"] == []
    assert len(report["allowlisted"]) == len(entries)
    assert all(a["reason"] == "reviewed: fake test value"
               for a in report["allowlisted"])


def test_partial_allowlist_still_fails(tmp_path):
    repo = init_repo(tmp_path)
    plant_old_secrets(repo)

    report = secrets_json(run_secrets(repo))
    keep = [f for f in report["findings"]
            if f["rule"] == "github_token"][0]
    allowlist = tmp_path / "partial.json"
    allowlist.write_text(json.dumps([{
        "blob": keep["blob"], "rule": "github_token",
        "reason": "reviewed: fake test value"}, {
        "blob": "0" * 40, "rule": "hf_token",
        "reason": "stale entry for a blob that no longer matches"}]))

    proc = run_secrets(repo, allowlist=allowlist)
    assert proc.returncode == 1
    report = secrets_json(proc)
    rules = {f["rule"] for f in report["findings"]}
    assert "github_token" not in rules
    assert "hf_token" in rules
    assert len(report["allowlisted"]) == 1
    assert len(report["stale_allowlist"]) == 1
    assert "stale allow-list entry" in proc.stderr


def test_clean_repo_passes(tmp_path):
    repo = init_repo(tmp_path)
    write(repo, "src/main.py", b"x = 1\nAPI_KEY = os.environ.get('KEY')\n")
    write(repo, "notes.txt", b"strides from 64 to 512\n")
    commit(repo, "clean")
    proc = run_secrets(repo)
    assert proc.returncode == 0, proc.stderr
    report = secrets_json(proc)
    assert report["findings"] == []
    assert "RESULT: PASS" in proc.stderr


def test_login_file_names_flagged(tmp_path):
    repo = init_repo(tmp_path)
    for name in (".env", ".netrc", "id_rsa_test", "server.pem",
                 "creds.p12", "auth.json", "credentials.json",
                 ".credentials.json"):
        write(repo, name, b"fake content\n")
    write(repo, "config.toml", b'name = "sat"\n')
    commit(repo, "login files")
    report = secrets_json(run_secrets(repo))
    rules = {f["rule"] for f in report["findings"]}
    assert rules == {"filename:.env", "filename:.netrc",
                     "filename:id_rsa*", "filename:*.pem",
                     "filename:*.p12", "filename:auth.json",
                     "filename:credentials.json",
                     "filename:.credentials.json"}
    assert all(f["in_head"] for f in report["findings"])


def test_config_toml_flagged_only_with_keys(tmp_path):
    repo = init_repo(tmp_path)
    write(repo, "config.toml", b'name = "sat"\nbatch = 16\n')
    commit(repo, "no keys")
    assert secrets_json(run_secrets(repo))["findings"] == []

    write(repo, "config.toml", b'api_key = "FAKE0123456789abcdefghij"\n')
    commit(repo, "with key")
    report = secrets_json(run_secrets(repo))
    rules = {f["rule"] for f in report["findings"]}
    assert rules == {"assigned_secret"}


def test_large_blobs_skipped_but_listed(tmp_path):
    repo = init_repo(tmp_path)
    write(repo, "README.md", b"clean\n")
    # a secret hidden in a blob over the 20 MB scan cap: skipped, listed
    big = GHP + b"\n" + b"0" * (21 * 1024 * 1024)
    write(repo, "results/dev_probs.json", big)
    commit(repo, "big blob")
    proc = run_secrets(repo)
    report = secrets_json(proc)
    assert report["findings"] == []            # not scanned
    assert proc.returncode == 0
    assert len(report["skipped_large_blobs"]) == 1
    assert report["skipped_large_blobs"][0]["paths"] == \
        ["results/dev_probs.json"]
    assert report["largest_blobs"][0]["size"] > 20 * 1024 * 1024
    assert report["counts"]["blobs_skipped_large"] == 1


def test_head_files_over_50mb_reported(tmp_path):
    repo = init_repo(tmp_path)
    write(repo, "README.md", b"clean\n")
    write(repo, "data/big.bin", b"0" * (51 * 1024 * 1024))
    commit(repo, "big head file")
    proc = run_secrets(repo)
    assert proc.returncode == 0, proc.stderr
    report = secrets_json(proc)
    assert report["head_files_over_50mb"] == [
        {"path": "data/big.bin", "size": 51 * 1024 * 1024,
         "blob": report["head_files_over_50mb"][0]["blob"]}]


def test_corpus_text_flagged_only_under_data_corpus(tmp_path):
    repo = init_repo(tmp_path)
    text = "n " * 120                                # > 100 chars
    write(repo, "data/corpus/sample.jsonl",
          b'{"id": "1", "text": "' + text.encode() + b'"}\n')
    write(repo, "data/corpus/ids.json", b'["urn:uuid:fake-1", "urn:uuid:fake-2"]\n')
    write(repo, "data/corpus/stats.csv", b"lang,docs,chars\nru,241,1001849\n")
    write(repo, "data/corpus/PINS.sha256",
          b"1a2b3c4d5e6f70899aabbccddeeff00112233445566778899aabbccddeeff001\n"
          b"2b3c4d5e6f70899aabbccddeeff00112233445566778899aabbccddeeff0011\n"
          b"3c4d5e6f70899aabbccddeeff00112233445566778899aabbccddeeff00112\n")
    write(repo, "data/corpus/raw.bin", bytes(range(256)) * 512)
    write(repo, "data/corpus/page.jsonl.gz",
          gzip.compress(b'{"text": "' + text.encode() + b'"}\n'))
    write(repo, "data/other/sample.jsonl",
          b'{"id": "2", "text": "' + text.encode() + b'"}\n')
    commit(repo, "corpus")

    report = secrets_json(run_secrets(repo))
    corpus = {f["paths"][0] for f in report["findings"]
              if f["rule"] == "corpus_text"}
    assert corpus == {"data/corpus/sample.jsonl", "data/corpus/page.jsonl.gz"}
    assert all(f["in_head"] for f in report["findings"]
               if f["rule"] == "corpus_text")
    # masked excerpt: first 4 characters of the corpus text, then ***
    jsonl = [f for f in report["findings"]
             if f["paths"][0] == "data/corpus/sample.jsonl"][0]
    assert jsonl["excerpt"] == "n n ***"
    assert jsonl["line"] == 1


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd CLI missing")
def test_corpus_zstd_text_flagged(tmp_path):
    import subprocess as sp
    repo = init_repo(tmp_path)
    text = b'{"text": "' + b"n " * 120 + b'"}\n'
    write(repo, "data/corpus/shard.jsonl.zst",
          sp.run(["zstd", "-c"], input=text, capture_output=True,
                 check=True).stdout)
    commit(repo, "zst corpus")
    report = secrets_json(run_secrets(repo))
    assert [f["rule"] for f in report["findings"]] == ["corpus_text"]
    assert report["findings"][0]["paths"] == ["data/corpus/shard.jsonl.zst"]


def test_natural_text_corpus_file_flagged(tmp_path):
    repo = init_repo(tmp_path)
    lines = b"\n".join(b"The quick brown fox jumps over the lazy dog "
                       b"and keeps running through the wide open field"
                       + str(i).encode() for i in range(4))
    write(repo, "data/corpus/doc.txt", lines + b"\n")
    commit(repo, "txt corpus")
    report = secrets_json(run_secrets(repo))
    assert [f["rule"] for f in report["findings"]] == ["corpus_text"]
    assert "natural-language text block" in report["findings"][0]["detail"]


# --- anonymity ---------------------------------------------------------------

CLEAN_AUTHOR = (r"\author{First Author \\" + "\n"
                r"  Affiliation / Address line 1 \\" + "\n"
                r"  \texttt{email@domain} \\\And" + "\n"
                r"  Second Author \\" + "\n"
                r"  Affiliation / Address line 1 \\" + "\n"
                r"  \texttt{email@domain} \\}")


def make_paper(tmp_path: Path, tex: str, pdf_text: str = "Sample text.",
               pdf_author: str = "") -> Path:
    paper = tmp_path / "paper"
    paper.mkdir()
    (paper / "main.tex").write_text(tex)
    make_pdf(paper / "main.pdf", pdf_text, pdf_author)
    return paper


def test_anonymity_clean_paper_passes(tmp_path):
    tex = ("\\documentclass{article}\n"
           "\\usepackage[review]{acl}\n"
           "\\title{A Study}\n" + CLEAN_AUTHOR + "\n"
           "\\begin{document}\n"
           "We compare against SaT (Frohmann et al., 2024).\n"
           "\\end{document}\n")
    paper = make_paper(tmp_path, tex)
    (paper / "references.bib").write_text(
        "@inproceedings{richardson2020thing,\n  author = "
        "{Richardson, V.},\n  title = {A Thing},\n}\n")
    (paper / "acl.sty").write_text("\\newif\\ifacl@author\n")
    proc = run_anonymity(paper)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    report = json.loads(proc.stdout)
    assert report["findings"] == []
    assert "RESULT: PASS" in proc.stderr


def test_anonymity_bad_paper_flags_every_rule(tmp_path):
    tex = ("\\documentclass{article}\n"
           "\\title{A Study}\n"
           "\\author{Richard Harnisch}\n"          # line 3
           "\\begin{document}\n"
           "Our previous work showed this. See "
           "github.com/richardharnisch/sat-cascade.\n"    # line 5
           "Paths: /home/richard/data. Host: codeserver. "
           "Host2: DESKTOP-AB12CD.\n"                    # line 6
           "Contact richard@example.org.\n"              # line 7
           "\\section*{Acknowledgements}\n"               # line 8
           "Thanks.\n"
           "\\end{document}\n")
    paper = make_paper(tmp_path, tex, pdf_text="Richard Harnisch wrote this.",
                       pdf_author="Richard Harnisch")
    proc = run_anonymity(paper)
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    by_rule: dict[str, list[dict]] = {}
    for f in report["findings"]:
        by_rule.setdefault(f["rule"], []).append(f)

    assert "author_field" in by_rule                      # tex line 3
    assert by_rule["author_field"][0]["line"] == 3
    assert "self_citation" in by_rule                      # line 5
    assert "github_url" in by_rule                         # line 5
    assert "home_path" in by_rule                          # line 6
    assert "machine_name" in by_rule                       # line 6
    assert "acknowledgements" in by_rule                   # line 8
    # e-mail masked, never printed in full
    assert by_rule["email"][0]["excerpt"] == "rich***"
    whole = proc.stdout + proc.stderr
    assert "richard@example.org" not in whole
    # PDF: metadata Author and the name in the page text
    assert by_rule["pdf_metadata_author"][0]["excerpt"] == "Richard Harnisch"
    assert any(f.get("page") == 1 for f in by_rule["identity"])
    assert "paper/main.pdf:p1" in proc.stderr
    # every finding prints file:line (file:p<page> for the PDF text;
    # metadata findings are file-level and carry neither)
    for f in report["findings"]:
        if f["rule"].startswith("pdf_"):
            continue
        assert f.get("line") is not None or f.get("page") is not None


def test_anonymity_pdf_metadata_identity(tmp_path):
    tex = ("\\documentclass{article}\n\\title{T}\n"
           + CLEAN_AUTHOR + "\n\\begin{document}ok\\end{document}\n")
    paper = make_paper(tmp_path, tex, pdf_text="Anonymous submission.",
                       pdf_author="Richard Harnisch")
    report = json.loads(run_anonymity(paper).stdout)
    rules = {f["rule"] for f in report["findings"]}
    assert rules == {"pdf_metadata_author", "pdf_metadata_identity"}


# --- privacy (offline: the verdict mapping) ---------------------------------

@pytest.fixture(scope="module")
def check_private():
    spec = importlib.util.spec_from_file_location(
        "check_private", SCRIPTS / "check_private.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_private_verdict_mapping(check_private):
    v = check_private.verdict
    assert v(404, 404) == "private"
    assert v(200, 404) == "public"
    assert v(404, 200) == "public"
    assert v(200, 200) == "public"
    assert v(None, 404) == "private"
    assert v(None, None) == "indeterminate"
    assert v(403, 403) == "indeterminate"


def test_private_urls_are_the_two_allowed(check_private):
    assert check_private.HTML_URL == \
        "https://github.com/richardharnisch/sat-cascade"
    assert check_private.API_URL == \
        "https://api.github.com/repos/richardharnisch/sat-cascade"
