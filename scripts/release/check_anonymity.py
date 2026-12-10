#!/usr/bin/env python
r"""Release check B: the paper (paper/) must be anonymous for ARR review.

Scans the submission's TeX sources (``paper/main.tex`` and every file it
``\input``s or ``\include``s), every ``.bib`` and ``.sty`` file under
``paper/`` and ``paper/main.pdf`` for:

- the owner's name and handle (``Richard Harnisch``, ``Harnisch``,
  ``richardharnisch``; the first name alone matches cited authors);
- e-mail addresses (masked in the report: first 4 characters, then ``***``);
- the GitHub repository URL (github.com URLs naming the owner's handle
  or the repository);
- ``/home/`` paths (and ``/Users/``: the same leak on macOS);
- machine names (``codeserver``, ``DESKTOP-<id>``), outside TeX comments;
- "our previous work"-style self-citations (flagged for review);
- ``\\author`` content other than the ACL anonymous default (empty,
  "Anonymous ...", or the template's First/Second Author placeholder
  block that acl.sty replaces in review mode);
- an acknowledgements section (``\\section*{Acknowledg...}``,
  ``\\begin{acknowledgements}``, or the heading in the PDF text);
- the PDF metadata (Author, Creator, Producer, Title via ``pdfinfo``,
  falling back to ``pypdf``): an Author that is neither empty nor
  "Anonymous" is a finding, as is any identifying value in any field;
- the PDF text (``pdftotext``, falling back to ``pypdf``), page by page.

Every finding is printed as ``file:line`` (for the PDF, ``file:p<page>``).
Output: JSON report (stdout, or a file with ``--json``) and a human
summary (stderr).  Exit status: 0 clean, 1 findings, 2 operational
error.  This check has no allow-list: anything it reports must be
resolved in the paper or accepted by the lead with a note in
docs/RELEASE.md.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAPER_DIR = ROOT / "paper"

# --- text rules ------------------------------------------------------------

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
GITHUB_URL_RE = re.compile(
    r"(?i)github\.com[^\s\"'<>)\]}]*(?:sat-cascade|richardharnisch)")
HOME_PATH_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.@-]+")

TEXT_RULES: list[tuple[str, list[re.Pattern]]] = [
    ("identity", [
        # the full name, the surname and the handle; the first name alone
        # matches cited authors (e.g. Richard Zens, Moses) - lead, 8 Dec
        re.compile(r"(?i)\brichard\s+harnisch\b"),
        re.compile(r"(?i)\bharnisch\b"),
        re.compile(r"(?i)richardharnisch"),
    ]),
    ("email", [EMAIL_RE]),
    ("github_url", [GITHUB_URL_RE]),
    ("home_path", [HOME_PATH_RE]),
    ("machine_name", [
        re.compile(r"(?i)\bcodeserver\b"),
        re.compile(r"\bDESKTOP-[A-Za-z0-9]{2,}"),
    ]),
    ("self_citation", [
        re.compile(r"(?i)\bour\s+(?:previous|prior|earlier|past)\s+"
                   r"(?:work|paper|study|publication|article)s?\b"),
        re.compile(r"(?i)\bwe\s+(?:previously|earlier)\s+"
                   r"(?:showed|introduced|published|presented|found|"
                   r"proposed|demonstrated|reported|noted|observed)\b"),
        re.compile(r"(?i)\b(?:building|extending|following)\s+on\s+our\s+"
                   r"(?:previous|prior|earlier|past)\b"),
    ]),
]

ACKNOWLEDGEMENTS_RES = [
    re.compile(r"(?i)\\(?:section|subsection|chapter|part)\*?\s*\{"
               r"[^}\n]*acknowledg"),
    re.compile(r"(?i)\\begin\{acknowledg[^}]*\}"),
]

# --- \author ---------------------------------------------------------------

ALLOWED_AUTHOR_TOKENS = {
    "first", "author", "second", "third", "fourth", "fifth", "sixth",
    "seventh", "eighth", "authors", "email@domain", "affiliation",
    "address", "line", "lines", "1", "2", "3", "4", "5", "anonymous",
    "submission", "acl", "paper", "id", "no", "none", "na", "n/a",
}


def author_tokens(arg: str) -> list[str]:
    """Normalised tokens of an \\author argument (commands removed)."""
    s = re.sub(r"\\texttt\s*\{([^{}]*)\}", r"\1", arg)
    s = re.sub(r"\\[A-Za-z@]+\*?(\[[^\]]*\])?", " ", s)
    s = s.replace("\\", " ")
    toks = []
    for t in re.split(r"[\s/,:;(){}]+", s.lower()):
        t = t.strip(".")
        if t:
            toks.append(t)
    return toks


def read_braced(text: str, start: int) -> str:
    """The argument of a just-opened ``{`` at text[start], balanced."""
    depth, out, i = 1, [], start
    while i < len(text) and depth:
        c = text[i]
        if c == "\\":
            out.append(text[i:i + 2])
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        if depth:
            out.append(c)
        i += 1
    return "".join(out)


def check_author_fields(tex_files: list[Path]) -> list[dict]:
    findings = []
    for path in tex_files:
        text = path.read_text(errors="replace")
        for m in re.finditer(re.escape(r"\author") + r"\s*\{", text):
            toks = author_tokens(read_braced(text, m.end()))
            bad = [t for t in toks
                   if t not in ALLOWED_AUTHOR_TOKENS and len(t) > 1]
            if not bad:
                continue
            lineno = text[:m.start()].count("\n") + 1
            findings.append(dict(
                rule="author_field", file=str(path), line=lineno,
                excerpt=" ".join(bad)[:60],
                detail=r"\author content other than the ACL anonymous "
                       f"default (unexpected tokens: {' '.join(bad[:6])})"))
    return findings


TEX_COMMENT_RE = re.compile(r"(?<!\\)%.*$")

# rules that apply to the rendered text of a TeX source only: a generic
# host name in a provenance comment (numbers.tex records the hardware file
# results/hardware/codeserver.json) is not shown to reviewers - lead, 8 Dec
COMMENT_EXEMPT_RULES = {"machine_name"}


def run_text_rules(label: str, text: str, base_line: int = 1,
                   tex: bool = False) -> list[dict]:
    """Line-oriented rules over one text block."""
    findings = []
    for lineno, line in enumerate(text.splitlines(), base_line):
        uncommented = TEX_COMMENT_RE.sub("", line) if tex else line
        for rule, patterns in TEXT_RULES:
            src = uncommented if rule in COMMENT_EXEMPT_RULES else line
            for rx in patterns:
                for m in rx.finditer(src):
                    excerpt = m.group(0)
                    if rule == "email":
                        excerpt = excerpt[:4] + "***"
                    findings.append(dict(
                        rule=rule, file=label, line=lineno,
                        excerpt=excerpt, detail=rule_descriptions[rule]))
    return findings


rule_descriptions = {
    "identity": "owner name or handle",
    "email": "e-mail address",
    "github_url": "GitHub repository URL",
    "home_path": "absolute home path",
    "machine_name": "machine name",
    "self_citation": "self-citation phrasing (review)",
    "acknowledgements": "acknowledgements section",
    "author_field": r"\author content",
    "pdf_metadata_author": "non-anonymous PDF Author metadata",
    "pdf_metadata_identity": "identifying value in PDF metadata",
    "pdf_missing": "paper/main.pdf is missing",
    "pdf_tooling_missing": "no PDF tool available (pdfinfo/pdftotext/pypdf)",
}


def run_acknowledgements(label: str, text: str) -> list[dict]:
    findings = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for rx in ACKNOWLEDGEMENTS_RES:
            if rx.search(line):
                findings.append(dict(
                    rule="acknowledgements", file=label, line=lineno,
                    excerpt=line.strip()[:60],
                    detail=rule_descriptions["acknowledgements"]))
    return findings


def pdf_text_headings(label: str, text: str) -> list[dict]:
    """An acknowledgements heading inside extracted PDF text."""
    findings = []
    for page, page_text in enumerate(text.split("\f"), 1):
        for line in page_text.splitlines():
            s = line.strip().rstrip(":")
            if re.fullmatch(r"(?i)acknowledg\w*", s):
                findings.append(dict(
                    rule="acknowledgements", file=label, line=None,
                    excerpt=s, page=page,
                    detail="acknowledgements heading in PDF text"))
    return findings


def pdf_pages_lines(label: str, text: str) -> list[dict]:
    findings = []
    for page, page_text in enumerate(text.split("\f"), 1):
        for lineno, line in enumerate(page_text.splitlines(), 1):
            for rule, patterns in TEXT_RULES:
                for rx in patterns:
                    for m in rx.finditer(line):
                        excerpt = m.group(0)
                        if rule == "email":
                            excerpt = excerpt[:4] + "***"
                        findings.append(dict(
                            rule=rule, file=label, line=None, page=page,
                            excerpt=excerpt,
                            detail=rule_descriptions[rule]))
    return findings


# --- PDF tooling -----------------------------------------------------------

def poppler_metadata(pdf: Path) -> dict[str, str] | None:
    if not shutil.which("pdfinfo"):
        return None
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True,
                        text=True)
    if out.returncode != 0:
        return None
    meta = {}
    for line in out.stdout.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def poppler_text(pdf: Path) -> str | None:
    if not shutil.which("pdftotext"):
        return None
    out = subprocess.run(["pdftotext", str(pdf), "-"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        return None
    return out.stdout


def pypdf_metadata(pdf: Path) -> dict[str, str] | None:
    try:
        from pypdf import PdfReader          # noqa: PLC0415
    except ImportError:
        return None
    try:
        reader = PdfReader(str(pdf))
        raw = reader.metadata or {}
        return {str(k).lstrip("/"): str(v) for k, v in raw.items()}
    except Exception:                        # noqa: BLE001
        return None


def pypdf_text(pdf: Path) -> str | None:
    try:
        from pypdf import PdfReader          # noqa: PLC0415
    except ImportError:
        return None
    try:
        reader = PdfReader(str(pdf))
        return "\f".join((page.extract_text() or "")
                         for page in reader.pages)
    except Exception:                        # noqa: BLE001
        return None


INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")


def submission_tex_files(paper: Path) -> list[Path]:
    """main.tex plus the closure of its \\input/\\include (comments
    ignored); falls back to every .tex file when there is no main.tex."""
    main = paper / "main.tex"
    if not main.exists():
        return sorted(paper.rglob("*.tex"))
    seen: list[Path] = []
    todo = [main]
    while todo:
        f = todo.pop()
        if f in seen or not f.exists():
            continue
        seen.append(f)
        for line in f.read_text(errors="replace").splitlines():
            for m in INPUT_RE.finditer(TEX_COMMENT_RE.sub("", line)):
                name = m.group(1).strip()
                cand = paper / name
                if cand.suffix != ".tex":
                    cand = cand.with_name(cand.name + ".tex")
                todo.append(cand)
    return sorted(seen)


def human(msg: str) -> None:
    print(msg, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--json", type=Path, default=None,
                        help="write the JSON report to this file instead "
                             "of stdout")
    args = parser.parse_args(argv)

    started = time.time()
    paper = args.paper_dir
    if not paper.is_dir():
        human(f"paper directory not found: {paper}")
        return 2

    # the submission's TeX sources: main.tex and every file it \input s or
    # \include s (recursively); template examples that main.tex does not
    # use (acl_latex_example.tex) are not part of the submission
    tex_files = submission_tex_files(paper)
    bib_files = sorted(paper.rglob("*.bib"))
    sty_files = sorted(paper.rglob("*.sty"))
    text_files = tex_files + bib_files + sty_files
    pdf = paper / "main.pdf"

    findings: list[dict] = []

    # --- sources ------------------------------------------------------------
    for path in text_files:
        text = path.read_text(errors="replace")
        findings.extend(run_text_rules(str(path), text,
                                       tex=path.suffix == ".tex"))
        findings.extend(run_acknowledgements(str(path), text))
    findings.extend(check_author_fields(tex_files))

    # --- PDF ----------------------------------------------------------------
    pdf_report: dict | None = None
    if not pdf.exists():
        findings.append(dict(rule="pdf_missing", file=str(pdf), line=None,
                             excerpt="(missing)",
                             detail=rule_descriptions["pdf_missing"]))
    else:
        meta = poppler_metadata(pdf)
        text = poppler_text(pdf)
        if meta is None:
            meta = pypdf_metadata(pdf)
        if text is None:
            text = pypdf_text(pdf)
        if meta is None and text is None:
            findings.append(dict(
                rule="pdf_tooling_missing", file=str(pdf), line=None,
                excerpt="(no tool)",
                detail=rule_descriptions["pdf_tooling_missing"]))
        else:
            pages = (text or "").count("\f") + (1 if (text or "").strip()
                                               else 0)
            pdf_report = {"metadata": meta, "pages": pages}
            if meta:
                for field in ("Author", "Title", "Creator", "Producer",
                              "Subject", "Keywords"):
                    value = meta.get(field, "")
                    if not value:
                        continue
                    if field == "Author" and not re.search(
                            r"(?i)anonymous", value):
                        findings.append(dict(
                            rule="pdf_metadata_author", file=str(pdf),
                            line=None, excerpt=value[:40],
                            detail=f"PDF metadata {field} is neither empty "
                                   "nor Anonymous"))
                    for rule, patterns in TEXT_RULES[:5]:
                        for rx in patterns:
                            for m in rx.finditer(value):
                                excerpt = m.group(0)
                                if rule == "email":
                                    excerpt = excerpt[:4] + "***"
                                findings.append(dict(
                                    rule="pdf_metadata_identity",
                                    file=str(pdf), line=None,
                                    excerpt=excerpt,
                                    detail=f"identifying value in PDF "
                                           f"metadata {field}"))
            if text:
                findings.extend(pdf_pages_lines(str(pdf), text))
                findings.extend(pdf_text_headings(str(pdf), text))

    # --- dedupe --------------------------------------------------------------
    dedup: list[dict] = []
    seen: set[tuple] = set()
    for f in findings:
        key = (f["rule"], f["file"], f.get("line"), f.get("page"),
               f["excerpt"])
        if key in seen:
            continue
        seen.add(key)
        dedup.append(f)
    findings = dedup

    result = "FAIL" if findings else "PASS"
    report = {
        "tool": "check_anonymity",
        "result": result,
        "paper_dir": str(paper),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - started, 1),
        "files_scanned": [str(p) for p in text_files] +
                         ([str(pdf)] if pdf.exists() else []),
        "pdf": pdf_report,
        "counts": {"findings": len(findings)},
        "findings": findings,
    }
    out = json.dumps(report, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(out + "\n")
    else:
        print(out)

    human(f"check_anonymity on {paper}")
    human(f"scanned {len(text_files)} source file(s) "
          f"({len(tex_files)} tex, {len(bib_files)} bib, "
          f"{len(sty_files)} sty)"
          + (f" and {pdf.name}" if pdf.exists() else ""))
    if pdf_report and pdf_report.get("metadata"):
        m = pdf_report["metadata"]
        human(f"  PDF metadata: Author={m.get('Author', '')!r} "
              f"Title={m.get('Title', '')!r} "
              f"Creator={m.get('Creator', '')!r} "
              f"Producer={m.get('Producer', '')!r} "
              f"({pdf_report['pages']} page(s))")
    for f in findings:
        where = (f"{f['file']}:p{f['page']}" if f.get("page") is not None
                 else (f"{f['file']}:{f['line']}"
                       if f.get("line") is not None else f['file']))
        human(f"  FINDING {f['rule']}  {where}  excerpt={f['excerpt']!r}  "
              f"({f['detail']})")
    human(f"elapsed {report['elapsed_s']} s")
    human(f"RESULT: {result} {len(findings)} finding(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
