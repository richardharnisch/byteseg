#!/usr/bin/env python
"""Release check A: scan the whole git history for committed secrets.

Scans every blob reachable from any ref (``git rev-list --objects
--all``), each blob exactly once.  Blobs larger than 20 MB are not
scanned but listed (a manual look at those stays a human task).

Credential patterns (content rules):

- private key blocks (``-----BEGIN ... PRIVATE KEY-----``);
- GitHub tokens (``ghp_``, ``gho_``, ``ghu_``, ``ghs_``, ``ghr_``,
  ``github_pat_``);
- Hugging Face tokens (``hf_`` + 30+ alphanumerics);
- OpenAI/Anthropic/Mistral-style keys (``sk-``, ``sk-ant-`` prefix, and
  long base62 values assigned to ``*_API_KEY`` / ``*_TOKEN`` /
  ``*_SECRET`` / ``password``-style variables);
- AWS access key ids (``AKIA``/``ASIA``/``ABIA``/``ACCA`` + 16);
- URLs with embedded credentials (``scheme://user:pass@host``).

Login files are flagged by name, whatever their content: ``.env``,
``.netrc``, ``id_rsa*``, ``*.pem``, ``*.p12``, ``auth.json``,
``credentials.json``, ``.credentials.json``.  A ``config.toml`` is not
a finding by name alone; it is flagged only when its content matches a
key rule above (the "config.toml with keys" case).

Reviewed false positives can be allow-listed in
``scripts/release/secrets_allowlist.json``: a JSON array of
``{"blob": <40/64-hex sha>, "rule": <rule name>, "reason": <text>}``.
A finding is suppressed only when BOTH blob and rule match an entry.

The check also reports (informational, never fails the run): the 20
largest blobs in the history, files larger than 50 MB in HEAD, and the
skipped blobs over the 20 MB scan cap.

Findings additionally include any tracked file under ``data/corpus/``
that contains corpus text (the corpus is not redistributed): JSON
records with a long ``text``/``content``/``body`` field, or blocks of
natural-language text, in raw or compressed (zstd/gzip/xz/bzip2) form.
A compressed corpus file that cannot be decoded is reported as a
finding as well (fail closed).

Output: a JSON report (stdout, or a file with ``--json``) and a human
summary (stderr).  Exit status: 0 clean, 1 non-allow-listed findings,
2 operational error (git failed, allow-list unreadable).  Secret
values are never printed: every excerpt is the first 4 characters of
the matched value followed by ``***``.
"""
from __future__ import annotations

import argparse
import bz2
import gzip
import json
import lzma
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALLOWLIST = Path(__file__).resolve().parent / "secrets_allowlist.json"

MAX_SCAN_BYTES = 20 * 1024 * 1024   # blobs above this are listed, not scanned
HEAD_SIZE_REPORT = 50 * 1024 * 1024
LARGEST_BLOBS_REPORTED = 20
MAX_MATCHES_PER_RULE = 5            # per blob and rule; extras are counted
MAX_PATHS_PER_FINDING = 8
MAX_COMMIT_RESOLUTIONS = 40
CORPUS_PREFIX = "data/corpus/"
CORPUS_SCAN_CAP = 8 * 1024 * 1024

# --- content rules ---------------------------------------------------------

PRIVATE_KEY_RE = re.compile(
    rb"-----BEGIN(?: [A-Za-z0-9]+)* PRIVATE KEY(?: BLOCK)?-----")
GITHUB_TOKEN_RES = (
    re.compile(rb"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(rb"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}"),
)
HF_TOKEN_RE = re.compile(rb"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{30,}")
SK_KEY_RE = re.compile(
    rb"(?<![A-Za-z0-9_-])sk-(?:ant-(?:api[0-9]*-)?|proj-|acct-)?"
    rb"[A-Za-z0-9_-]{20,}")
AWS_KEY_RE = re.compile(
    rb"(?<![A-Za-z0-9])(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}(?![A-Za-z0-9])")
URL_CRED_RE = re.compile(
    rb"([A-Za-z][A-Za-z0-9+.\-]*://)([^/\s:<>\"']+:[^/\s@<>\"']+)@")
# variable names ENDING in a secret-ish keyword, assigned a long
# base62-ish value ("MISTRAL_API_KEY = ...", "password: ..." in YAML,
# '"api_token": "..."' in JSON).  Values like os.environ.get(...) or
# ${VAR} contain characters outside the value class and do not match.
ASSIGNED_SECRET_RE = re.compile(
    rb"(?i)(?<![A-Za-z0-9_])([A-Za-z0-9_\-]*"
    rb"(?:api_key|apikey|secret_key|access_key|access_token|api_token|"
    rb"auth_token|auth_key|token|secret|password|passwd|pwd))"
    rb"\s*(?:=>|[:=])\s*[\"']?([A-Za-z0-9_+=/\-]{16,})[\"']?")

RULE_DETAILS = {
    "private_key": "private key block",
    "github_token": "GitHub token",
    "hf_token": "Hugging Face token (hf_ + 30 alphanumerics)",
    "sk_key": "sk-prefixed API key (OpenAI/Anthropic style)",
    "aws_key": "AWS access key id (AKIA/ASIA/ABIA/ACCA)",
    "url_credentials": "URL with embedded user:password",
    "assigned_secret": "long key-like value in a secret-named variable",
}

CONTENT_RULES: list[tuple[str, re.Pattern]] = [
    ("private_key", PRIVATE_KEY_RE),
    ("github_token", GITHUB_TOKEN_RES[0]),
    ("github_token", GITHUB_TOKEN_RES[1]),
    ("hf_token", HF_TOKEN_RE),
    ("sk_key", SK_KEY_RE),
    ("aws_key", AWS_KEY_RE),
    ("url_credentials", URL_CRED_RE),
    ("assigned_secret", ASSIGNED_SECRET_RE),
]

# --- filename rules --------------------------------------------------------

FILENAME_RULES = [
    ("filename:.env", lambda b: b == ".env" or b.startswith(".env.")),
    ("filename:.netrc", lambda b: b in (".netrc", "_netrc")),
    ("filename:id_rsa*", lambda b: b.startswith("id_rsa")),
    ("filename:*.pem", lambda b: b.endswith(".pem")),
    ("filename:*.p12", lambda b: b.endswith(".p12")),
    ("filename:auth.json", lambda b: b == "auth.json"),
    ("filename:credentials.json", lambda b: b == "credentials.json"),
    ("filename:.credentials.json", lambda b: b == ".credentials.json"),
]

# --- corpus-text detection -------------------------------------------------

CORPUS_JSON_TEXT_RE = re.compile(
    rb"\"(?:text|content|body)\"\s*:\s*\"((?:[^\"\\]|\\.){100,})\"")


def mask(value: bytes) -> str:
    """First 4 characters of the matched value, then ***."""
    return value.decode("utf-8", errors="replace")[:4] + "***"


def git(repo: Path, args: list[str], check: bool = True) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed: {proc.stderr.strip()[:500]}")
    return proc.stdout


def read_objects(repo: Path) -> tuple[dict[str, set[str]], dict[str, int]]:
    """All objects reachable from any ref: blob -> paths, blob -> size.

    Paths come from two sources because a blob shared by several files
    (identical content) is listed only once by rev-list: the
    first-seen path there, and every (blob, path) pair that ever
    appeared in a commit diff via ``git log --all --raw``.
    """
    out = git(repo, ["rev-list", "--objects", "--all"])
    shas: list[str] = []
    paths: dict[str, set[str]] = {}
    for line in out.splitlines():
        if not line:
            continue
        sha, _, path = line.partition(" ")
        shas.append(sha)
        if path:
            paths.setdefault(sha, set()).add(path)
    if not shas:
        return {}, {}
    raw = git(repo, ["log", "--all", "--raw", "--no-abbrev", "--format="])
    for line in raw.splitlines():
        if not line.startswith(":"):
            continue
        meta, _, path = line.partition("\t")
        if not path:
            continue
        parts = meta[1:].split()
        if len(parts) < 4:
            continue
        for sha in parts[2:4]:
            if set(sha) != {"0"}:
                paths.setdefault(sha, set()).add(path)
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch-check"],
        input="\n".join(shas) + "\n", capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("git cat-file --batch-check failed: "
                           f"{proc.stderr.strip()[:500]}")
    sizes: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "blob":
            sizes[parts[0]] = int(parts[2])
    return paths, sizes


def head_tree(repo: Path) -> dict[str, tuple[str, int]]:
    """Tracked files in HEAD: path -> (blob sha, size), or {} if no HEAD."""
    if subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify",
                       "HEAD"], capture_output=True).returncode != 0:
        return {}
    out = git(repo, ["ls-tree", "-r", "-l", "HEAD"])
    files: dict[str, tuple[str, int]] = {}
    for line in out.splitlines():
        m = re.match(r"^(\d+) (\w+) ([0-9a-f]+) +(\d+)\t(.*)$", line)
        if m and m.group(2) == "blob":
            files[m.group(5)] = (m.group(3), int(m.group(4)))
    return files


def iter_blobs(repo: Path, shas: list[str]):
    """Yield (sha, content) for each sha, via one cat-file --batch."""
    proc = subprocess.Popen(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None
    batch = 256
    try:
        for i in range(0, len(shas), batch):
            chunk = shas[i:i + batch]
            proc.stdin.write(("\n".join(chunk) + "\n").encode())
            proc.stdin.flush()
            for _ in chunk:
                header = proc.stdout.readline().decode().strip()
                if not header:
                    raise RuntimeError("cat-file --batch ended early")
                sha, typ, size = header.split()
                if typ == "missing":
                    raise RuntimeError(f"missing object {sha}")
                data = proc.stdout.read(int(size))
                proc.stdout.read(1)          # trailing newline
                yield sha, data
    finally:
        proc.stdin.close()
        proc.wait(timeout=60)


def blob_content(repo: Path, sha: str) -> bytes:
    proc = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", sha],
                          capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git cat-file blob {sha} failed")
    return proc.stdout


def line_of(content: bytes, offset: int) -> int:
    return content[:offset].count(b"\n") + 1


# Cheap prefilters (C-speed substring search) before the regexes: a
# rule only runs if EVERY marker group has a hit (ANY alternative
# inside a group).  This is what keeps the scan fast on large data
# blobs; it never suppresses a match the regex would find, because
# every pattern contains one of its markers as a literal substring.
RULE_PREFILTERS: dict[str, list[list[bytes]]] = {
    "private_key": [[b"-----BEGIN"]],
    "github_token": [[b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_",
                      b"github_pat_"]],
    "hf_token": [[b"hf_"]],
    "sk_key": [[b"sk-"]],
    "aws_key": [[b"AKIA", b"ASIA", b"ABIA", b"ACCA"]],
    "url_credentials": [[b"://"], [b"@"]],
    # case-insensitive keywords: run on a lowercased copy
    "assigned_secret": [[b"api_key", b"apikey", b"secret_key",
                         b"access_key", b"access_token", b"api_token",
                         b"auth_token", b"auth_key", b"token", b"secret",
                         b"password", b"passwd", b"pwd"]],
}


def prefilter_pass(markers: list[list[bytes]], data: bytes) -> bool:
    return all(any(m in data for m in group) for group in markers)


def scan_content(blob: str, content: bytes) -> list[dict]:
    """Run the content rules over one blob; return raw findings.

    A value already caught by a specific token rule (GitHub, HF, sk,
    AWS) is not reported again by the generic assigned-secret rule.
    The assigned-secret rule matches case-insensitively on a
    lowercased copy of the content (byte offsets are preserved by
    bytes.lower(), so excerpts come from the original bytes).
    """
    lowered: bytes | None = None
    rule_matches: dict[str, list] = {}
    for rule, rx in CONTENT_RULES:
        data = content
        if rule == "assigned_secret":
            if lowered is None:
                lowered = content.lower()
            data = lowered
        if prefilter_pass(RULE_PREFILTERS[rule], data):
            rule_matches[rule] = list(rx.finditer(data))
    specific_values = {
        m.group(0).lower()
        for r in ("github_token", "hf_token", "sk_key", "aws_key")
        for m in rule_matches.get(r, [])}
    found: list[dict] = []
    for rule, rx in CONTENT_RULES:
        matches: dict[tuple, int] = {}
        details: dict[tuple, str] = {}
        for m in rule_matches.get(rule, []):
            if rule == "url_credentials":
                value, var = m.group(2), m.group(1).decode(
                    "utf-8", "replace")
            elif rule == "assigned_secret":
                # matched on the lowercased copy; read the excerpt from
                # the original bytes (lower() preserves byte offsets)
                value = content[m.start(2):m.end(2)]
                if value.lower() in specific_values:
                    continue
                var = content[m.start(1):m.end(1)].decode(
                    "utf-8", "replace")
            else:
                value, var = m.group(0), ""
            key = (line_of(content, m.start()), value)
            matches[key] = matches.get(key, 0) + 1
            details[key] = var
        items = sorted(matches.items())
        for (line, value), count in items[:MAX_MATCHES_PER_RULE]:
            detail = RULE_DETAILS[rule]
            if rule == "assigned_secret":
                detail = f"{detail} (variable '{details[(line, value)]}')"
            found.append(dict(
                rule=rule, blob=blob, line=line, excerpt=mask(value),
                detail=detail, count=count,
                extra_matches=max(0, len(items) - MAX_MATCHES_PER_RULE)))
    return found


def scan_filenames(blob: str, paths: set[str]) -> list[dict]:
    found = []
    for rule, test in FILENAME_RULES:
        for p in sorted(paths):
            if test(Path(p).name):
                found.append(dict(
                    rule=rule, blob=blob, line=None, excerpt="(filename)",
                    detail=f"login file name: {Path(p).name}", count=1,
                    extra_matches=0))
    return found


def maybe_decompress(path: str, data: bytes) -> tuple[bytes | None, str | None]:
    low = path.lower()
    try:
        if low.endswith(".zst"):
            if not shutil.which("zstd"):
                return None, "zstd CLI not available"
            p = subprocess.run(["zstd", "-dc"], input=data,
                              capture_output=True)
            if p.returncode != 0:
                return None, "zstd decode failed"
            return p.stdout, None
        if low.endswith(".gz"):
            return gzip.decompress(data), None
        if low.endswith((".xz", ".lzma")):
            return lzma.decompress(data), None
        if low.endswith(".bz2"):
            return bz2.decompress(data), None
    except Exception as e:                       # noqa: BLE001
        return None, f"decompression failed ({type(e).__name__})"
    return data, None


QUOTED_STRING_RE = re.compile(r'"[^"\n]*"|\'[^\'\n]*\'')


def looks_like_natural_text(data: bytes) -> str | None:
    """Raw natural-language text?  Quoted strings (JSON values, code)
    are removed first so metadata files with long note strings do not
    trigger the heuristic."""
    sample = data[:65536].decode("utf-8", errors="replace")
    if not sample:
        return None
    printable = sum(1 for ch in sample if ch.isprintable() or ch == "\n")
    if printable / len(sample) < 0.85:
        return None
    good = 0
    for line in sample.splitlines():
        stripped = QUOTED_STRING_RE.sub("", line).strip("{}[]:, \t")
        if len(stripped) < 60:
            continue
        letters = sum(1 for ch in stripped if ch.isalpha() or ch.isspace())
        if letters / len(stripped) >= 0.7:
            good += 1
        if good >= 3:
            return "natural-language text block (>= 3 long text lines)"
    return None


def corpus_text_finding(path: str, blob: str, data: bytes) -> dict | None:
    """One tracked file under data/corpus/: does it contain corpus text?"""
    content, err = maybe_decompress(path, data)
    if content is None:
        return dict(rule="corpus_text", blob=blob, line=None,
                    excerpt="(binary)", detail=f"{path}: compressed file "
                    f"under data/corpus/ could not be decoded ({err}); "
                    "fail closed", count=1, extra_matches=0)
    m = CORPUS_JSON_TEXT_RE.search(content[:CORPUS_SCAN_CAP])
    if m:
        return dict(rule="corpus_text", blob=blob,
                    line=line_of(content, m.start()), excerpt=mask(m.group(1)),
                    detail=f'{path}: JSON "text"/"content"/"body" field '
                    f"with {len(m.group(1))}+ characters of corpus text",
                    count=1, extra_matches=0)
    hint = looks_like_natural_text(content)
    if hint:
        return dict(rule="corpus_text", blob=blob, line=None,
                    excerpt=mask(content.lstrip()[:64]),
                    detail=f"{path}: {hint}", count=1, extra_matches=0)
    return None


def load_allowlist(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise RuntimeError(f"allow-list {path} is not valid JSON: {e}")
    if not isinstance(data, list):
        raise RuntimeError(f"allow-list {path} must be a JSON array")
    for entry in data:
        if not isinstance(entry, dict) or not all(
                k in entry for k in ("blob", "rule", "reason")):
            raise RuntimeError(
                f"allow-list {path}: every entry needs blob, rule, reason; "
                f"got {str(entry)[:120]}")
    return data


def resolve_commit(repo: Path, blob: str) -> str | None:
    """Earliest commit that introduced the blob (best effort)."""
    out = subprocess.run(
        ["git", "-C", str(repo), "log", "--all", "--find-object=" + blob,
         "--format=%H", "--reverse"],
        capture_output=True, text=True)
    first = out.stdout.splitlines()
    return first[0] if first else None


def human(msg: str) -> None:
    print(msg, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    parser.add_argument("--json", type=Path, default=None,
                        help="write the JSON report to this file instead "
                             "of stdout")
    parser.add_argument("--no-commits", action="store_true",
                        help="skip resolving the commit that introduced "
                             "each finding")
    args = parser.parse_args(argv)

    started = time.time()
    repo = args.repo
    allowlist = load_allowlist(args.allowlist)

    paths_by_blob, sizes = read_objects(repo)
    blobs = sorted(sizes)
    head_files = head_tree(repo)
    head_blobs = {sha for sha, _ in head_files.values()}
    head_sha = None
    if head_files:
        head_sha = git(repo, ["rev-parse", "HEAD"]).strip() or None

    small = [b for b in blobs if sizes[b] <= MAX_SCAN_BYTES]
    skipped_blobs = [b for b in blobs if sizes[b] > MAX_SCAN_BYTES]

    findings: list[dict] = []

    # --- pass 1: content rules over every scanned blob -----------------------
    for _blob, _content in iter_blobs(repo, small):
        findings.extend(scan_content(_blob, _content))

    # --- pass 2: filename rules over every blob (also skipped ones) ---------
    for blob in blobs:
        findings.extend(scan_filenames(blob, paths_by_blob.get(blob, set())))

    # --- pass 3: corpus text in tracked data/corpus/ files ------------------
    corpus_files = sorted(p for p in head_files
                          if p.startswith(CORPUS_PREFIX))
    for path in corpus_files:
        blob, _size = head_files[path]
        f = corpus_text_finding(path, blob, blob_content(repo, blob))
        if f:
            f["paths"] = [path]
            f["in_head"] = True
            findings.append(f)

    # --- decorate, deduplicate, allow-list ----------------------------------
    allow_keys = {(e["blob"], e["rule"]) for e in allowlist}
    final: list[dict] = []
    allowlisted: list[dict] = []
    seen: set[tuple] = set()
    for f in findings:
        key = (f["blob"], f["rule"], f["line"], f["detail"])
        if key in seen:
            continue
        seen.add(key)
        paths = f.get("paths") or sorted(paths_by_blob.get(f["blob"], set()))
        f["paths"] = paths[:MAX_PATHS_PER_FINDING]
        f["paths_truncated"] = len(paths) > MAX_PATHS_PER_FINDING
        f["in_head"] = f["blob"] in head_blobs
        if (f["blob"], f["rule"]) in allow_keys:
            reason = next(e["reason"] for e in allowlist
                         if e["blob"] == f["blob"] and e["rule"] == f["rule"])
            allowlisted.append(dict(f, reason=reason))
        else:
            final.append(f)

    # --- informational: largest blobs, big HEAD files ------------------------
    largest = sorted(blobs, key=lambda b: sizes[b], reverse=True)
    largest = largest[:LARGEST_BLOBS_REPORTED]
    over_50mb = [{"path": p, "size": s, "blob": sha}
                 for p, (sha, s) in sorted(head_files.items())
                 if s > HEAD_SIZE_REPORT]

    # --- commit resolution ----------------------------------------------------
    if not args.no_commits:
        for i, f in enumerate(final[:MAX_COMMIT_RESOLUTIONS]):
            f["commit"] = resolve_commit(repo, f["blob"])
    for f in final:
        f.setdefault("commit", None)

    matched = {(f["blob"], f["rule"]) for f in final} | \
              {(f["blob"], f["rule"]) for f in allowlisted}
    stale = [e for e in allowlist if (e["blob"], e["rule"]) not in matched]

    result = "FAIL" if final else "PASS"
    report = {
        "tool": "check_secrets",
        "result": result,
        "repo": str(repo),
        "head": head_sha,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - started, 1),
        "counts": {
            "blobs_total": len(blobs),
            "blobs_scanned": len(small),
            "blobs_skipped_large": len(skipped_blobs),
            "findings": len(final),
            "findings_allowlisted": len(allowlisted),
        },
        "findings": final,
        "allowlisted": allowlisted,
        "stale_allowlist": stale,
        "skipped_large_blobs": [
            {"blob": b, "size": sizes[b],
             "paths": sorted(paths_by_blob.get(b, set()))[:4],
             "in_head": b in head_blobs}
            for b in sorted(skipped_blobs, key=lambda b: sizes[b],
                            reverse=True)],
        "largest_blobs": [
            {"blob": b, "size": sizes[b],
             "paths": sorted(paths_by_blob.get(b, set()))[:4],
             "in_head": b in head_blobs}
            for b in largest],
        "head_files_over_50mb": over_50mb,
        "corpus_files_checked": corpus_files,
    }
    out = json.dumps(report, indent=1)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(out + "\n")
    else:
        print(out)

    # --- human summary ----------------------------------------------------------
    human(f"check_secrets on {repo} (HEAD {head_sha})")
    human(f"blobs: {len(blobs)} total, {len(small)} scanned, "
          f"{len(skipped_blobs)} skipped "
          f"(> {MAX_SCAN_BYTES // (1 << 20)} MB)")
    for f in final:
        where = f"{f['paths'][0]}:{f['line']}" if f["paths"] and f["line"] \
            else (f["paths"][0] if f["paths"] else "<no path>")
        extra = f" (+{f['extra_matches']} more matches)" if f["extra_matches"] \
            else ""
        commit = f["commit"][:10] if f.get("commit") else "-"
        human(f"  FINDING {f['rule']}  {where}  blob={f['blob'][:12]}  "
              f"commit={commit}  head={'yes' if f['in_head'] else 'no'}  "
              f"excerpt={f['excerpt']!r}{extra}  ({f['detail']})")
    for f in allowlisted:
        human(f"  allow-listed {f['rule']} blob={f['blob'][:12]}: "
              f"{f['reason']}")
    for e in stale:
        human(f"  WARNING stale allow-list entry blob={e['blob'][:12]} "
              f"rule={e['rule']}")
    for b in report["skipped_large_blobs"]:
        paths = ", ".join(b["paths"]) or "<no path>"
        human(f"  SKIPPED large blob {b['blob'][:12]} "
              f"({b['size'] / (1 << 20):.1f} MiB): {paths}")
    for b in report["largest_blobs"]:
        paths = ", ".join(b["paths"]) or "<no path>"
        human(f"  large blob {b['blob'][:12]} ({b['size'] / (1 << 20):.1f} "
              f"MiB, {'in HEAD' if b['in_head'] else 'history only'}): "
              f"{paths}")
    for f in over_50mb:
        human(f"  HEAD file over 50 MiB: {f['path']} "
              f"({f['size'] / (1 << 20):.1f} MiB, blob {f['blob'][:12]})")
    human(f"elapsed {report['elapsed_s']} s")
    human(f"RESULT: {result} {len(final)} finding(s) "
          f"({len(allowlisted)} allow-listed)")
    return 1 if final else 0


if __name__ == "__main__":
    sys.exit(main())
