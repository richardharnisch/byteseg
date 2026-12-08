"""CI gate for the paper's numbers: paper vs committed result files.

Exits 0 only if ALL of the following hold; prints a clear list of every
failure otherwise:

1. Regenerating numbers.tex from the committed result files reproduces the
   committed paper/numbers.tex byte for byte (no hand edits, no stale
   numbers).
2. Every macro used in paper/sections/*.tex is defined in numbers.tex
   (CamelCase macros follow the make_numbers.py naming convention).
3. Every defined macro's recorded source file exists.
4. paper/sections/*.tex contain no numeric literal outside
   paper/number_allowlist.tsv. LaTeX comments (including % TODO lines),
   \\ref/\\cite/\\label and similar command arguments, and length arguments
   (1em, 0.5\\textwidth inside commands) are ignored; identifiers such as
   sat-3l-sm or i7-1195G7 are not numeric literals.
5. Every allowlist entry still occurs in its file (no stale entries).

If the prose needs a number that has NO committed result file behind it, do
not invent one: the checker must stay red until a result file exists (the
allowlist is only for protocol constants, versions, margins, dataset facts
and cited external facts, never for this paper's own measurements).
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

# check_numbers.py lives next to make_numbers.py; make it importable both as
# a script and as a module from the tests.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_numbers
from make_numbers import Sources, collect_macros, render_numbers_tex

REPO_ROOT = make_numbers.REPO_ROOT
PAPER_DIR = REPO_ROOT / "paper"
ALLOWLIST = PAPER_DIR / "number_allowlist.tsv"
NUMBERS_TEX = PAPER_DIR / "numbers.tex"

ALLOWLIST_COLUMNS = ("literal", "file", "reason", "source")

# What the literal scan ignores --------------------------------------------
COMMENT_RE = re.compile(r"(?<!\\)%[^\n]*")  # % comment to EOL (not \%)
CMD_RE = re.compile(
    r"\\(?:cite[a-zA-Z]*|ref|eqref|pageref|autoref|cref|label|url|href"
    r"|includegraphics|input|include|bibliography|bibliographystyle)"
    r"\*?(?:\[[^\]]*\])?\{[^{}]*\}"
)
LENGTH_RE = re.compile(r"\d+(?:\.\d+)?(?:em|ex|pt|bp|sp|pc|mm|cm|in)(?![A-Za-z])")
TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*")
USED_MACRO_RE = re.compile(r"\\([A-Z][a-z][A-Za-z]*)")
# a CamelCase macro followed by whitespace and then a letter/digit: TeX
# swallows that whitespace, gluing the expansion to the next word; write
# \MacroName{} instead
GLUED_MACRO_RE = re.compile(
    r"\\([A-Z][a-z][A-Za-z]*)(?![A-Za-z])(?=\s*[A-Za-z0-9])"
)
NUMBERS_LINE_RE = re.compile(
    r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\} % ([^:]+): (.*)$"
)


def strip_ignored(line: str) -> str:
    """Mask comments, citation/reference arguments and lengths."""
    line = COMMENT_RE.sub(" ", line)
    line = CMD_RE.sub(" ", line)
    line = LENGTH_RE.sub(" ", line)
    return line


def find_literals(text: str) -> list[tuple[int, str]]:
    """Numeric literals in prose: (1-based line number, token).

    A token that contains a '.' or ',' is a decimal number or a version
    string and always counts (v2.13, 2.5th, 1.32.0, 18,314). An all-digit
    token counts only when it is not glued to a letter on either side, so
    identifiers such as sat-3l-sm, OPUS-100 still count (corpus names must
    be allowlisted) while i7-1195G7 or G7 do not.
    """
    found: list[tuple[int, str]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = strip_ignored(raw)
        for m in TOKEN_RE.finditer(line):
            token = m.group(0)
            if "." in token or "," in token:
                found.append((lineno, token))
                continue
            before = line[m.start() - 1] if m.start() else ""
            after = line[m.end()] if m.end() < len(line) else ""
            if not (before.isalpha() or after.isalpha()):
                found.append((lineno, token))
    return found


def used_macros(text: str) -> set[str]:
    return set(USED_MACRO_RE.findall(text))


def load_allowlist(path: Path) -> list[dict]:
    """Parse number_allowlist.tsv; raise ValueError on a malformed file."""
    if not path.exists():
        raise ValueError(f"allowlist not found: {path}")
    rows: list[dict] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"allowlist is empty: {path}")
    header = lines[0].split("\t")
    if tuple(header) != ALLOWLIST_COLUMNS:
        raise ValueError(
            f"{path}: header must be '{'\t'.join(ALLOWLIST_COLUMNS)}', got {header}"
        )
    for lineno, line in enumerate(lines[1:], 2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) != len(ALLOWLIST_COLUMNS):
            raise ValueError(
                f"{path}:{lineno}: expected {len(ALLOWLIST_COLUMNS)} "
                f"tab-separated columns, got {len(cells)}"
            )
        literal, file_, reason, source = (c.strip() for c in cells)
        if not literal or not file_:
            raise ValueError(f"{path}:{lineno}: empty 'literal' or 'file'")
        rows.append(
            {
                "literal": literal,
                "file": file_,
                "reason": reason,
                "source": source,
                "line": lineno,
            }
        )
    return rows


def parse_numbers_tex(text: str, path: Path) -> dict[str, tuple[str, str, str]]:
    """name -> (value, source, key) from a rendered numbers.tex."""
    macros: dict[str, tuple[str, str, str]] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.startswith("\\newcommand"):
            continue
        m = NUMBERS_LINE_RE.match(line)
        if not m:
            raise ValueError(
                f"{path}:{lineno}: unparsable macro line {line!r} "
                "(expected \\newcommand{\\Name}{value} % source: key)"
            )
        name, value, source, key = m.groups()
        macros[name] = (value, source, key)
    return macros


def run_check(
    sources: Sources,
    paper_dir: Path,
    allowlist_path: Path,
    root: Path,
) -> tuple[list[str], list[str]]:
    """Return (failures, ok_summary). failures empty <=> exit 0."""
    failures: list[str] = []
    ok: list[str] = []
    sections_dir = paper_dir / "sections"
    numbers_tex = paper_dir / "numbers.tex"

    section_files = sorted(sections_dir.glob("*.tex")) if sections_dir.is_dir() else []
    if not section_files:
        failures.append(f"no .tex files found under {sections_dir}")

    # --- 1. regeneration matches the committed numbers.tex ----------------
    if not numbers_tex.exists():
        failures.append(f"missing {numbers_tex}")
        return failures, ok
    committed = numbers_tex.read_text(encoding="utf-8")
    regenerated = render_numbers_tex(collect_macros(sources))
    fd, tmp_name = tempfile.mkstemp(suffix=".tex", prefix="numbers_regen_")
    tmp = Path(tmp_name)
    with open(fd, "w", encoding="utf-8") as f:
        f.write(regenerated)
    try:
        regen_macros = parse_numbers_tex(regenerated, tmp)
        committed_macros = parse_numbers_tex(committed, numbers_tex)
    finally:
        tmp.unlink(missing_ok=True)
    if committed == regenerated:
        ok.append(
            f"{numbers_tex.relative_to(root)} matches a fresh regeneration "
            f"({len(regen_macros)} macros)"
        )
    else:
        failures.append(
            f"{numbers_tex.relative_to(root)} does not match a fresh "
            "regeneration (hand-edited, or a result file changed; "
            "run scripts/paper/make_numbers.py and review the diff)"
        )
        for name in sorted(set(committed_macros) | set(regen_macros)):
            old = committed_macros.get(name)
            new = regen_macros.get(name)
            if old == new:
                continue
            if old and new:
                failures.append(
                    f"  macro \\{name}: committed {old[0]!r}, "
                    f"result files now give {new[0]!r} ({new[1]}: {new[2]})"
                )
            elif new:
                failures.append(
                    f"  macro \\{name}: missing from the committed file, "
                    f"result files give {new[0]!r}"
                )
            else:
                failures.append(
                    f"  macro \\{name}: committed {old[0]!r} no longer produced "
                    "by the result files"
                )

    # --- 2/3. macro definitions, usage, and their source files -----------
    for name, (_, source, _) in sorted(committed_macros.items()):
        if not (root / source).exists():
            failures.append(
                f"{numbers_tex.relative_to(root)}: source file {source!r} of "
                f"macro \\{name} does not exist"
            )
    if committed_macros and not failures:
        ok.append(f"all {len(committed_macros)} macro source files exist")

    used: set[str] = set()
    glued: set[str] = set()
    for section in section_files:
        text = COMMENT_RE.sub(" ", section.read_text(encoding="utf-8"))
        used |= used_macros(text)
        glued |= set(GLUED_MACRO_RE.findall(text))
    undefined = used - set(committed_macros)
    for name in sorted(undefined):
        failures.append(
            f"paper/sections: macro \\{name} is used but not defined in "
            f"{numbers_tex.relative_to(root)}"
        )
    for name in sorted(glued):
        failures.append(
            f"paper/sections: macro \\{name} is followed by whitespace and a "
            "letter or digit (write \\MacroName{} or TeX swallows the space)"
        )
    if used and not undefined and not glued:
        ok.append(
            f"every macro used in paper/sections is defined ({len(used)} used)"
        )

    # --- 4/5. numeric literals vs the allowlist ---------------------------
    try:
        entries = load_allowlist(allowlist_path)
    except ValueError as e:
        failures.append(str(e))
        return failures, ok
    allowed = {(e["literal"], e["file"]) for e in entries}
    occurred: set[tuple[str, str]] = set()
    literal_count = 0
    for section in section_files:
        rel = section.relative_to(root).as_posix()
        text = section.read_text(encoding="utf-8")
        for lineno, token in find_literals(text):
            literal_count += 1
            occurred.add((token, rel))
            if (token, rel) not in allowed:
                failures.append(
                    f"{rel}:{lineno}: numeric literal {token!r} is not in "
                    f"{allowlist_path.relative_to(root)} (measured numbers must "
                    "be macros from numbers.tex; constants need an allowlist "
                    "entry)"
                )
    for entry in entries:
        if (entry["literal"], entry["file"]) not in occurred:
            failures.append(
                f"{allowlist_path.relative_to(root)}:{entry['line']}: stale "
                f"entry: literal {entry['literal']!r} does not occur in "
                f"{entry['file']} (remove or update the entry)"
            )
    if not failures:
        ok.append(
            f"{literal_count} numeric literals in paper/sections are "
            f"allowlisted ({len(entries)} entries, none stale)"
        )
    return failures, ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper-dir", type=Path, default=PAPER_DIR)
    parser.add_argument("--allowlist", type=Path, default=ALLOWLIST)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    sources = make_numbers.default_sources(args.root)
    try:
        failures, ok = run_check(sources, args.paper_dir, args.allowlist, args.root)
    except ValueError as e:
        print(f"FAIL {e}")
        return 1

    for line in ok:
        print(f"OK   {line}")
    for line in failures:
        print(f"FAIL {line}")
    if failures:
        print(f"\n{len(failures)} failure(s); the paper does not match the "
              "committed result files and must not be submitted.")
        return 1
    print("\nAll paper numbers match the committed result files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
