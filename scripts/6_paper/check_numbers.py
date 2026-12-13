"""Check that the paper matches the committed result files.

    python scripts/6_paper/check_numbers.py    # exit 0: every check passes

The contract: every measured number in the paper is a macro in
paper/numbers.tex (make_numbers.py), every table and figure is generated
into paper/tables/ and paper/figures/ (make_tables.py, make_figures.py),
all from committed result files, and none of these files is edited by
hand.  Exits 0 only if ALL of the following hold; prints every failure
otherwise:

1. Regenerating numbers.tex from the committed result files reproduces the
   committed paper/numbers.tex byte for byte (no hand edits, no stale
   numbers).
2. Every macro used in paper/sections/*.tex is defined in numbers.tex and
   written as \\Macro{} (never glued to the next word).
3. Every defined macro's recorded source file exists.
4. paper/sections/*.tex contain no numeric literal outside
   paper/number_allowlist.tsv. LaTeX comments (including % TODO lines),
   \\ref/\\cite/\\label and similar command arguments, and length arguments
   (1em, 0.5\\textwidth inside commands) are ignored; digits glued to a
   letter (sat-3l-sm, i7-1195G7) are not numeric literals, while OPUS-100
   or UDPipe~1 are.
5. Every allowlist entry still occurs in its file (no stale entries).
6. Every generated table and figure sidecar named in the manifest
   paper/generated.json is regenerated into a temporary directory from the
   control file the manifest records (paper/tables_config_final.json) and
   matches the committed file byte for byte, every manifest sha256 matches
   the committed file, and no file sits in paper/tables/ or paper/figures/
   that the config does not produce.
7. No file under paper/tables/ or paper/figures/ that the paper \\input or
   \\includegraphics (paper/main.tex, paper/sections/*.tex) contains the
   placeholder marker SYNTHETIC (case-insensitive), and a referenced
   figure's JSON sidecar does not declare "synthetic": true: a synthetic
   placeholder must never reach the paper.
8. Every test-split table the paper inputs was generated from the final
   control file, never from a development preview.

The allowlist (columns literal, file, reason, source) is only for numbers
that are not this paper's measurements: protocol constants, margins,
software and dataset versions, dataset facts and cited external facts.  A
row must say where the value is defined (a config, a script constant, a
cited paper) and must be removed as soon as the literal disappears or
becomes a macro.  If the prose needs a measured number that has NO
committed result file behind it, do not invent one: the checker must stay
red until a result file exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

# make_numbers.py lives next to this file; make it importable when this
# file runs as a script.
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
    OPUS-100 counts (corpus names must be allowlisted) while sat-3l-sm,
    i7-1195G7 or G7 do not.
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


def check_generated(paper_dir: Path, root: Path) -> tuple[list[str], list[str]]:
    """Check 6: the generated tables and figures vs paper/generated.json.

    The manifest (written by make_tables.py / make_figures.py) records the
    control file its outputs were generated from
    (paper/tables_config_final.json) and names every generated
    file; this regenerates all of them into a temporary directory from
    that control file and its inputs and fails if any committed file
    differs, if a named file is missing, if the manifest's recorded
    sha256 disagrees with the committed file, or if a file sits in
    paper/tables/ or paper/figures/ that the config does not produce.

    A paper without a manifest and without generated files passes silently
    (nothing to check); generated files without a manifest fail.
    """
    import make_tables

    failures: list[str] = []
    ok: list[str] = []
    manifest = paper_dir / "generated.json"
    generated_dirs = [d for d in ("tables", "figures")
                      if (paper_dir / d).is_dir()]
    generated_files = sorted(
        (p.relative_to(root).as_posix()
         for d in generated_dirs
         for p in (paper_dir / d).iterdir()
         if p.is_file() and p.name != "README.md"))
    if not manifest.is_file():
        if generated_files:
            failures.append(
                "paper/tables or paper/figures contain generated files but "
                "the manifest paper/generated.json is missing (run "
                "scripts/6_paper/make_tables.py and make_figures.py)")
        return failures, ok

    try:
        doc = make_tables.load_config(manifest)
        config_file = doc.get("config_file")
        if not config_file:
            raise ValueError("misses the 'config_file' key (which control "
                             "file the outputs were generated from)")
        control_path = root / config_file
        if not control_path.is_file():
            raise ValueError(
                f"names the control file {config_file!r}, which does not "
                "exist under the repository (the manifest is stale, or "
                "the control file was renamed); regenerate with "
                "scripts/6_paper/make_tables.py and make_figures.py")
        control = make_tables.load_config(control_path)
        config = control.get("config")
        if config is None:
            raise ValueError(f"{config_file}: misses the 'config' section")
        make_tables.validate_config(config)
        recorded = make_tables.manifest_entries(doc)
    except (ValueError, OSError) as e:
        failures.append(f"paper/generated.json: {e}")
        return failures, ok
    if not recorded:
        failures.append("paper/generated.json: no generated outputs recorded "
                        "(run scripts/6_paper/make_tables.py and "
                        "make_figures.py)")
        return failures, ok

    with tempfile.TemporaryDirectory(prefix="generated_regen_") as td:
        tmp = Path(td)
        regenerated: dict[str, Path] = {}
        try:
            for entry in make_tables.generate_tables(config, root,
                                                     tmp / "tables"):
                regenerated[entry["path"]] = (
                    tmp / "tables" / Path(entry["path"]).name)
            if config.get("figures"):
                import make_figures
                for entry in make_figures.generate_figure(config, root,
                                                          tmp / "figures"):
                    regenerated[entry["path"]] = (
                        tmp / "figures" / Path(entry["path"]).name)
                    regenerated[entry["sidecar"]] = (
                        tmp / "figures" / Path(entry["sidecar"]).name)
        except (ValueError, KeyError, TypeError, OSError) as e:
            failures.append(
                f"regenerating the tables/figures from {config_file} "
                f"failed: {e}")
            return failures, ok

        for path, regen in sorted(regenerated.items()):
            committed = root / path
            if not committed.is_file():
                failures.append(f"{path}: named by the config but missing "
                                "from the repository")
            elif committed.read_bytes() != regen.read_bytes():
                failures.append(
                    f"{path} does not match a fresh regeneration "
                    "(hand-edited, or an input changed; run "
                    "scripts/6_paper/make_tables.py / make_figures.py and "
                    "review the diff)")
            else:
                ok.append(f"{path} matches a fresh regeneration")

    named = set(regenerated)
    for entry in recorded:
        for key in ("path", "sidecar"):
            path = entry.get(key)
            if not path:
                continue
            committed = root / path
            if not committed.is_file():
                failures.append(f"{path}: recorded in paper/generated.json "
                                "but missing from the repository")
                continue
            sha_key = ("sha256" if key == "path" else "sidecar_sha256")
            if entry.get(sha_key) and \
                    entry[sha_key] != hashlib.sha256(
                        committed.read_bytes()).hexdigest():
                failures.append(
                    f"{path}: sha256 recorded in paper/generated.json "
                    f"({entry[sha_key][:12]}...) does not match the "
                    "committed file (the manifest is stale; regenerate)")
            if path not in named:
                failures.append(
                    f"{path}: recorded in paper/generated.json but no "
                    "longer produced by the config (stale manifest entry)")
    for path in generated_files:
        if path not in named:
            failures.append(
                f"{path}: sits in paper/tables or paper/figures but is not "
                "produced by the config in paper/generated.json "
                "(hand-written or stale; do not edit generated files)")
    if failures:
        return failures, ok
    ok.append(f"all {len(named)} generated tables and figures match the "
              "manifest and a fresh regeneration")
    return failures, ok


# What the generated-input scan reads ---------------------------------------
# \input{...}/\include{...} and \includegraphics[...]{...} targets that
# point under paper/tables or paper/figures (check 7)
LATEX_INPUT_RE = re.compile(r"\\(?:input|include)\*?\{([^{}]+)\}")
GRAPHICS_RE = re.compile(
    r"\\includegraphics\*?(?:\[[^\]]*\])?\{([^{}]+)\}")
SYNTHETIC_MARKER = "synthetic"        # case-insensitive; a file that
#                                      carries it is a placeholder, not
#                                      a result


def referenced_generated_files(paper_dir: Path) -> list[tuple[str, Path]]:
    """Every file under paper/tables or paper/figures that the paper
    \\inputs or \\includegraphics (paper/main.tex and paper/sections/*.tex),
    as (kind, path) with kind 'input' or 'graphics' and the path relative
    to paper_dir; an omitted extension is resolved (\\input{tables/main}
    is main.tex, \\includegraphics{figures/speed_accuracy} is the
    .pdf/.png/... that exists)."""
    texts: list[Path] = []
    main = paper_dir / "main.tex"
    if main.is_file():
        texts.append(main)
    sections = paper_dir / "sections"
    if sections.is_dir():
        texts += sorted(p for p in sections.glob("*.tex") if p.is_file())
    found: list[tuple[str, Path]] = []
    for tex in texts:
        text = COMMENT_RE.sub(" ", tex.read_text(encoding="utf-8"))
        for kind, regex in (("input", LATEX_INPUT_RE),
                            ("graphics", GRAPHICS_RE)):
            for m in regex.finditer(text):
                found.append((kind, Path(m.group(1).strip())))
    out: list[tuple[str, Path]] = []
    for kind, target in found:
        path = (paper_dir / target).resolve()
        try:
            rel = path.relative_to(paper_dir.resolve())
        except ValueError:
            continue          # outside paper/ (acl.sty, the logo, ...)
        if rel.parts and rel.parts[0] not in ("tables", "figures"):
            continue
        if not path.suffix:
            # \input{tables/main} means main.tex; an extensionless
            # \includegraphics target is tried against the graphic types
            if kind == "input":
                candidates = [path.with_suffix(".tex")]
            else:
                candidates = [path.with_suffix(ext)
                              for ext in (".pdf", ".png", ".jpg", ".jpeg",
                                          ".eps")]
            path = next((c for c in candidates if c.is_file()), path)
        out.append((kind, path))
    # deduplicate on the resolved path, stable order
    seen = set()
    unique = []
    for kind, path in out:
        if path in seen:
            continue
        seen.add(path)
        unique.append((kind, path))
    return unique


def check_no_synthetic(paper_dir: Path, root: Path) -> tuple[list[str],
                                                             list[str]]:
    """Check 7: no file under paper/tables or
    paper/figures that the paper \\inputs or \\includegraphics may be a
    synthetic placeholder.  A placeholder table/figure carries the marker
    string SYNTHETIC (case-insensitive, comment header or watermark) and
    a placeholder figure's JSON sidecar declares \"synthetic\": true --
    either fails the check, as does a referenced file that does not exist
    (the paper cannot build from it).  Unreferenced files are check 6's
    business (they must be produced by the config)."""
    failures: list[str] = []
    ok: list[str] = []
    checked = 0
    for _kind, path in referenced_generated_files(paper_dir):
        try:
            rel = path.relative_to(root)
        except ValueError:
            rel = path
        if not path.is_file():
            failures.append(
                f"{rel}: the paper \\inputs or \\includegraphics this "
                "file, but it does not exist (regenerate it, or remove "
                "the reference)")
            continue
        checked += 1
        if SYNTHETIC_MARKER in path.read_text(encoding="utf-8",
                                              errors="replace").lower():
            failures.append(
                f"{rel}: contains the placeholder marker "
                f"{SYNTHETIC_MARKER.upper()} (case-insensitive): a "
                "synthetic file must never reach the paper; "
                "regenerate it from real result files")
            continue
        if path.parent.name == "figures":
            sidecar = path.with_suffix(".json")
            if sidecar.is_file():
                try:
                    doc = json.loads(sidecar.read_text(encoding="utf-8"))
                except ValueError:
                    doc = None
                if isinstance(doc, dict) and doc.get("synthetic"):
                    try:
                        sidecar_rel = sidecar.relative_to(root)
                    except ValueError:
                        sidecar_rel = sidecar
                    failures.append(
                        f"{sidecar_rel}: the figure's sidecar declares "
                        '"synthetic": true; a synthetic figure must never '
                        "reach the paper")
                    continue
    if checked and not failures:
        ok.append(f"none of the {checked} generated tables/figures the "
                  "paper inputs carries the SYNTHETIC placeholder marker")
    return failures, ok


# Tables that report the test split: the paper may input them only when
# paper/generated.json records the final control file (never a dev preview).
FINAL_ONLY_TABLES = ("main", "tools", "perlang", "secondary", "systems",
                     "seeds", "frontier_single", "frontier_pair")
FINAL_CONFIG = "paper/tables_config_final.json"


def check_final_tables(paper_dir: Path, root: Path) -> tuple[list[str],
                                                             list[str]]:
    """Check 8: a test-split table the paper inputs must come from the
    final control file."""
    failures: list[str] = []
    ok: list[str] = []
    used = [path for kind, path in referenced_generated_files(paper_dir)
            if path.parent.name == "tables" and path.stem in FINAL_ONLY_TABLES]
    if not used:
        return failures, ok
    manifest = paper_dir / "generated.json"
    cfg = None
    if manifest.is_file():
        try:
            cfg = json.loads(manifest.read_text(encoding="utf-8")).get(
                "config_file")
        except ValueError:
            cfg = None
    if cfg != FINAL_CONFIG:
        names = ", ".join(sorted(p.stem for p in used))
        failures.append(
            f"paper/generated.json: the paper inputs the test-split tables "
            f"({names}) but they were generated from {cfg!r}, not "
            f"{FINAL_CONFIG} (a preview table must never reach the paper)")
    else:
        ok.append(f"the test-split tables the paper inputs come from "
                  f"{FINAL_CONFIG}")
    return failures, ok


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
            "run scripts/6_paper/make_numbers.py and review the diff)"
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

    # --- 6. generated tables and figures vs the manifest -----------------
    gen_failures, gen_ok = check_generated(paper_dir, root)
    failures += gen_failures
    ok += gen_ok

    # --- 7. no synthetic placeholder reaches the paper -------------------
    syn_failures, syn_ok = check_no_synthetic(paper_dir, root)
    failures += syn_failures
    ok += syn_ok

    # --- 8. test-split tables only from the final control file -----------
    fin_failures, fin_ok = check_final_tables(paper_dir, root)
    failures += fin_failures
    ok += fin_ok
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
