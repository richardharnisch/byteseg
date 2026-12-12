#!/usr/bin/env python3
"""Generate the paper's tables (paper/tables/*.tex) from committed result files.

Contract (scripts/paper/README.md): every table in the paper is regenerated
by a committed script from committed result files; paper/tables/ is never
edited by hand.  The inputs are named by ONE control file per input state:

  paper/tables_config_preview.json   the DEV preview (the 20 Phase-1
                                     languages; the committed state)
  paper/tables_config_final.json     the test split over the 81 main-table
                                     languages (the students' cells exist
                                     only after their one logged test run)

Each control file holds a 'config' section that names, per table and
figure, the result files and systems it is built from (files and systems,
never a measured number), plus the split, the language list, the datasets,
the corrupted variant's name on that split (sacrene on dev, corrupted on
test) and the timing ids.  A timing id may contain a glob character (*);
it is resolved against the timing directory and must match exactly one
file.  paper/generated.json records which control file the committed
tables and figures were generated from, plus the manifest (every generated
file with its sha256); check_numbers.py check 6 regenerates everything
from the recorded control file and fails on any byte difference.

Every measured number in a table comes from a committed result file, never
from a constant here: accuracy and CIs from the per-cell JSONs
(scripts/final_eval/run_eval.py) and the paired-bootstrap compare JSONs
(scripts/final_eval/compare.py), tool comparisons from the tools-gate
summaries (scripts/final_eval/tools_gate.py), secondary cells from
run_secondary.py, throughput/latency/RSS/size/load from the per-config
timing JSONs (scripts/speed2/run_timing.py).  A missing timing record is
printed as an em dash, never as a number.

Usage:
    python scripts/paper/make_tables.py --config paper/tables_config_preview.json
    python scripts/paper/make_tables.py --config <cfg> --check   # compare only
    python scripts/paper/make_tables.py --config <cfg> --check-inputs
        # list every input file present/missing; exit 1 if any is missing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_numbers  # noqa: E402  (fmt_int: LaTeX-safe thousands separators)

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"
DEFAULT_CONFIG = PAPER_DIR / "tables_config_preview.json"
MANIFEST_JSON = PAPER_DIR / "generated.json"
TABLES_DIR = PAPER_DIR / "tables"

TABLE_NAMES = ("main", "tools", "speed", "perlang", "secondary", "ablations",
               "repro", "systems", "seeds", "frontier_single",
               "frontier_pair", "specialists")
# repro is the one table that never reads the config's split-dependent
# roots: it always reads the two committed compare files named in its own
# config entry (results/sateval/compare, the corrupted-benchmark
# reproduction), so it is identical from either control file (build_repro)
REAL_INPUT_TABLES = frozenset({"repro"})
CLEAN = "clean"                     # the clean variant's name on every split
CONTAMINATION_MARKER = "test treebank overlap"   # substring of the cell JSON's
# contamination field that marks a tool as trained on the eval treebanks
MISSING = "--"                      # LaTeX em dash for a value a file lacks
# the control file of a split (the generated header's regenerate command)
CONFIG_OF_SPLIT = {"dev": "paper/tables_config_preview.json",
                   "test": "paper/tables_config_final.json"}

# ---------------------------------------------------------------- formatting
# EVERY cell value of every table is formatted by one of these functions;
# the builders never format a number inline.


def fmt_f1(frac: float) -> str:
    """Macro/cell F1 (a 0-1 fraction) in points, two decimals."""
    return f"{100.0 * frac:.2f}"


def fmt_diff(frac: float) -> str:
    """A difference of F1 fractions in points, signed, in math mode."""
    return f"${100.0 * frac:+.2f}$"


def fmt_diff_ci(diff: float, lo: float, hi: float) -> str:
    """A difference with its 95% CI as one math group (main table cell)."""
    return (f"${100.0 * diff:+.2f}\\, [{100.0 * lo:+.2f}, "
            f"{100.0 * hi:+.2f}]$")


def fmt_diff_ci_main(diff: float, lo: float, hi: float) -> str:
    """The main table's compact difference cell: the difference, then its
    95% CI in script size (the full-width table must fit \\textwidth)."""
    return (f"${100.0 * diff:+.2f}$\\,{{\\scriptsize$[{100.0 * lo:+.2f}, "
            f"{100.0 * hi:+.2f}]$}}")


def fmt_mean_sd(mean: float, sd: float) -> str:
    """A mean over seeds with its standard deviation, F1 points."""
    return f"{100.0 * mean:.2f}\\,({100.0 * sd:.2f})"


def fmt_speedup(x: float) -> str:
    """A throughput ratio, one decimal."""
    return f"{x:.1f}"


def fmt_chars(x: float) -> str:
    """Throughput in characters per second, integer, {,}-separated."""
    return make_numbers.fmt_int(int(round(x)))


def fmt_ms(x: float) -> str:
    """A latency in milliseconds, one decimal."""
    return f"{x:.1f}"


def fmt_mb(x: float) -> str:
    """A model size in megabytes, trailing zero dropped."""
    return make_numbers.fmt_float(x, 1)


def fmt_rss_mb(kb: float) -> str:
    """Peak resident set size (kB, as ru_maxrss reports) in MiB, integer."""
    return make_numbers.fmt_int(int(round(kb / 1024.0)))


def fmt_seconds(x: float) -> str:
    """A load time in seconds, two decimals, fixed (table column)."""
    return f"{x:.2f}"


def fmt_int(x: int) -> str:
    """A plain count, {,}-separated."""
    return make_numbers.fmt_int(int(x))


def tex_escape(s: str) -> str:
    """Escape the LaTeX specials that occur in labels (system names)."""
    for ch, rep in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"),
                    ("%", r"\%"), ("$", r"\$"), ("#", r"\#")):
        s = s.replace(ch, rep)
    return s


def _mean(values) -> float:
    return sum(values) / len(values)


def _sd(values) -> float:
    """Population standard deviation over the seeds (exactly 0.0 for one
    value or a set of equal values)."""
    m = _mean(values)
    return (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


# ------------------------------------------------------------------ config


def load_config(path: Path) -> dict:
    """Load the JSON or YAML control file."""
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml
        doc = yaml.safe_load(text)
    else:
        try:
            doc = json.loads(text)
        except json.JSONDecodeError:
            import yaml
            doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: the control file must be a mapping")
    return doc


def _require(mapping: dict, keys: tuple, where: str) -> None:
    """Fail with a precise message if a config entry misses required keys."""
    if not isinstance(mapping, dict):
        raise ValueError(f"{where}: expected a mapping, got "
                         f"{type(mapping).__name__}")
    for key in keys:
        if key not in mapping:
            raise ValueError(f"{where}: misses required key {key!r}")


def _is_str_list(value, where: str) -> list:
    if not isinstance(value, list) or not value or \
            not all(isinstance(v, str) for v in value):
        raise ValueError(f"{where} must be a non-empty list of names")
    return value


def _timing_id(row: dict, key: str, where: str) -> str | None:
    """An optional timing id (timing_t1/timing_t4/latency): absent or a
    non-empty string (a file-name pattern in the timing directory)."""
    tid = row.get(key)
    if tid is None:
        return None
    if not isinstance(tid, str) or not tid:
        raise ValueError(f"{where}.{key} must be a non-empty timing id")
    return tid


def validate_config(config: dict) -> None:
    """Fail with a precise message on any malformed config entry."""
    for key, types in (("split", str), ("langs", list), ("datasets", list),
                       ("no_space_langs", list), ("corrupted_variant", str),
                       ("threads", dict), ("inputs", dict),
                       ("sat_rows", list), ("students", dict),
                       ("tables", dict)):
        if key not in config:
            raise ValueError(f"config misses required key {key!r}")
        if not isinstance(config[key], types):
            raise ValueError(f"config key {key!r} must be a "
                             f"{types.__name__}")
    if config["split"] not in ("dev", "test"):
        raise ValueError("config 'split' must be 'dev' or 'test'")
    _is_str_list(config["langs"], "config 'langs'")
    _is_str_list(config["datasets"], "config 'datasets'")
    _is_str_list(config["no_space_langs"], "config 'no_space_langs'")
    cv = config["corrupted_variant"]
    if cv == CLEAN or not cv:
        raise ValueError("config 'corrupted_variant' must name the corrupted"
                         " build of the split (sacrene on dev, corrupted on "
                         "test), never 'clean'")
    if len(set(config["langs"])) != len(config["langs"]):
        raise ValueError("config 'langs' has duplicates")
    threads = config["threads"]
    for key in ("one", "all_cores"):
        if not isinstance(threads.get(key), int) or threads[key] < 1:
            raise ValueError(f"config threads.{key} must be a positive "
                             "integer")
    inp = config["inputs"]
    for key in ("cells_root", "compare_dir", "tools_gate_dir",
                "timing_dir", "ablations_compare_dir"):
        if not isinstance(inp.get(key), str) or not inp[key]:
            raise ValueError(f"config inputs.{key} must name a directory "
                             "of the repository")
    if not isinstance(inp.get("system_cells", {}), dict):
        raise ValueError("config inputs.system_cells must map a system id "
                         "to its cells directory")
    if inp.get("secondary_root") is not None and \
            (not isinstance(inp["secondary_root"], str) or
             not inp["secondary_root"]):
        raise ValueError("config inputs.secondary_root must name "
                         "run_secondary.py's output directory")
    # -- the SaT rows: exactly one accuracy reference (first) and exactly
    #    one speed reference (the throughput the speed-ups divide by)
    sat_rows = config["sat_rows"]
    if not sat_rows:
        raise ValueError("config 'sat_rows' is empty")
    for i, row in enumerate(sat_rows):
        _require(row, ("system", "label"), f"config sat_rows[{i}]")
        _timing_id(row, "timing_t1", f"config sat_rows[{i}]")
        _timing_id(row, "timing_t4", f"config sat_rows[{i}]")
        if row.get("role") not in (None, "reference", "speed_reference"):
            raise ValueError(f"config sat_rows[{i}]: unknown role "
                             f"{row.get('role')!r}")
    roles = [row.get("role") for row in sat_rows]
    if roles.count("reference") != 1 or roles[0] != "reference":
        raise ValueError('config sat_rows needs exactly one row with "role": '
                         '"reference" (the accuracy reference, first)')
    if roles.count("speed_reference") != 1:
        raise ValueError('config sat_rows needs exactly one row with '
                         '"role": "speed_reference" (the throughput the '
                         "speed-ups divide by)")
    # -- the student family: one entry per seed with its compare file
    students = config["students"]
    _require(students, ("label", "seeds"), "config 'students'")
    if not students["seeds"]:
        raise ValueError("config students.seeds is empty")
    for i, seed in enumerate(students["seeds"]):
        _require(seed, ("label", "system", "compare"),
                 f"config students.seeds[{i}]")
        _timing_id(seed, "timing_t1", f"config students.seeds[{i}]")
        _timing_id(seed, "timing_t4", f"config students.seeds[{i}]")
    # -- the per-table entries
    unknown = set(config["tables"]) - set(TABLE_NAMES)
    if unknown:
        raise ValueError(f"unknown table name(s) {sorted(unknown)} in "
                         f"config; known: {list(TABLE_NAMES)}")
    for name, validator in TABLE_VALIDATORS.items():
        if name in config["tables"]:
            validator(config["tables"][name])
    figures = config.get("figures", {})
    if figures is None:
        figures = {}
        config["figures"] = figures
    if not isinstance(figures, dict):
        raise ValueError("config 'figures' must be a mapping")
    for name in figures:
        if name not in FIGURE_NAMES:
            raise ValueError(f"unknown figure name {name!r} in config; "
                             f"known: {list(FIGURE_NAMES)}")


def table_config(config: dict, name: str) -> dict:
    cfg = config["tables"].get(name)
    if cfg is None:
        raise ValueError(f"config has no entry for table {name!r}")
    if not isinstance(cfg, dict):
        raise ValueError(f"config tables.{name} must be a mapping")
    return cfg


def _validate_tools(cfg: dict) -> None:
    _require(cfg, ("gate_files",), "config tables.tools")
    _is_str_list(cfg["gate_files"], "config tables.tools.gate_files")
    if not isinstance(cfg.get("labels", {}), dict):
        raise ValueError("config tables.tools.labels must map tool system "
                         "ids to labels")


def _validate_speed(cfg: dict) -> None:
    _require(cfg, ("systems",), "config tables.speed")
    if not cfg["systems"]:
        raise ValueError("config tables.speed.systems is empty")
    for i, row in enumerate(cfg["systems"]):
        _require(row, ("label",), f"config tables.speed.systems[{i}]")
        if not _timing_id(row, "timing_t1",
                          f"config tables.speed.systems[{i}]"):
            raise ValueError(f"config tables.speed.systems[{i}] needs a "
                             "timing_t1 id")
        _timing_id(row, "timing_t4", f"config tables.speed.systems[{i}]")
        _timing_id(row, "latency", f"config tables.speed.systems[{i}]")
    for i, row in enumerate(cfg.get("tools") or []):
        _require(row, ("label",), f"config tables.speed.tools[{i}]")
        if not _timing_id(row, "timing_t1",
                          f"config tables.speed.tools[{i}]"):
            raise ValueError(f"config tables.speed.tools[{i}] needs a "
                             "timing_t1 id")


def _validate_secondary(cfg: dict) -> None:
    for task in ("sepp", "tweets", "pairs"):
        if cfg.get(task) is None:
            continue
        if task == "pairs":
            continue          # langs default to the config's language list
        _require(cfg[task], ("langs",),
                 f"config tables.secondary.{task}")
        _is_str_list(cfg[task]["langs"],
                     f"config tables.secondary.{task}.langs")


def _validate_ablations(cfg: dict) -> None:
    _require(cfg, ("reference", "rows"), "config tables.ablations")
    _require(cfg["reference"], ("label", "compare"),
             "config tables.ablations.reference")
    if not cfg["rows"]:
        raise ValueError("config tables.ablations.rows is empty")
    for i, row in enumerate(cfg["rows"]):
        _require(row, ("label", "compare"),
                 f"config tables.ablations.rows[{i}]")
        # compare_reference: an optional pairwise comparison of the same
        # ablated student against a reference student (the D41 rows); its
        # difference with CI replaces the row's macro difference
        cr = row.get("compare_reference")
        if cr is not None and (not isinstance(cr, str) or not cr):
            raise ValueError(
                f"config tables.ablations.rows[{i}].compare_reference must "
                "be a non-empty compare file name or absent")
    for key in ("split", "corrupted_variant"):
        if key in cfg and (not isinstance(cfg[key], str) or not cfg[key]):
            raise ValueError(f"config tables.ablations.{key} must be a "
                             "non-empty string or absent")


def _validate_repro(cfg: dict) -> None:
    _require(cfg, ("mosesne", "sacrene", "model"), "config tables.repro")
    for key in ("mosesne", "sacrene"):
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f"config tables.repro.{key} must be a "
                             "non-empty path of a committed compare file")
    if not isinstance(cfg["model"], str) or not cfg["model"]:
        raise ValueError("config tables.repro.model must be a non-empty "
                         "model name")


TABLE_VALIDATORS = {
    "main": lambda cfg: None,        # its systems come from the shared
    "tools": _validate_tools,        # sat_rows / students blocks
    "speed": _validate_speed,
    "perlang": lambda cfg: None,     # sat_rows / students blocks
    "secondary": _validate_secondary,
    "ablations": _validate_ablations,
    "repro": _validate_repro,
    "systems": lambda cfg: _validate_systems(cfg),
    "seeds": lambda cfg: _validate_seeds(cfg),
    "frontier_single": lambda cfg: _validate_frontier("frontier_single")(cfg),
    "frontier_pair": lambda cfg: _validate_frontier("frontier_pair")(cfg),
    "specialists": lambda cfg: _validate_specialists(cfg),
}

FIGURE_NAMES = ("speed_accuracy", "pareto", "pareto_pair")


def _sha(obj) -> str:
    return hashlib.sha256(obj).hexdigest()


# ----------------------------------------------------------------- input tree


def timing_path(timing_dir: Path, timing_id: str) -> Path | None:
    """The timing record of a timing id (the full file stem, e.g.
    bytestudent__p2-hash-t3l-s0__fp32__t1), or None when it does not exist.

    A timing id with a glob character is resolved against the directory
    and must match exactly one file (a sweep writes many batches under one
    id family; the tables must never silently pick one of several)."""
    name = f"{timing_id}.json"
    if any(ch in timing_id for ch in "*?["):
        matches = sorted(timing_dir.glob(name))
        if not matches:
            return None
        if len(matches) > 1:
            raise ValueError(
                f"timing id {timing_id!r} matches {len(matches)} files in "
                f"{timing_dir} ({', '.join(m.name for m in matches[:4])}...)"
                "; the config must name exactly one")
        return matches[0]
    path = timing_dir / name
    return path if path.is_file() else None


class Inputs:
    """The resolved result files the tables read, plus the log of every
    file read (for the generated tables' input comments).

    repro_table=True hands the builder an Inputs whose compare_dir is the
    repository root itself (its config entry names repo-relative compare
    files), with the split's config kept for the header."""

    def __init__(self, config: dict, root: Path, *, repro_table: bool = False):
        self.config = config
        self.root = root
        inp = config["inputs"]
        self.cells_default = root / inp["cells_root"]
        self.system_cells = {sid: root / rel
                            for sid, rel in (inp.get("system_cells")
                                             or {}).items()}
        self.compare_dir = root if repro_table else root / inp["compare_dir"]
        self.ablations_compare_dir = root / inp["ablations_compare_dir"]
        self.tools_gate_dir = root / inp["tools_gate_dir"]
        self.timing_dir = root / inp["timing_dir"]
        self.secondary_root = (root / inp["secondary_root"]
                                if inp.get("secondary_root") else None)
        self.log: list[tuple[str, str]] = []   # (name, sha256), deduplicated

    # -- naming and logging ----------------------------------------------
    def _name(self, path: Path) -> str:
        """How an input file is named in the generated tables' header:
        repo-relative (the real result files)."""
        try:
            return path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return str(path)

    def _read_json(self, path: Path):
        raw = path.read_bytes()
        name = self._name(path)
        entry = (name, _sha(raw))
        if entry not in self.log:
            self.log.append(entry)
        return json.loads(raw)

    # -- readers ---------------------------------------------------------
    def cells_root_for(self, system_id: str) -> Path:
        return self.system_cells.get(system_id, self.cells_default)

    def cell_path(self, system_id: str, lang: str, dataset: str,
                  variant: str) -> Path:
        return (self.cells_root_for(system_id) / system_id / lang
                / f"{dataset}__{variant}.json")

    def cell(self, system_id: str, lang: str, dataset: str,
             variant: str) -> dict | None:
        """One per-cell JSON as run_eval.py writes it; None when the system
        was not evaluated on the cell (a tool's unsupported language)."""
        path = self.cell_path(system_id, lang, dataset, variant)
        if not path.is_file():
            return None
        doc = self._read_json(path)
        self._check(doc, "system_id", system_id, path)
        return doc

    def coverage(self, system_id: str) -> dict:
        """A tool's coverage JSON (run_eval.py's tool record)."""
        path = (self.cells_root_for(system_id)
                / f"{system_id.replace(':', '_')}.coverage.json")
        if not path.is_file():
            raise ValueError(f"coverage file not found: {self._name(path)} "
                            f"(the config names tool {system_id!r}; every "
                            "tool needs its run_eval.py coverage record)")
        doc = self._read_json(path)
        self._check(doc, "system_id", system_id, path)
        return doc

    def compare(self, name: str) -> dict:
        path = self.compare_dir / name
        if not path.is_file():
            raise ValueError(f"compare file not found: {self._name(path)} "
                             f"(config names {name!r})")
        return self._read_json(path)

    def compare_ablations(self, name: str) -> dict:
        """An ablations compare file (the D18/D40 runs live in their own
        directory, results/phase1/g1, not the seed compares' directory)."""
        path = self.ablations_compare_dir / name
        if not path.is_file():
            raise ValueError(f"ablations compare file not found: "
                             f"{self._name(path)} (config names {name!r})")
        return self._read_json(path)

    def tools_gate(self, name: str) -> dict:
        path = self.tools_gate_dir / name
        if not path.is_file():
            raise ValueError(f"tools-gate file not found: "
                             f"{self._name(path)} (config names {name!r})")
        return self._read_json(path)

    def timing(self, timing_id: str) -> dict:
        path = timing_path(self.timing_dir, timing_id)
        if path is None:
            raise ValueError(f"timing record not found for id {timing_id!r} "
                              f"in {self.timing_dir} (the config names a "
                              "timing id whose file does not exist)")
        return self._read_json(path)

    def timing_optional(self, timing_id: str | None) -> dict | None:
        """A timing record whose absence is printed as an em dash, never an
        error (a thread count the speed protocol has not measured yet)."""
        if not timing_id:
            return None
        path = timing_path(self.timing_dir, timing_id)
        return self._read_json(path) if path is not None else None

    def secondary_path(self, system_id: str, task: str, lang: str,
                       dataset: str, variant: str) -> Path:
        """A secondary cell as run_secondary.py writes it: task-prefixed
        (sepp: <root>/<sys>/sepp/<lang>/<split>.json)."""
        if self.secondary_root is None:
            raise ValueError("config inputs.secondary_root is not set; the "
                             "secondary table needs run_secondary.py's "
                             "output root")
        base = self.secondary_root / system_id / task / lang
        if task == "sepp":
            return base / f"{variant}.json"
        return base / f"{dataset}__{variant}.json"

    def secondary_cell(self, system_id: str, task: str, lang: str,
                       dataset: str, variant: str) -> dict | None:
        path = self.secondary_path(system_id, task, lang, dataset, variant)
        if not path.is_file():
            return None
        doc = self._read_json(path)
        self._check(doc, "system_id", system_id, path)
        if doc.get("task") != task:
            raise ValueError(f"{self._name(path)}: task is "
                             f"{doc.get('task')!r}, expected {task!r}")
        return doc

    def contamination_cell(self, tool: str, lang: str) -> dict | None:
        """The tool's cell record of a language that carries its
        contamination note (the note is per (tool, language); the first
        existing cell of the language is read -- a tool may have been
        evaluated on opus100 only, like Thai)."""
        for dataset in self.config["datasets"]:
            for variant in (CLEAN, self.config["corrupted_variant"]):
                doc = self.cell(tool, lang, dataset, variant)
                if doc is not None:
                    return doc
        return None

    @staticmethod
    def _check(doc: dict, key: str, expected: str, path: Path) -> None:
        if doc.get(key) != expected:
            raise ValueError(
                f"{path}: {key} is {doc.get(key)!r}, expected {expected!r} "
                "(the config names a different system than the tree holds)")


def resolve_inputs(config: dict, root: Path) -> Inputs:
    """Validate the config and resolve its input roots against root."""
    validate_config(config)
    return Inputs(config, root)


def read_cells(inputs: Inputs, system_id: str, langs, datasets,
               variants) -> dict:
    """{(lang, dataset, variant): cell doc} for the system, every file read
    logged; missing files are simply absent (tools are not scored on
    languages they do not support)."""
    cells = {}
    for lang in langs:
        for ds in datasets:
            for v in variants:
                doc = inputs.cell(system_id, lang, ds, v)
                if doc is not None:
                    cells[(lang, ds, v)] = doc
    return cells


def _aggregate(cells: dict, langs, datasets, variant) -> float | None:
    """SaT's aggregation: per-language mean over the datasets present, macro
    over the languages with at least one cell (sateval.per_language_score /
    macro_average, as scripts/final_eval/compare.py applies it)."""
    per_lang = []
    for lang in langs:
        vals = [cells[(lang, ds, variant)]["f1"]
                for ds in datasets if (lang, ds, variant) in cells]
        if vals:
            per_lang.append(sum(vals) / len(vals))
    if not per_lang:
        return None
    return sum(per_lang) / len(per_lang)


def macro_f1(inputs: Inputs, system_id: str, langs, datasets,
             variants) -> dict:
    """{variant: macro F1 fraction or None} of a system over its cells."""
    cells = read_cells(inputs, system_id, langs, datasets, variants)
    return {v: _aggregate(cells, langs, datasets, v) for v in variants}


def _number(doc: dict, field: str, where: str) -> float:
    """A required numeric field, with a precise error message."""
    value = doc.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: field {field!r} is {value!r}, expected a "
                         "number")
    return float(value)


def _optional_number(doc: dict, field: str) -> float | None:
    """A numeric field a record may lack (None -> an em dash)."""
    value = doc.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timing record: field {field!r} is {value!r}, "
                         "expected a number")
    return float(value)


# ------------------------------------------------------------------- tables


_HOME_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.@-]+")


def _header(table: str, inputs: Inputs, extra: list[str] | None = None) -> str:
    """The comment header every table file starts with: generator, table
    name, split and control file, and every input file with its sha256."""
    split = inputs.config["split"]
    lines = ["% " + "=" * 75,
             "% GENERATED FILE -- DO NOT EDIT BY HAND.",
             f"% Table {table!r} generated by scripts/paper/make_tables.py "
             f"on the {split} split from the inputs named in "
             f"{CONFIG_OF_SPLIT[split]}.",
             f"% Regenerate with: python scripts/paper/make_tables.py "
             f"--config {CONFIG_OF_SPLIT[split]}"]
    if extra:
        lines += [f"% {e}" for e in extra]
    if inputs.log:
        lines.append("% Inputs (name, sha256):")
        # system ids carry absolute export paths; the user's home directory
        # is written as <home> so the LaTeX source stays anonymous
        # (release check B, check_anonymity.py home_path)
        lines += [f"%   {_HOME_RE.sub('<home>', str(name))}  sha256={sha}"
                  for name, sha in inputs.log]
    lines.append("% " + "=" * 75)
    return "\n".join(lines)


def _no_space_langs(config: dict) -> list:
    """The no-space languages of the config that are in its language list
    (zh ja th km my; the preview's 20 languages hold three of them)."""
    langs = set(config["langs"])
    return [l for l in config["no_space_langs"] if l in langs]


def compare_lang_count(cmp_doc: dict, name: str, *, allow_partial: bool) -> int:
    """The number of compared languages of a compare JSON: n_compared_langs
    (compared_langs), NEVER len(langs) -- 'langs' is the REQUESTED list.
    A partial comparison (partial: true, written when compare.py needed
    --allow-partial) is an error naming the file unless the config entry
    for it sets allow_partial: true."""
    n = cmp_doc.get("n_compared_langs")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(
            f"{name}: the compare JSON has no integer n_compared_langs "
            "(expected the output of scripts/final_eval/compare.py, which "
            "records the languages actually compared; the requested list "
            "'langs' is never a language count)")
    if cmp_doc.get("partial") and not allow_partial:
        raise ValueError(
            f"{name}: partial comparison -- only {n} of the "
            f"{len(cmp_doc.get('langs') or [])} requested languages have "
            "cells for both systems (compare.py was run with "
            "--allow-partial); refusing to build a table from it (set "
            "allow_partial: true for this entry to show the compared "
            "languages with a dagger)")
    return n


def _variant_doc(cmp_doc: dict, variant: str, name: str) -> dict:
    variants = cmp_doc.get("variants") or {}
    if variant not in variants:
        raise ValueError(
            f"{name}: the compare JSON holds no variant {variant!r} (its "
            f"variants are {sorted(variants)}); the config names "
            f"{variant!r} as the corrupted build of this split")
    return variants[variant]


def _cps(doc: dict, where: str) -> float:
    """chars_per_s_median of a throughput record; latency records carry
    None and are refused."""
    value = doc.get("chars_per_s_median")
    if value is None:
        raise ValueError(f"{where}: no chars_per_s_median (is this a "
                         "latency record? throughput ids only)")
    return _number(doc, "chars_per_s_median", where)


# -- main table ------------------------------------------------------------


def _sat_reference(config: dict) -> dict:
    return config["sat_rows"][0]


def _speed_reference(config: dict) -> dict:
    for row in config["sat_rows"]:
        if row.get("role") == "speed_reference":
            return row
    raise ValueError("config sat_rows: no speed_reference row")


def _seed_compare(inputs: Inputs, config: dict, seed: dict) -> dict:
    """The seed's paired-bootstrap compare against the SaT reference, with
    its identity, split and language count checked against the config."""
    cmp_doc = inputs.compare(seed["compare"])
    where = seed["compare"]
    if cmp_doc.get("a") != seed["system"]:
        raise ValueError(f"{where}: compares {cmp_doc.get('a')!r}, config "
                         f"names the student {seed['system']!r}")
    if cmp_doc.get("b") != _sat_reference(config)["system"]:
        raise ValueError(f"{where}: compares {cmp_doc.get('b')!r} as the "
                         "reference, config names "
                         f"{_sat_reference(config)['system']!r}")
    if cmp_doc.get("split") != config["split"]:
        raise ValueError(f"{where}: split is {cmp_doc.get('split')!r}, the "
                         f"config builds the {config['split']!r} tables")
    compare_lang_count(cmp_doc, where,
                       allow_partial=bool(seed.get("allow_partial")))
    return cmp_doc


def _throughput(inputs: Inputs, entry: dict, timing_key: str,
                cps_ref: float | None) -> tuple[float | None, float | None]:
    """(chars_per_s, speed-up over the reference) of one row from the
    timing record its timing_key names; a missing record is (None, None),
    never a number."""
    doc = inputs.timing_optional(entry.get(timing_key))
    if doc is None:
        return None, None
    where = f"the timing of {entry.get('label') or entry.get('system')!r}"
    cps = _cps(doc, where)
    if cps_ref is None:
        return cps, None
    return cps, cps / cps_ref


def _cell(value: float | None, fmt) -> str:
    return fmt(value) if value is not None else MISSING


def build_main(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Main table (full width): the SaT frontier rows, then one row per
    student seed and a mean (sd) row.  Clean and corrupted macro F1 of the
    SaT reference come from the compare JSON (the paired basis of the
    difference), the other SaT rows' from their cells; the no-space column
    is the clean macro over the no-space languages present; the
    difference columns are copied from the compare JSONs (never
    recomputed); the throughput columns and the speed-up over the
    speed_reference come from the timing JSONs, an em dash when missing."""
    langs = config["langs"]
    datasets = config["datasets"]
    corrupted = config["corrupted_variant"]
    no_space = _no_space_langs(config)
    threads_one = config["threads"]["one"]
    threads_all = config["threads"]["all_cores"]
    seeds = config["students"]["seeds"]
    stu_label = config["students"]["label"]

    # -- the speed reference's throughput (the speed-up denominator)
    spd = _speed_reference(config)
    spd1 = inputs.timing_optional(spd.get("timing_t1"))
    spd4 = inputs.timing_optional(spd.get("timing_t4"))
    cps_ref = {threads_one: _cps(spd1, "the speed reference") if spd1
               else None,
               threads_all: _cps(spd4, "the speed reference") if spd4
               else None}

    # -- the student seeds: compare JSON, no-space macro, timing
    seed_rows = []
    n_langs = None
    ref_macro: dict[str, float] = {}
    partial_note = None            # (compared, requested) of the first
    #                                 partial (allowed) seed comparison
    for seed in seeds:
        cmp_doc = _seed_compare(inputs, config, seed)
        n = cmp_doc["n_compared_langs"]
        if cmp_doc.get("partial") and partial_note is None:
            partial_note = (n, len(cmp_doc.get("langs") or []))
        if n_langs is None:
            n_langs = n
        elif n != n_langs:
            raise ValueError(
                f"{seed['compare']}: compares {n} languages, but an earlier "
                f"seed compares {n_langs}; the caption states one "
                "compared-language count for the whole table")
        clean = _variant_doc(cmp_doc, CLEAN, seed["compare"])
        corr = _variant_doc(cmp_doc, corrupted, seed["compare"])
        # every seed's compare must see the SAME SaT reference macro (the
        # reference cells are shared; a differing basis would make the
        # table's reference row inconsistent with the differences)
        for variant, res in ((CLEAN, clean), (corrupted, corr)):
            if variant in ref_macro and \
                    ref_macro[variant] != res["macro_b"]:
                raise ValueError(
                    f"{seed['compare']}: the SaT reference's {variant} "
                    f"macro is {res['macro_b']!r}, an earlier seed's "
                    f"compare says {ref_macro[variant]!r}; the seeds were "
                    "not compared against the same reference cells")
            ref_macro[variant] = _number(res, "macro_b", seed["compare"])
        cells = read_cells(inputs, seed["system"], no_space, datasets,
                           (CLEAN,))
        seed_rows.append({
            "label": seed["label"],
            "partial": bool(cmp_doc.get("partial")),
            "clean": _number(clean, "macro_a", seed["compare"]),
            "corrupted": _number(corr, "macro_a", seed["compare"]),
            "no_space": _aggregate(cells, no_space, datasets, CLEAN),
            "d_clean": tuple(_number(clean, k, seed["compare"])
                             for k in ("point", "ci_low", "ci_high")),
            "d_corrupted": tuple(_number(corr, k, seed["compare"])
                                 for k in ("point", "ci_low", "ci_high")),
            "cps1": _throughput(inputs, seed, "timing_t1",
                                cps_ref[threads_one]),
            "cps4": _throughput(inputs, seed, "timing_t4",
                                cps_ref[threads_all]),
        })
    ref = _sat_reference(config)

    # -- the SaT rows
    sat_lines = []
    for row in config["sat_rows"]:
        system = row["system"]
        cells = read_cells(inputs, system, langs, datasets,
                           (CLEAN, corrupted))
        f1c = _aggregate(cells, langs, datasets, CLEAN)
        f1x = _aggregate(cells, langs, datasets, corrupted)
        if row.get("role") == "reference":
            f1c, f1x = ref_macro[CLEAN], ref_macro[corrupted]
        if f1c is None or f1x is None:
            raise ValueError(
                f"system {system!r} has no {CLEAN}/{corrupted} cells under "
                f"{inputs._name(inputs.cells_root_for(system))}; the "
                "config names it as a main-table row on this split (remove "
                "the row or point its cells root at the split's results)")
        ns = _aggregate(cells, no_space, datasets, CLEAN)
        cps1, sp1 = _throughput(inputs, row, "timing_t1",
                                cps_ref[threads_one])
        cps4, sp4 = _throughput(inputs, row, "timing_t4",
                                 cps_ref[threads_all])
        sat_lines.append(
            "\\multicolumn{2}{l}{" + tex_escape(row["label"]) + "} & "
            f"{fmt_f1(f1c)} & {fmt_f1(f1x)} & {_cell(ns, fmt_f1)} & "
            f"{MISSING} & {MISSING} & {_cell(cps1, fmt_chars)} & "
            f"{_cell(sp1, fmt_speedup)} & {_cell(cps4, fmt_chars)} & "
            f"{_cell(sp4, fmt_speedup)} \\\\")

    # -- the student rows and the mean (sd) row
    stu_lines = []
    n_seeds = len(seed_rows)
    for i, r in enumerate(seed_rows):
        lead = (f"\\multirow{{{n_seeds + 2}}}{{*}}"
                f"{{{tex_escape(stu_label)}}}" if i == 0 else "")
        # a partial (allowed) comparison marks its seed row with a dagger
        marker = "$^{\\dagger}$" if r["partial"] else ""
        stu_lines.append(
            f"{lead} & {tex_escape(r['label'])}{marker} & "
            f"{fmt_f1(r['clean'])} & "
            f"{fmt_f1(r['corrupted'])} & {_cell(r['no_space'], fmt_f1)} & "
            f"{fmt_diff_ci_main(*r['d_clean'])} & "
            f"{fmt_diff_ci_main(*r['d_corrupted'])} & "
            f"{_cell(r['cps1'][0], fmt_chars)} & "
            f"{_cell(r['cps1'][1], fmt_speedup)} & "
            f"{_cell(r['cps4'][0], fmt_chars)} & "
            f"{_cell(r['cps4'][1], fmt_speedup)} \\\\")
    # the mean row: accuracy columns as mean (sd) over the seeds, the
    # difference columns as the mean of the seeds' point differences (no
    # CI: the per-seed CIs are in the seed rows), the throughput columns
    # as the mean over the timed seeds
    # (mean and sd on two rows: a "mean (sd)" cell would widen three
    # columns of a table that must fit \textwidth)
    mean_acc, sd_acc = [], []
    for field in ("clean", "corrupted", "no_space"):
        vals = [r[field] for r in seed_rows if r[field] is not None]
        mean_acc.append(fmt_f1(_mean(vals)) if vals else MISSING)
        sd_acc.append(fmt_f1(_sd(vals)) if vals else MISSING)
    mean_d = [fmt_diff(_mean([r[field][0] for r in seed_rows]))
              for field in ("d_clean", "d_corrupted")]
    mean_thr = []
    for field in ("cps1", "cps4"):
        cps_vals = [r[field][0] for r in seed_rows
                    if r[field][0] is not None]
        sp_vals = [r[field][1] for r in seed_rows
                   if r[field][1] is not None]
        mean_thr.append(fmt_chars(_mean(cps_vals)) if cps_vals else MISSING)
        mean_thr.append(fmt_speedup(_mean(sp_vals)) if sp_vals else MISSING)
    stu_lines.append(
        f" & \\emph{{mean}} & {mean_acc[0]} & {mean_acc[1]} & "
        f"{mean_acc[2]} & {mean_d[0]} & {mean_d[1]} & {mean_thr[0]} & "
        f"{mean_thr[1]} & {mean_thr[2]} & {mean_thr[3]} \\\\")
    stu_lines.append(
        f" & \\emph{{sd}} & {sd_acc[0]} & {sd_acc[1]} & {sd_acc[2]} "
        f"& & & & & & \\\\")

    ns_note = ", ".join(no_space) if no_space else "none"
    if partial_note is not None:
        # an allowed partial comparison: the compared subset is stated in
        # the caption and the seed rows carry a dagger (compare_lang_count)
        n_cmp, n_req = partial_note
        count_phrase = f"over a {fmt_int(n_cmp)}-language subset"
        partial_text = (" $\\dagger$: a partial comparison (compare.py "
                        f"--allow-partial): only {fmt_int(n_cmp)} of the "
                        f"{fmt_int(n_req)} requested languages have cells "
                        "for both systems.")
    else:
        count_phrase = f"over {fmt_int(n_langs)} languages"
        partial_text = ""
    body = "\n".join([
        _header("main", inputs),
        "\\begin{table*}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llrrrrrrrrr}",
        "\\toprule",
        " & & & & & \\multicolumn{2}{c}{$\\Delta$ student $-$ SaT [95\\% CI]} & "
        "\\multicolumn{2}{c}{1\\,thread} & "
        f"\\multicolumn{{2}}{{c}}{{{threads_all}\\,threads}} \\\\",
        "\\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}",
        "System & Seed & Clean & Corr. & No-sp. & Clean & Corr. & chars/s & "
        "$\\times$ & chars/s & $\\times$ \\\\",
        "\\midrule",
        "\n".join(sat_lines),
        "\\midrule",
        "\n".join(stu_lines),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        # short caption (page budget, 10 Dec); the full definitions are in
        # the setup section and the appendix
        "\\caption{Macro F1 on the " + config["split"] + " split "
        f"{count_phrase}, {CLEAN} and corrupted"
        + (f" ({corrupted})" if corrupted != "corrupted" else "")
        + "; No-sp.: "
        f"clean, languages without spaces ({ns_note}). $\\Delta$: seed "
        f"minus {tex_escape(ref['label'])}, 95\\% CI of a paired block "
        "bootstrap; mean and sd over the seeds. Throughput: end-to-end "
        f"characters per second (median); $\\times$: speed-up over "
        f"{tex_escape(spd['label'])} at the same thread count, for the "
        "timed seed (the other seeds share its architecture and size; the "
        "mean row's throughput is the timed seed's); --: not applicable "
        "or not timed." + partial_text + "}",
        "\\label{tab:main}",
        "\\end{table*}",
        "",
    ])
    return body


# -- tools table ------------------------------------------------------------


def _gate_rows(inputs: Inputs, config: dict) -> list[dict]:
    """The tools-gate rows per gate file, keyed by tool; every gate file
    (one per student seed) must cover the same tools without error rows."""
    cfg = table_config(config, "tools")
    per_file = []
    for name in cfg["gate_files"]:
        doc = inputs.tools_gate(name)
        rows = doc.get("rows")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{name}: no rows in the tools-gate file "
                             "(expected the output of "
                             "scripts/final_eval/tools_gate.py)")
        for row in rows:
            if "error" in row:
                raise ValueError(
                    f"{name}: the tools gate holds an error row for "
                    f"{row.get('tool')!r}: {str(row.get('error'))[:200]}")
        per_file.append({row["tool"]: row for row in rows})
    base = per_file[0]
    for name, rows in zip(cfg["gate_files"][1:], per_file[1:]):
        if set(rows) != set(base):
            raise ValueError(
                f"{name}: covers the tools "
                f"{sorted(set(rows) ^ set(base))} differently than "
                f"{cfg['gate_files'][0]}; every gate file must compare "
                "the same tools")
    return per_file


def build_tools(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Tools table (main text, full width): one row per tool of the
    tools-gate files, sorted by the tool's clean macro F1; the tool's F1s
    and the student-minus-tool differences with their CIs from the first
    gate file (the first seed), the Seeds column counting the seeds whose
    clean CI lower bound exceeds zero, and a dagger for tools whose models
    were trained on the eval treebanks (the cell JSONs' contamination
    field)."""
    corrupted = config["corrupted_variant"]
    gate_rows = _gate_rows(inputs, config)
    base = gate_rows[0]
    n_seeds = len(gate_rows)
    labels = cfg.get("labels", {})
    rows = []
    for tool, row in base.items():
        if CLEAN not in row or corrupted not in row:
            raise ValueError(
                f"the tools-gate row of {tool!r} has no {CLEAN} or "
                f"{corrupted} entry (gate run with different variants "
                "than the config names?)")
        langs = row.get("langs") or []
        if not langs:
            raise ValueError(f"the tools-gate row of {tool!r} lists no "
                             "compared languages")
        where = f"the gate row of {tool}"
        # the contamination marker: the tool's cell records (the note is
        # per (tool, language); the first existing cell of the language
        # carries it)
        contaminated = False
        for lang in langs:
            doc = inputs.contamination_cell(tool, lang)
            if doc is not None and CONTAMINATION_MARKER in \
                    doc.get("contamination", ""):
                contaminated = True
                break
        seeds_clear = sum(
            1 for rows_ in gate_rows
            if _number(rows_[tool][CLEAN], "ci_low", where) > 0.0)
        c, x = row[CLEAN], row[corrupted]
        rows.append({
            "tool": tool,
            "label": labels.get(tool, tool),
            "n_langs": row.get("n_langs", len(langs)),
            "clean": _number(c, "macro_b", where),
            "corrupted": _number(x, "macro_b", where),
            "d_clean": tuple(_number(c, k, where)
                             for k in ("point", "ci_low", "ci_high")),
            "d_corrupted": tuple(_number(x, k, where)
                                 for k in ("point", "ci_low", "ci_high")),
            "seeds_clear": seeds_clear, "contaminated": contaminated,
        })
    rows.sort(key=lambda r: r["clean"], reverse=True)
    n_langs_cfg = len(config["langs"])
    first_seed = config["students"]["seeds"][0]["label"]
    body_rows = []
    any_contaminated = False
    for r in rows:
        marker = "$^\\dagger$" if r["contaminated"] else ""
        any_contaminated = any_contaminated or r["contaminated"]
        body_rows.append(
            f"{tex_escape(r['label'])}{marker} & {fmt_int(r['n_langs'])} & "
            f"{fmt_f1(r['clean'])} & {fmt_diff_ci(*r['d_clean'])} & "
            f"{fmt_f1(r['corrupted'])} & {fmt_diff_ci(*r['d_corrupted'])} & "
            f"{r['seeds_clear']}/{n_seeds} \\\\")
    lines = [
        _header("tools", inputs),
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Clean} & \\multicolumn{2}{c}{Corrupted} & "
        " \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
        "Tool & Langs & F1 & $\\Delta$ student $-$ tool [95\\% CI] & F1 & "
        "$\\Delta$ [95\\% CI] & Seeds \\\\",
        "\\midrule",
        "\n".join(body_rows),
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Macro F1 (points; per-language mean over the corpora "
        f"present, macro over languages) of every common tool on the "
        f"{config['split']} split, over the languages of the "
        f"{fmt_int(n_langs_cfg)}-language benchmark each tool supports "
        "(Langs; a tool is never scored as zero on a language it does not "
        f"support), on the {CLEAN} and the {corrupted} (corrupted) "
        "variant. $\\Delta$ is the student minus the tool ("
        f"{tex_escape(first_seed)}) with its 95\\% confidence interval "
        "from a paired bootstrap over blocks of ten sentences, copied "
        "from the tools-gate comparison files. Seeds counts the seeds "
        f"whose clean confidence lower bound exceeds zero (of "
        f"{fmt_int(n_seeds)}). Rows are sorted by the tool's clean macro "
        "F1."
        + (" $\\dagger$: the tool's models were trained on the eval "
           "treebanks (the contamination field of its cell records, "
           "results/baselines/AUDIT.md); its scores are not comparable."
           if any_contaminated else "")
        + "}",
        "\\label{tab:tools}",
        "\\end{table*}",
        "",
    ]
    return "\n".join(lines)


# -- speed table ------------------------------------------------------------


def build_speed(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Speed table (appendix, full width): per system the 1- and 4-thread
    throughput with the min--max range, the per-script rates, latency on a
    100- and a 1,000-character prefix, peak RSS, model size, load time and
    the batch size -- all from the timing JSONs; a dash for a field a
    record lacks.  The tools (1 thread) form a second, compact block when
    the config names them."""
    threads_one = config["threads"]["one"]
    threads_all = config["threads"]["all_cores"]
    script_order = config.get("script_order", ["Latin", "Cyrillic",
                                               "Devanagari", "Hangul",
                                               "CJK"])
    systems = []
    for row in cfg["systems"]:
        label = row["label"]
        # a row may name its own (repo-relative) timing directory: a system
        # timed in a later session than the config's timing directory
        tdir = row.get("timing_dir")
        t1 = _timing_in(inputs, tdir, row.get("timing_t1"))
        t4 = _timing_in(inputs, tdir, row.get("timing_t4"))
        lat = _timing_in(inputs, tdir, row.get("latency"))
        if t1 is None and t4 is None:
            raise ValueError(
                f"config tables.speed.systems: {label!r} names no timing "
                "record at either thread count (the column would be all "
                "dashes); remove it or fix its timing ids")
        systems.append((label, t1, t4, lat))

    def cells(getter) -> str:
        out = []
        for label, t1, t4, lat in systems:
            value = getter(t1, t4, lat)
            out.append(value if value is not None else MISSING)
        return " & ".join(out)

    def med1(t1, t4, lat):
        return fmt_chars(_cps(t1, "the speed table")) if t1 is not None \
            else None

    def med4(t1, t4, lat):
        return fmt_chars(_cps(t4, "the speed table")) if t4 is not None \
            else None

    def _range(doc):
        lo = _optional_number(doc, "chars_per_s_min")
        hi = _optional_number(doc, "chars_per_s_max")
        if lo is None or hi is None:
            return None
        return f"{fmt_chars(lo)}--{fmt_chars(hi)}"

    def rng1(t1, t4, lat):
        return _range(t1) if t1 is not None else None

    def rng4(t1, t4, lat):
        return _range(t4) if t4 is not None else None

    def script_rate(script):
        def get(t1, t4, lat):
            if t1 is None:
                return None
            value = (t1.get("per_script_chars_per_s") or {}).get(script)
            return fmt_chars(value) if value is not None else None
        return get

    def lat_ms(key):
        def get(t1, t4, lat):
            value = ((lat or {}).get("latency_ms") or {}).get(key)
            return fmt_ms(value) if value is not None else None
        return get

    def rss(t1, t4, lat):
        value = _optional_number(t1, "peak_rss_kb") if t1 else None
        return fmt_rss_mb(value) if value is not None else None

    def size(t1, t4, lat):
        if t1 is None:
            return None
        value = model_size_mb(t1)
        return fmt_mb(value) if value is not None else None

    def load(t1, t4, lat):
        if t1 is None:
            return None
        value = (t1.get("model_info") or {}).get("load_s")
        return fmt_seconds(value) if value is not None else None

    def batch(t1, t4, lat):
        doc = t1 if t1 is not None else t4
        if doc is None:
            return None
        value = doc.get("batch")
        return fmt_int(value) if value is not None else None

    script_names = [sc for sc in script_order
                    if any(sc in (t1 or {}).get("per_script_chars_per_s", {})
                           for _l, t1, _t4, _lat in systems)]
    rows = [
        (f"chars/s ({threads_one} thread)", cells(med1)),
        (f"min--max ({threads_one} thread)", cells(rng1)),
        (f"chars/s ({threads_all} threads)", cells(med4)),
        (f"min--max ({threads_all} threads)", cells(rng4)),
    ]
    rows += [(f"{sc} (chars/s)", cells(script_rate(sc)))
             for sc in script_names]
    rows += [
        ("Latency 100 chars (ms)", cells(lat_ms("prefix100"))),
        ("Latency 1{,}000 chars (ms)", cells(lat_ms("prefix1000"))),
        ("Peak RSS (MB)", cells(rss)),
        ("Model size (MB)", cells(size)),
        ("Load time (s)", cells(load)),
        ("Batch", cells(batch)),
    ]
    head = " & ".join(tex_escape(label) for label, *_ in systems)

    tool_block = []
    tool_cells = []
    for row in cfg.get("tools") or []:
        doc = inputs.timing_optional(row.get("timing_t1"))
        value = fmt_chars(_cps(doc, f"the timing of tool {row['label']!r}")) \
            if doc else MISSING
        tool_cells.append((row["label"], value))
    if tool_cells:
        # two label/value pairs per row (reading order), keeping the block
        # compact (14 tools -> 7 rows)
        half = (len(tool_cells) + 1) // 2
        lefts = tool_cells[:half]
        rights = tool_cells[half:] + [None] * (len(lefts) - len(tool_cells[half:]))
        tool_block = ["\\smallskip", "\\begin{tabular}{lrlr}"]
        for left, right in zip(lefts, rights):
            right_s = (f"{tex_escape(right[0])} & {right[1]}"
                       if right else "")
            tool_block.append(f"{tex_escape(left[0])} & {left[1]}"
                              f"{'' if not right else ' & ' + right_s} \\\\")
        tool_block += ["\\end{tabular}"]

    body = "\n".join([
        _header("speed", inputs),
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        # adjustbox shrinks the table only when it is wider than the page
        # (10 Dec: the speed table was 21pt too wide)
        "\\begin{adjustbox}{max width=\\textwidth}",
        f"\\begin{{tabular}}{{l{'r' * len(systems)}}}",
        "\\toprule",
        f"Measure & {head} \\\\",
        "\\midrule",
        "\n".join(f"{name} & {vals} \\\\" for name, vals in rows),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
    ] + tool_block + [
        "\\caption{End-to-end speed and cost of every timed configuration "
        "on the clean timing text, on 1 thread and on all "
        f"{threads_all} cores: characters per second (median and range of "
        "the repetitions), the rate per script, latency on a single "
        "string, peak resident memory, size of the model files, load time "
        "and batch size. A dash marks a quantity that was not measured or "
        "does not apply. The lower block gives the characters per second "
        "of the common tools on one thread, each on the text of the "
        "languages it supports." + str(cfg.get("caption_note") or "")
        + "}",
        "\\label{tab:speed}",
        "\\end{table*}",
        "",
    ])
    return body


# -- per-language table (appendix, longtable) -------------------------------


def build_perlang(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Per-language table (appendix, longtable): per language the clean and
    unpunctuated F1 of the SaT reference and the student (per-language
    mean over the corpora, averaged over the seeds), and of every further
    system the entry names under 'extra' (label, systems = its seeds); the
    no-space languages in a separate block at the end."""
    langs = config["langs"]
    datasets = config["datasets"]
    corrupted = config["corrupted_variant"]
    no_space = _no_space_langs(config)
    sat = _sat_reference(config)
    seeds = config["students"]["seeds"]
    sat_label = "SaT"
    groups = [(cfg.get("student_label") or config["students"]["label"],
               [seed["system"] for seed in seeds])]
    for extra in cfg.get("extra") or []:
        _require(extra, ("label", "systems"), "config tables.perlang.extra")
        groups.append((extra["label"],
                       _is_str_list(extra["systems"],
                                    "config tables.perlang.extra.systems")))

    # read every cell BEFORE the header is rendered, so the header's input
    # log is complete
    def value(system_id, lang, variant):
        cells = read_cells(inputs, system_id, [lang], datasets, [variant])
        return _aggregate(cells, [lang], datasets, variant)

    def group_value(systems, lang, variant):
        vals = [value(system, lang, variant) for system in systems]
        vals = [v for v in vals if v is not None]
        return _mean(vals) if vals else None

    def lang_rows(lang_list):
        out = []
        for lang in lang_list:
            cells_ = []
            for variant in (CLEAN, corrupted):
                cells_.append(_cell(value(sat["system"], lang, variant),
                                    fmt_f1))
                cells_ += [_cell(group_value(systems, lang, variant), fmt_f1)
                           for _label, systems in groups]
            out.append(f"{tex_escape(lang)} & " + " & ".join(cells_)
                       + " \\\\")
        return out

    spaced = [l for l in langs if l not in no_space]
    unspaced = [l for l in langs if l in no_space]
    spaced_rows = lang_rows(spaced)
    unspaced_rows = lang_rows(unspaced) if unspaced else []
    per_kind = " & ".join([tex_escape(sat_label)]
                          + [tex_escape(label) for label, _s in groups])
    header = f"Lang & {per_kind} & {per_kind}"
    width = 1 + len(groups)
    ncols = 1 + 2 * width
    n_seeds = len(seeds)
    top = (f" & \\multicolumn{{{width}}}{{c}}{{Clean}} & "
           f"\\multicolumn{{{width}}}{{c}}{{{NOPUNCT_HEAD}}} \\\\")
    rules = (f"\\cmidrule(lr){{2-{1 + width}}} "
             f"\\cmidrule(lr){{{2 + width}-{ncols}}}")
    lines = [
        _header("perlang", inputs),
        f"\\begin{{longtable}}{{l{'r' * (2 * width)}}}",
        "\\caption{F1 per language on the "
        + ("test" if config["split"] == "test" else "development")
        + " sets, averaged over the corpora of the language, on clean text "
        "and without punctuation and casing: the SaT reference ("
        f"{tex_escape(_display(sat))}) and our systems (mean over "
        f"{fmt_int(n_seeds)} seed{'s' if n_seeds != 1 else ''}). Languages "
        "written without spaces form a separate block; a dash marks a "
        "missing cell.\\label{tab:perlang}}",
        "\\\\",
        "\\toprule",
        top,
        rules,
        f"{header} \\\\",
        "\\midrule",
        "\\endfirsthead",
        f"\\multicolumn{{{ncols}}}{{l}}{{\\emph{{(continued)}}}} \\\\",
        "\\toprule",
        top,
        rules,
        f"{header} \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endlastfoot",
    ]
    lines += spaced_rows
    if unspaced_rows:
        lines += ["\\midrule",
                  f"\\multicolumn{{{ncols}}}{{l}}{{\\emph{{Languages without "
                  "spaces}} \\\\"]
        lines += unspaced_rows
    lines += ["\\end{longtable}", ""]
    return "\n".join(lines)


# -- secondary table (appendix) ---------------------------------------------


def build_secondary(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Secondary test sets (appendix, test split): the SEPP-NLG surprise
    test (the official scorer's F1 of the sentence-ending class), the
    tweet files (per-document mean F1; the variants the entry names,
    default the unpunctuated one) and SaT's short-sequence protocol on
    sentence pairs (the mean pair score u, macro-averaged over the
    config's languages) -- the SaT accuracy reference against the student
    (seed mean) and every further system the entry names under 'extra',
    from run_secondary.py's cells."""
    corrupted = config["corrupted_variant"]
    datasets = config["datasets"]
    sat = _sat_reference(config)["system"]
    sat_label = "SaT"
    groups = [(cfg.get("student_label") or "Student",
               [seed["system"] for seed in config["students"]["seeds"]])]
    for extra in cfg.get("extra") or []:
        _require(extra, ("label", "systems"),
                 "config tables.secondary.extra")
        groups.append((extra["label"],
                       _is_str_list(extra["systems"],
                                    "config tables.secondary.extra.systems")))
    if inputs.secondary_root is None:
        raise ValueError("the secondary table needs config "
                         "inputs.secondary_root (run_secondary.py's "
                         "output root)")

    def kind(variant):
        return "clean" if variant == CLEAN else "no punct."

    def sat_doc(task, lang, dataset, variant):
        return inputs.secondary_cell(sat, task, lang, dataset, variant)

    def group_mean(systems, task, lang, dataset, variant, field):
        docs = [inputs.secondary_cell(s, task, lang, dataset, variant)
                for s in systems]
        docs = [d for d in docs if d is not None]
        if not docs:
            return None
        return _mean([_number(d, field, f"the {task} cell of {lang}")
                      for d in docs])

    def row(name, cell, sat_value, values):
        return (f"{name} & {cell} & {_cell(sat_value, fmt_f1)} & "
                + " & ".join(_cell(v, fmt_f1) for v in values) + " \\\\")

    lines_rows = []
    for lang in (cfg.get("sepp") or {}).get("langs", []):
        doc = sat_doc("sepp", lang, "sepp", "surprise_test")
        lines_rows.append(row(
            "SEPP-NLG", tex_escape(lang),
            _number(doc, "official_f1", f"the sepp cell of {lang}")
            if doc else None,
            [group_mean(systems, "sepp", lang, "sepp", "surprise_test",
                        "official_f1") for _l, systems in groups]))
    tweets = cfg.get("tweets") or {}
    tweet_variants = tweets.get("variants") or [corrupted]
    for lang in tweets.get("langs", []):
        for variant in tweet_variants:
            doc = sat_doc("tweets", lang, "short-sequences", variant)
            cell = tex_escape(lang) + (f", {kind(variant)}"
                                       if len(tweet_variants) > 1 else "")
            lines_rows.append(row(
                "Tweets", cell,
                _number(doc, "f1", f"the tweets cell of {lang}")
                if doc else None,
                [group_mean(systems, "tweets", lang, "short-sequences",
                            variant, "f1") for _l, systems in groups]))
    if cfg.get("pairs") is not None:
        for dataset in datasets:
            for variant in (CLEAN, corrupted):
                sat_vals = []
                group_vals = [[] for _g in groups]
                for lang in config["langs"]:
                    doc = sat_doc("pairs", lang, dataset, variant)
                    if doc is not None:
                        sat_vals.append(_number(doc, "u",
                                                f"the pairs cell of {lang}"))
                    for vals, (_l, systems) in zip(group_vals, groups):
                        v = group_mean(systems, "pairs", lang, dataset,
                                       variant, "u")
                        if v is not None:
                            vals.append(v)
                lines_rows.append(row(
                    "Sentence pairs",
                    f"{tex_escape(CORPUS_LABELS.get(dataset, dataset))}, "
                    f"{kind(variant)}",
                    _mean(sat_vals) if sat_vals else None,
                    [_mean(vals) if vals else None for vals in group_vals]))
    n_seeds = len(groups[0][1])
    body = "\n".join([
        _header("secondary", inputs),
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        # shrinks only when wider than the column (10 Dec: 83pt too wide)
        "\\begin{adjustbox}{max width=\\columnwidth}",
        f"\\begin{{tabular}}{{ll{'r' * (1 + len(groups))}}}",
        "\\toprule",
        f"Test set & Cell & {tex_escape(sat_label)} & "
        + " & ".join(tex_escape(label) for label, _s in groups) + " \\\\",
        "\\midrule",
        "\n".join(lines_rows),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\caption{Secondary test sets: the SEPP-NLG 2021 surprise test "
        "(F1 of the sentence-end class by the official scorer), tweets "
        "(mean F1 per tweet) and SaT's protocol for short sequences, in "
        "which every pair of adjacent sentences is segmented on its own "
        "(mean F1 per pair, macro-averaged over the "
        f"{fmt_int(len(config['langs']))} languages). Our systems: mean "
        f"over {fmt_int(n_seeds)} seed{'s' if n_seeds != 1 else ''}; a dash "
        "marks a missing cell.}",
        "\\label{tab:secondary}",
        "\\end{table}",
        "",
    ])
    return body


# -- ablations table ---------------------------------------------------------


def build_ablations(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Ablations table (appendix, dev): one row per compare file in the
    config -- the ablated configuration's clean and corrupted macro F1
    (macro_a of its compare against the SaT accuracy reference) and its
    difference to the reference student: computed from the same files'
    macro_a values when the row names no pairwise file, or copied with its
    95% CI from the row's optional pairwise compare file against a
    reference student when it names one (the D41 rows).  A partial
    comparison needs allow_partial: true (a dagger on the row, explained
    in the caption); a partial row's difference cells are em dashes -- its
    grid is a subset of the reference's, so the macros are not
    comparable.  The ablations are dev comparisons: the table's own
    "split" and "corrupted_variant" (dev, sacrene) override the config's
    when the rest of the paper reports the test split."""
    corrupted = cfg.get("corrupted_variant", config["corrupted_variant"])
    split = cfg.get("split", config["split"])
    ref = cfg["reference"]
    ref_doc = inputs.compare_ablations(ref["compare"])
    ref_clean = _number(_variant_doc(ref_doc, CLEAN, ref["compare"]),
                        "macro_a", ref["compare"])
    ref_corr = _number(_variant_doc(ref_doc, corrupted, ref["compare"]),
                       "macro_a", ref["compare"])
    n_ref = compare_lang_count(ref_doc, ref["compare"], allow_partial=False)
    rows = []
    any_partial = False
    any_pairwise = False
    for row in cfg["rows"]:
        doc = inputs.compare_ablations(row["compare"])
        n = compare_lang_count(doc, row["compare"],
                               allow_partial=bool(row.get("allow_partial")))
        partial = bool(doc.get("partial"))
        if partial:
            any_partial = True
        elif n != n_ref:
            raise ValueError(
                f"{row['compare']}: compares {n} languages, the reference "
                f"{ref['compare']} compares {n_ref}; the ablation rows "
                "must share the reference's compared grid")
        clean = _number(_variant_doc(doc, CLEAN, row["compare"]),
                        "macro_a", row["compare"])
        corr = _number(_variant_doc(doc, corrupted, row["compare"]),
                       "macro_a", row["compare"])
        # -- the difference cells: from the row's pairwise compare file
        #    (a reference student, with its CI) when the row names one,
        #    else the macro difference to the reference student -- but
        #    never across a partial row's smaller grid
        pair_name = row.get("compare_reference")
        if pair_name:
            any_pairwise = True
            pair = inputs.compare_ablations(pair_name)
            if pair.get("a") != doc.get("a"):
                raise ValueError(
                    f"{pair_name}: compares {pair.get('a')!r} as the "
                    f"ablated student, but {row['compare']} compares "
                    f"{doc.get('a')!r}; a row's pairwise file must compare "
                    "the same student as its comparison against SaT")
            n_pair = compare_lang_count(
                pair, pair_name, allow_partial=bool(row.get("allow_partial")))
            if n_pair != n:
                raise ValueError(
                    f"{pair_name}: compares {n_pair} languages, "
                    f"{row['compare']} compares {n}; the row's two files "
                    "must share the compared grid")
            for variant, ours in ((CLEAN, clean), (corrupted, corr)):
                pv = _variant_doc(pair, variant, pair_name)
                pair_a = _number(pv, "macro_a", pair_name)
                if pair_a != ours:
                    raise ValueError(
                        f"{pair_name}: the {variant} macro of the ablated "
                        f"student is {pair_a!r}, but {row['compare']} says "
                        f"{ours!r}; the row's two files must score the "
                        "same cells")
            d_cells = [
                fmt_diff_ci(*(_number(_variant_doc(pair, variant, pair_name),
                                      k, pair_name)
                              for k in ("point", "ci_low", "ci_high")))
                for variant in (CLEAN, corrupted)]
        elif partial:
            d_cells = [MISSING, MISSING]
        else:
            d_cells = [fmt_diff(clean - ref_clean), fmt_diff(corr - ref_corr)]
        rows.append((row["label"], clean, corr, d_cells[0], d_cells[1],
                     partial))
    # 'wide': a full-width table (long row labels); default one column
    env = "table*" if cfg.get("wide") else "table"
    width = "\\textwidth" if cfg.get("wide") else "\\columnwidth"
    out = [
        _header("ablations", inputs),
        f"\\begin{{{env}}}[t]",
        "\\centering",
        "\\small",
        # shrinks only when wider than the column (10 Dec: 52pt too wide)
        f"\\begin{{adjustbox}}{{max width={width}}}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Configuration & Clean & No punct. & $\\Delta$ clean & "
        "$\\Delta$ no punct. \\\\",
        "\\midrule",
        f"\\emph{{{tex_escape(ref['label'])}}} & {fmt_f1(ref_clean)} & "
        f"{fmt_f1(ref_corr)} & {MISSING} & {MISSING} \\\\",
        "\\midrule",
    ]
    for label, clean, corr, dclean, dcorr, partial in rows:
        marker = "$^{\\dagger}$" if partial else ""
        out.append(
            f"{tex_escape(label)}{marker} & {fmt_f1(clean)} & "
            f"{fmt_f1(corr)} & {dclean} & {dcorr} \\\\")
    # a row without a pairwise file prints a plain macro difference
    all_pairwise = all(row.get("compare_reference") for row in cfg["rows"])
    ci_sentence = ("" if all_pairwise or not any_pairwise else
                   " A difference without an interval is a difference of "
                   "macro F1 to the first row.")
    if not any_pairwise:
        ci_sentence = (" The differences are differences of macro F1 to "
                       "the first row, without confidence intervals.")
    out += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\caption{Ablations on the " + ("development" if split == "dev"
                                        else split) + " sets of "
        + fmt_int(n_ref)
        + " languages: macro F1 of each configuration on clean text and "
        "without punctuation and casing, and its paired difference to the "
        "configuration named in its row, with the 95\\% confidence "
        "interval; negative differences are worse. Each student is scored at the threshold chosen for it "
        "by the rule of \\S\\ref{sec:setup}." + ci_sentence
        + (" A dagger marks a comparison over a subset of the languages."
           if any_partial else "")
        + "}",
        "\\label{tab:ablations}",
        f"\\end{{{env}}}",
        "",
    ]
    return "\n".join(out)


# -- reproduction table (appendix, column) -----------------------------------

REPRO_CORPUS_ORDER = ("ud", "opus100", "ersatz")
# cell datasets are named '<corpus>-corrupted-asr' (compare_released.py);
# within a language the table orders them ud, opus100, ersatz -- NOT
# alphabetically
REPRO_CORPUS_LABELS = {"ud": "UD", "opus100": "OPUS-100", "ersatz": "Ersatz"}


def _repro_corpus(dataset: str) -> tuple[int, str]:
    """(row order, column label) of a cell's dataset name; an unknown
    corpus is an error, never a guess."""
    stem = dataset.split("-", 1)[0]
    if stem not in REPRO_CORPUS_ORDER:
        raise ValueError(
            f"repro table: cell dataset {dataset!r} is not one of the "
            f"known corpora {list(REPRO_CORPUS_ORDER)} (expected dataset "
            "names such as 'ud-corrupted-asr', as compare_released.py "
            "writes them)")
    return REPRO_CORPUS_ORDER.index(stem), REPRO_CORPUS_LABELS[stem]


def _repro_corrupted(doc: dict, model: str, name: str) -> dict:
    """The corrupted variant of the model's entry in a compare file, with
    a precise error when the model or the variant is missing -- never an
    empty table."""
    models = doc.get("models")
    if not isinstance(models, dict) or model not in models:
        held = sorted(models) if isinstance(models, dict) else []
        raise ValueError(
            f"{name}: the compare file holds no model {model!r}"
            + (f" (its models are {held})" if held else ""))
    variants = models[model].get("variants")
    if not isinstance(variants, dict) or "corrupted" not in variants:
        raise ValueError(
            f"{name}: model {model!r} has no corrupted variant (expected "
            "a compare file of the corrupted cells, as "
            "compare_released.py writes it)")
    return variants["corrupted"]


def build_repro(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Reproduction table (appendix, column): every (language, corpus) cell
    of the corrupted-benchmark reproduction with SaT's sat-3l at threshold
    0.025 -- the released F1, the F1 on our two rebuilds of the corrupted
    sets without HTML escaping (the Perl Moses build and the sacremoses
    build) and the sacremoses minus released difference -- plus the final
    language-macro row.  UNLIKE EVERY OTHER TABLE this one never reads the
    config's split-dependent roots: it always reads the two committed
    compare files named in config.tables.repro (generate_tables hands it
    an Inputs rooted at the repository root), so it is identical from
    either control file.  The released F1 of every cell must be identical
    in the two files; the builder asserts it."""
    model = cfg["model"]
    mos = _repro_corrupted(inputs.compare(cfg["mosesne"]), model,
                           cfg["mosesne"])
    sac = _repro_corrupted(inputs.compare(cfg["sacrene"]), model,
                           cfg["sacrene"])
    for where, var in ((cfg["mosesne"], mos), (cfg["sacrene"], sac)):
        _require(var, ("cells", "macro_ours", "macro_released",
                      "macro_delta"), where)
    cells_mos = {(c["lang"], c["dataset"]): c for c in mos["cells"]}
    cells_sac = {(c["lang"], c["dataset"]): c for c in sac["cells"]}
    if set(cells_mos) != set(cells_sac):
        extra = sorted(set(cells_mos) ^ set(cells_sac))
        raise ValueError(
            f"repro table: {cfg['mosesne']} and {cfg['sacrene']} cover "
            "different cells ("
            + ", ".join(f"{l}/{d}" for l, d in extra)
            + "); the table needs the same (language, dataset) grid")
    if mos["macro_released"] != sac["macro_released"]:
        raise ValueError(
            f"repro table: the released macro F1 differs between "
            f"{cfg['mosesne']} ({mos['macro_released']!r}) and "
            f"{cfg['sacrene']} ({sac['macro_released']!r}); the released "
            "results must be identical in both compare files")
    rows = []
    for lang, dataset in sorted(
            cells_sac, key=lambda k: (k[0], _repro_corpus(k[1])[0])):
        m, s = cells_mos[(lang, dataset)], cells_sac[(lang, dataset)]
        if m["released"] != s["released"]:
            raise ValueError(
                f"repro table: cell {lang}/{dataset}: the released F1 "
                f"differs between {cfg['mosesne']} ({m['released']!r}) "
                f"and {cfg['sacrene']} ({s['released']!r}); the released "
                "value of every cell must be identical in both compare "
                "files")
        rows.append(
            f"{tex_escape(lang)} & {_repro_corpus(dataset)[1]} & "
            f"{fmt_f1(s['released'])} & {fmt_f1(m['ours'])} & "
            f"{fmt_f1(s['ours'])} & {fmt_diff(s['delta'])} \\\\")
    body = "\n".join([
        _header("repro", inputs, extra=[
            "Unlike every other table this one does not depend on the",
            "config's split: it always reads the two committed compare",
            "files named in config.tables.repro.",
        ]),
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        # 'Lang' (as the perlang table) and the stacked 'Perl Moses' header
        # keep the six columns within the ACL \\columnwidth (the full
        # headers 'Language' and 'Perl Moses' make the tabular 65 pt too
        # wide); the macro label then spans the Lang and Corpus columns
        "Lang & Corpus & Released & \\shortstack{Perl\\\\Moses} & "
        "sacremoses & $\\Delta$ \\\\",
        "\\midrule",
        "\n".join(rows),
        "\\midrule",
        f"\\multicolumn{{2}}{{l}}{{Macro}} & {fmt_f1(sac['macro_released'])}"
        f" & {fmt_f1(mos['macro_ours'])} & {fmt_f1(sac['macro_ours'])} & "
        f"{fmt_diff(sac['macro_delta'])} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Every cell of the corrupted-benchmark reproduction with "
        f"SaT's {tex_escape(model)} model at threshold 0.025 on the "
        "corrupted variants of the three corpora: the F1 of the authors' "
        "released results and on our two rebuilds of the corrupted sets "
        "(Moses tokenization without HTML escaping, punctuation tokens "
        "removed, detokenization), with the Perl tokenizer, which splits "
        "Devanagari conjuncts and joins Korean words, and with "
        "sacremoses, which the paper uses. "
        "$\\Delta$ is the sacremoses build minus the released "
        "results. The final row is the language macro (per-language mean "
        "over the corpora, macro over the languages) as recorded in the "
        "comparison files.}",
        "\\label{tab:repro}",
        "\\end{table}",
        "",
    ])
    return body


# ===========================================================================
# Tables of the rewritten paper (12 Dec): the two-model system next to the
# single student.  They read the same committed files as the tables above
# (compare JSONs, tools-gate summaries, timing records, threshold sweeps)
# and are named in the final control file only.
# ===========================================================================

# how the corpora and the two kinds of text are named in the typeset tables
CORPUS_LABELS = {"ud": "UD", "opus100": "OPUS-100", "ersatz": "Ersatz"}
NOPUNCT_HEAD = "No punct."


def fmt_f1_sd(mean: float, sd: float) -> str:
    """A seed mean with the seeds' standard deviation in script size."""
    return f"{100.0 * mean:.2f}\\,{{\\scriptsize$\\pm${100.0 * sd:.2f}}}"


def fmt_point(frac: float) -> str:
    """A signed difference of F1 fractions in points, without math-mode
    delimiters (for use inside a larger math group)."""
    return f"{100.0 * frac:+.2f}"


def fmt_range(lo: float, hi: float) -> str:
    """The range of a signed difference over the seeds, one math group."""
    return f"${fmt_point(lo)}$ to ${fmt_point(hi)}$"


def _display(row: dict) -> str:
    """How a SaT row is named in the tables of the rewritten paper (its
    'display' name when the config gives one, else its label)."""
    return row.get("display") or row["label"]


def _repo_json(inputs: Inputs, rel: str, what: str) -> dict:
    """A committed file named repo-relative in the config."""
    path = inputs.root / rel
    if not path.is_file():
        raise ValueError(f"{what} not found: {rel}")
    return inputs._read_json(path)


def _timing_in(inputs: Inputs, timing_dir: str | None,
               timing_id: str | None) -> dict | None:
    """A timing record from the config's timing directory, or from the
    repo-relative directory a row names (a system timed in a later
    session); None when the row names no id or the file is missing."""
    if not timing_id:
        return None
    base = inputs.root / timing_dir if timing_dir else inputs.timing_dir
    path = timing_path(base, timing_id)
    return inputs._read_json(path) if path is not None else None


def model_size_mb(doc: dict | None) -> float | None:
    """The size on disk of the model files a timing record loaded: one
    ONNX file, or the sum over the models of a routed system."""
    if doc is None:
        return None
    info = doc.get("model_info") or {}
    if isinstance(info.get("models"), dict) and info["models"]:
        return sum(float(m["onnx_size_mb"]) for m in info["models"].values())
    value = info.get("onnx_size_mb")
    return float(value) if value is not None else None


def _group_seeds(inputs: Inputs, config: dict, group: dict,
                 where: str) -> list[dict]:
    """The compare files of a system's seeds against the SaT reference,
    each checked for the reference, the split and a full language grid."""
    ref = _sat_reference(config)["system"]
    corrupted = config["corrupted_variant"]
    out = []
    for name in group["seeds"]:
        doc = inputs.compare(name)
        if doc.get("b") != ref:
            raise ValueError(f"{name}: compares against {doc.get('b')!r}, "
                             f"{where} needs the reference {ref!r}")
        if doc.get("split") != config["split"]:
            raise ValueError(f"{name}: split {doc.get('split')!r}, the "
                             f"config builds {config['split']!r}")
        compare_lang_count(doc, name, allow_partial=False)
        out.append({"name": name, "system": doc.get("a"),
                    "clean": _variant_doc(doc, CLEAN, name),
                    "corrupted": _variant_doc(doc, corrupted, name),
                    "n_langs": doc["n_compared_langs"]})
    systems = [s["system"] for s in out]
    if len(set(systems)) != len(systems):
        raise ValueError(f"{where}: two seeds name the same system")
    return out


def _validate_systems(cfg: dict) -> None:
    _require(cfg, ("groups",), "config tables.systems")
    if not cfg["groups"]:
        raise ValueError("config tables.systems.groups is empty")
    for i, g in enumerate(cfg["groups"]):
        where = f"config tables.systems.groups[{i}]"
        _require(g, ("label", "seeds"), where)
        _is_str_list(g["seeds"], f"{where}.seeds")
        _timing_id(g, "timing_t1", where)
        _timing_id(g, "timing_t4", where)


def build_systems(cfg: dict, inputs: Inputs, config: dict) -> str:
    """The paper's main table (full width): the SaT configurations, then
    one row per system of ours with the mean over its seeds.  F1 of the SaT
    reference from the compare files (the paired basis), of the other SaT
    rows from their cells; the difference to the reference is the mean of
    the seeds' paired differences with the lowest and the highest bound of
    the seeds' 95% CIs; throughput and model size from the timing
    records.  A group timed outside the config's timing directory carries
    a dagger."""
    langs = config["langs"]
    datasets = config["datasets"]
    corrupted = config["corrupted_variant"]
    threads_all = config["threads"]["all_cores"]
    ref = _sat_reference(config)
    groups = []
    ref_macro: dict[str, float] = {}
    n_langs = None
    for i, g in enumerate(cfg["groups"]):
        seeds = _group_seeds(inputs, config, g,
                             f"tables.systems.groups[{i}]")
        for s in seeds:
            if n_langs is None:
                n_langs = s["n_langs"]
            elif s["n_langs"] != n_langs:
                raise ValueError(f"{s['name']}: {s['n_langs']} languages, "
                                 f"an earlier file compares {n_langs}")
            for key in ("clean", "corrupted"):
                mb = _number(s[key], "macro_b", s["name"])
                if ref_macro.setdefault(key, mb) != mb:
                    raise ValueError(f"{s['name']}: the reference's {key} "
                                     "macro differs between compare files")
        t1 = _timing_in(inputs, g.get("timing_dir"), g.get("timing_t1"))
        t4 = _timing_in(inputs, g.get("timing_dir"), g.get("timing_t4"))
        groups.append((g, seeds, t1, t4))

    lines = []
    for row in config["sat_rows"]:
        cells = read_cells(inputs, row["system"], langs, datasets,
                           (CLEAN, corrupted))
        f1c = _aggregate(cells, langs, datasets, CLEAN)
        f1x = _aggregate(cells, langs, datasets, corrupted)
        if row.get("role") == "reference":
            f1c, f1x = ref_macro["clean"], ref_macro["corrupted"]
        if f1c is None or f1x is None:
            raise ValueError(f"system {row['system']!r} has no cells")
        t1 = inputs.timing_optional(row.get("timing_t1"))
        t4 = inputs.timing_optional(row.get("timing_t4"))
        lines.append(
            f"{tex_escape(_display(row))} & {fmt_f1(f1c)} & {fmt_f1(f1x)} & "
            f"{MISSING} & {MISSING} & "
            f"{_cell(_cps(t1, row['label']) if t1 else None, fmt_chars)} & "
            f"{_cell(_cps(t4, row['label']) if t4 else None, fmt_chars)} & "
            f"{_cell(model_size_mb(t1), fmt_mb)} \\\\")
    lines.append("\\midrule")
    any_mark = False
    for g, seeds, t1, t4 in groups:
        mark = "$^{\\dagger}$" if g.get("timing_dir") else ""
        any_mark = any_mark or bool(mark)
        cells_ = []
        for key in ("clean", "corrupted"):
            vals = [_number(s[key], "macro_a", s["name"]) for s in seeds]
            cells_.append(fmt_f1_sd(_mean(vals), _sd(vals)))
        for key in ("clean", "corrupted"):
            pts = [_number(s[key], "point", s["name"]) for s in seeds]
            lo = min(_number(s[key], "ci_low", s["name"]) for s in seeds)
            hi = max(_number(s[key], "ci_high", s["name"]) for s in seeds)
            cells_.append(fmt_diff_ci_main(_mean(pts), lo, hi))
        where = f"the timing of {g['label']!r}"
        lines.append(
            f"{tex_escape(g['label'])} & " + " & ".join(cells_) + " & "
            f"{_cell(_cps(t1, where) if t1 else None, fmt_chars)}{mark} & "
            f"{_cell(_cps(t4, where) if t4 else None, fmt_chars)}{mark} & "
            f"{_cell(model_size_mb(t1), fmt_mb)} \\\\")
    n_seeds = len(groups[0][1])
    return "\n".join([
        _header("systems", inputs),
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Macro F1} & "
        "\\multicolumn{2}{c}{$\\Delta$ to " + tex_escape(_display(ref))
        + "} & \\multicolumn{2}{c}{Characters per second} & \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        f"System & Clean & {NOPUNCT_HEAD} & Clean & {NOPUNCT_HEAD} & "
        f"1 thread & {threads_all} threads & MB \\\\",
        "\\midrule",
        "\n".join(lines),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\caption{Test results over " + fmt_int(n_langs) + " languages, on "
        "clean text and with punctuation and casing removed. Our systems: "
        "mean $\\pm$ standard deviation over " + fmt_int(n_seeds)
        + " seeds; $\\Delta$: mean paired difference to "
        + tex_escape(_display(ref)) + ", with the lowest and the highest "
        "bound of the seeds' 95\\% confidence intervals. Speed: end to end "
        "on one laptop CPU, released seed; MB: size of the model files."
        + (" $\\dagger$: timed in a later session (\\S\\ref{sec:setup})."
           if any_mark else "") + "}",
        "\\label{tab:systems}",
        "\\end{table*}",
        "",
    ])


def _validate_seeds(cfg: dict) -> None:
    _require(cfg, ("groups",), "config tables.seeds")
    for i, g in enumerate(cfg["groups"]):
        where = f"config tables.seeds.groups[{i}]"
        _require(g, ("label", "seeds"), where)
        _is_str_list(g["seeds"], f"{where}.seeds")
        if g.get("versus") is not None:
            _is_str_list(g["versus"], f"{where}.versus")
            if len(g["versus"]) != len(g["seeds"]):
                raise ValueError(f"{where}: versus needs one file per seed")


def build_seeds(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Per-seed results (appendix, full width): each seed of each system
    with its paired difference to the SaT reference and, where the group
    names 'versus' files, to another system of ours, each with its 95% CI
    copied from the compare file."""
    corrupted = config["corrupted_variant"]
    ref = _sat_reference(config)
    lines = []
    versus_label = None
    for i, g in enumerate(cfg["groups"]):
        seeds = _group_seeds(inputs, config, g, f"tables.seeds.groups[{i}]")
        versus = g.get("versus")
        if versus:
            versus_label = g.get("versus_label", versus_label)
        if lines:
            lines.append("\\midrule")
        for k, s in enumerate(seeds):
            lead = (f"\\multirow{{{len(seeds)}}}{{*}}"
                    f"{{{tex_escape(g['label'])}}}" if k == 0 else "")
            cells_ = [fmt_f1(_number(s[key], "macro_a", s["name"]))
                      for key in ("clean", "corrupted")]
            cells_ += [fmt_diff_ci_main(*(_number(s[key], f, s["name"])
                                          for f in ("point", "ci_low",
                                                    "ci_high")))
                       for key in ("clean", "corrupted")]
            if versus:
                doc = inputs.compare(versus[k])
                if doc.get("a") != s["system"]:
                    raise ValueError(
                        f"{versus[k]}: compares {doc.get('a')!r}, the row "
                        f"is {s['system']!r}")
                compare_lang_count(doc, versus[k], allow_partial=False)
                for vname in (CLEAN, corrupted):
                    v = _variant_doc(doc, vname, versus[k])
                    cells_.append(fmt_diff_ci_main(
                        *(_number(v, f, versus[k])
                          for f in ("point", "ci_low", "ci_high"))))
            else:
                cells_ += [MISSING, MISSING]
            lines.append(f"{lead} & {k} & " + " & ".join(cells_) + " \\\\")
    vs_head = tex_escape(versus_label or "other")
    return "\n".join([
        _header("seeds", inputs),
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{adjustbox}{max width=\\textwidth}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Macro F1} & \\multicolumn{2}{c}{$\\Delta$ "
        "to " + tex_escape(_display(ref)) + "} & \\multicolumn{2}{c}{$\\Delta$ "
        "to " + vs_head + "} \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
        f"System & Seed & Clean & {NOPUNCT_HEAD} & Clean & {NOPUNCT_HEAD} & "
        f"Clean & {NOPUNCT_HEAD} \\\\",
        "\\midrule",
        "\n".join(lines),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\caption{Test results of every seed: macro F1 and the paired "
        "difference to " + tex_escape(_display(ref)) + " and, for the "
        "same seed, to " + vs_head + ", each with its 95\\% confidence "
        "interval.}",
        "\\label{tab:seeds}",
        "\\end{table*}",
        "",
    ])


def _validate_frontier(name: str):
    def validate(cfg: dict) -> None:
        where = f"config tables.{name}"
        _require(cfg, ("subject", "gate_files", "sat", "tools_from_figure",
                       "timing_t1", "label"), where)
        _is_str_list(cfg["gate_files"], f"{where}.gate_files")
        for i, row in enumerate(cfg["sat"]):
            _require(row, ("label", "system", "compare", "timing_t1"),
                     f"{where}.sat[{i}]")
            _is_str_list(row["compare"], f"{where}.sat[{i}].compare")
            if len(row["compare"]) != len(cfg["gate_files"]):
                raise ValueError(f"{where}.sat[{i}]: one compare file per "
                                 "seed (as many as gate_files)")
    return validate


def _nearest_zero(points: list, lows: list, highs: list) -> str:
    """The bound of the seeds' CIs that lies nearest zero: the lowest lower
    bound when every interval is above zero, the highest upper bound when
    every interval is below, and 'incl. 0' when some interval contains
    zero."""
    if all(lo > 0 for lo in lows):
        return f"${fmt_point(min(lows))}$"
    if all(hi < 0 for hi in highs):
        return f"${fmt_point(max(highs))}$"
    return "incl.\\ 0"


def frontier_rows(cfg: dict, inputs: Inputs, config: dict) -> tuple:
    """The compared systems of a frontier table: every tool of the gate
    files and every SaT configuration the entry names, each with its
    throughput at one thread and, per kind of text, its own F1 and the
    seeds' paired differences (subject minus system) with their CI
    bounds.  Returns (rows, the subject's chars/s, the seed count)."""
    corrupted = config["corrupted_variant"]
    gates = []
    for gname in cfg["gate_files"]:
        doc = inputs.tools_gate(gname)
        rows = doc.get("rows") or []
        for row in rows:
            if "error" in row:
                raise ValueError(f"{gname}: error row for {row.get('tool')!r}")
        gates.append({"student": doc.get("student"),
                      "rows": {r["tool"]: r for r in rows}})
    subjects = [g["student"] for g in gates]
    fig = (config.get("figures") or {}).get(cfg["tools_from_figure"])
    if not fig or not fig.get("tools"):
        raise ValueError(f"config figures.{cfg['tools_from_figure']} names "
                         "no tools (the frontier table takes its tool list, "
                         "labels and timing ids from it)")
    sub_t = _timing_in(inputs, cfg.get("timing_dir"), cfg["timing_t1"])
    if sub_t is None:
        raise ValueError(f"no timing record {cfg['timing_t1']!r} for the "
                         "subject of the frontier table")
    sub_cps = _cps(sub_t, "the subject's timing")
    out = []
    # 'tools' (optional): the tools of the figure's list to compare with
    # (default: all of them)
    wanted = cfg.get("tools")
    for trow in fig["tools"]:
        sid = trow["system"]
        if wanted is not None and sid not in wanted:
            continue
        per_seed = []
        for g, gname in zip(gates, cfg["gate_files"]):
            if sid not in g["rows"]:
                raise ValueError(f"{gname}: no row for {sid!r}")
            per_seed.append(g["rows"][sid])
        timing = inputs.timing_optional(trow.get("timing_t1"))
        if timing is None:
            raise ValueError(f"no timing record for {trow.get('label')!r}")
        base = per_seed[0]
        contaminated = False
        for lang in base.get("langs") or []:
            doc = inputs.contamination_cell(sid, lang)
            if doc is not None and CONTAMINATION_MARKER in \
                    doc.get("contamination", ""):
                contaminated = True
                break
        rec = {"label": trow.get("label") or sid, "system": sid,
               "kind": "tool", "contaminated": contaminated,
               "n_langs": int(base.get("n_langs")
                              or len(base.get("langs") or [])),
               "chars_per_s": _cps(timing, f"the timing of {sid}")}
        for key, vname in (("clean", CLEAN), ("corrupted", corrupted)):
            blocks = [r[vname] for r in per_seed]
            where = f"the gate rows of {sid}"
            rec[key] = {
                "f1": _number(blocks[0], "macro_b", where),
                "points": [_number(b, "point", where) for b in blocks],
                "lows": [_number(b, "ci_low", where) for b in blocks],
                "highs": [_number(b, "ci_high", where) for b in blocks]}
        out.append(rec)
    for row in cfg["sat"]:
        docs = []
        for name, subject in zip(row["compare"], subjects):
            doc = inputs.compare(name)
            if doc.get("a") != subject or doc.get("b") != row["system"]:
                raise ValueError(
                    f"{name}: compares {doc.get('a')!r} with "
                    f"{doc.get('b')!r}, the table needs {subject!r} vs "
                    f"{row['system']!r}")
            compare_lang_count(doc, name, allow_partial=False)
            docs.append(doc)
        timing = inputs.timing_optional(row["timing_t1"])
        if timing is None:
            raise ValueError(f"no timing record for {row['label']!r}")
        rec = {"label": row["label"], "system": row["system"], "kind": "sat",
               "contaminated": False,
               "n_langs": int(docs[0]["n_compared_langs"]),
               "chars_per_s": _cps(timing, f"the timing of {row['label']}")}
        for key, vname in (("clean", CLEAN), ("corrupted", corrupted)):
            blocks = [_variant_doc(d, vname, n)
                      for d, n in zip(docs, row["compare"])]
            where = f"the compare files of {row['label']}"
            rec[key] = {
                "f1": _number(blocks[0], "macro_b", where),
                "points": [_number(b, "point", where) for b in blocks],
                "lows": [_number(b, "ci_low", where) for b in blocks],
                "highs": [_number(b, "ci_high", where) for b in blocks]}
        out.append(rec)
    out.sort(key=lambda r: r["chars_per_s"], reverse=True)
    return out, sub_cps, len(gates)


def build_frontier(name: str):
    def build(cfg: dict, inputs: Inputs, config: dict) -> str:
        """A frontier table (appendix, full width): every measured system
        against one of ours on the languages that system supports, sorted
        by speed, with a rule where our system's own speed falls."""
        rows, sub_cps, n_seeds = frontier_rows(cfg, inputs, config)
        subject = cfg["subject"]
        lines = []
        placed = False
        any_dagger = False
        for r in rows:
            if not placed and r["chars_per_s"] < sub_cps:
                lines += ["\\midrule",
                          f"\\emph{{{tex_escape(subject)}}} & & "
                          f"{fmt_chars(sub_cps)} & & & & & & \\\\",
                          "\\midrule"]
                placed = True
            mark = "$^\\dagger$" if r["contaminated"] else ""
            any_dagger = any_dagger or r["contaminated"]
            cells_ = []
            for key in ("clean", "corrupted"):
                b = r[key]
                cells_ += [fmt_f1(b["f1"]),
                           fmt_range(min(b["points"]), max(b["points"])),
                           _nearest_zero(b["points"], b["lows"], b["highs"])]
            lines.append(
                f"{tex_escape(r['label'])}{mark} & {fmt_int(r['n_langs'])} & "
                f"{fmt_chars(r['chars_per_s'])} & " + " & ".join(cells_)
                + " \\\\")
        if not placed:
            lines += ["\\midrule",
                      f"\\emph{{{tex_escape(subject)}}} & & "
                      f"{fmt_chars(sub_cps)} & & & & & & \\\\"]
        return "\n".join([
            _header(name, inputs),
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{adjustbox}{max width=\\textwidth}",
            "\\begin{tabular}{lrrrrrrrr}",
            "\\toprule",
            " & & & \\multicolumn{3}{c}{Clean} & \\multicolumn{3}{c}{"
            + NOPUNCT_HEAD + "} \\\\",
            "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
            "System & Lang. & chars/s & F1 & $\\Delta$ & CI & F1 & $\\Delta$ "
            "& CI \\\\",
            "\\midrule",
            "\n".join(lines),
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{adjustbox}",
            "\\caption{Every measured system against " + tex_escape(subject)
            + " on the test sets of the languages that system supports "
            "(Lang.), sorted by speed on one thread; the rule marks the "
            "speed of " + tex_escape(subject) + ". F1: the system's own "
            "macro F1. $\\Delta$: ours minus the system's, the range of "
            "the paired differences over the " + fmt_int(n_seeds)
            + " seeds. CI: the bound of the seeds' 95\\% confidence "
            "intervals nearest zero, or `incl.\\ 0' if an interval contains "
            "zero."
            + (" $\\dagger$: trained on earlier releases of test treebanks "
               "(Appendix~\\ref{app:baselines})." if any_dagger else "")
            + "}",
            "\\label{" + cfg["label"] + "}",
            "\\end{table*}",
            "",
        ])
    return build


def _validate_specialists(cfg: dict) -> None:
    _require(cfg, ("rows", "variant"), "config tables.specialists")
    for i, row in enumerate(cfg["rows"]):
        _require(row, ("label", "sweep"),
                 f"config tables.specialists.rows[{i}]")


def specialist_row(inputs: Inputs, row: dict, variant: str) -> dict:
    """One row of the specialists table: the development macro F1 of a
    student at the threshold that is best for clean text and at the one
    that is best for unpunctuated text (the sweep file's argmax), and the
    training step of its checkpoint (the export's record)."""
    doc = _repo_json(inputs, row["sweep"], "threshold sweep")
    if doc.get("split") != "dev":
        raise ValueError(f"{row['sweep']}: split {doc.get('split')!r}; the "
                         "specialists table is development data only")
    arg = doc.get("argmax") or {}
    out = {"n_langs": len(doc.get("langs") or [])}
    for key, vname in (("clean", CLEAN), ("corrupted", variant)):
        if vname not in arg:
            raise ValueError(f"{row['sweep']}: no argmax for {vname!r}")
        out[key] = (_number(arg[vname], "macro", row["sweep"]),
                    _number(arg[vname], "threshold", row["sweep"]))
    step = None
    if row.get("export"):
        exp = _repo_json(inputs, row["export"], "student export")
        step = (exp.get("best") or {}).get("step")
    out["step"] = step
    return out


def build_specialists(cfg: dict, inputs: Inputs, config: dict) -> str:
    """Development results behind the second student (appendix, column):
    per training configuration the checkpoint's step and the macro F1 on
    clean and on unpunctuated development text, each at the threshold
    that is best for that kind of text."""
    lines = []
    n_langs = None
    for row in cfg["rows"]:
        if row.get("rule"):
            lines.append("\\midrule")
        r = specialist_row(inputs, row, cfg["variant"])
        if n_langs is None:
            n_langs = r["n_langs"]
        elif r["n_langs"] != n_langs:
            raise ValueError(f"{row['sweep']}: {r['n_langs']} languages, an "
                             f"earlier sweep covers {n_langs}")
        lines.append(
            f"{tex_escape(row['label'])} & "
            f"{_cell(r['step'], fmt_int)} & {fmt_f1(r['clean'][0])} & "
            f"{fmt_f1(r['corrupted'][0])} \\\\")
    return "\n".join([
        _header("specialists", inputs),
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{adjustbox}{max width=\\columnwidth}",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        f"Training views & Step & Clean & {NOPUNCT_HEAD} \\\\",
        "\\midrule",
        "\n".join(lines),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{adjustbox}",
        "\\caption{Development macro F1 over " + fmt_int(n_langs)
        + " languages of students with the same architecture and different "
        "training views, each at the decision threshold that is best for "
        "that kind of text. Step: the training step of the evaluated "
        "checkpoint. One run per row and no confidence intervals.}",
        "\\label{tab:specialists}",
        "\\end{table}",
        "",
    ])


BUILDERS = {
    "main": build_main,
    "tools": build_tools,
    "speed": build_speed,
    "perlang": build_perlang,
    "secondary": build_secondary,
    "ablations": build_ablations,
    "repro": build_repro,
    "systems": build_systems,
    "seeds": build_seeds,
    "frontier_single": build_frontier("frontier_single"),
    "frontier_pair": build_frontier("frontier_pair"),
    "specialists": build_specialists,
}


# ---------------------------------------------------- input enumeration
# --check-inputs: every input file the chosen config's tables and figure
# read, WITHOUT opening the cells or timing records (existence only), so
# it also lists what is missing.  The tools-gate files, the coverage
# JSONs and the seed compare files are read to know which files the
# tables need:
#   required  the paired cells behind the compared numbers (the compare
#             files' compared grids), the compare, tools-gate and
#             coverage files, the secondary cells, and the figure's
#             library-default timing record; a missing required file
#             fails the check,
#   optional  every other timing record the config names (a missing
#             record is printed as an em dash, or the figure omits the
#             point and lists it in its sidecar's 'missing' field).


def _cells_entries(config: dict, root: Path, system_id: str,
                   pairs) -> list[Path]:
    """The cell files of (system, (lang, dataset)) over both variants."""
    inp = config["inputs"]
    base = root / (inp.get("system_cells", {}).get(system_id)
                   or inp["cells_root"])
    return [base / system_id / lang / f"{dataset}__{variant}.json"
            for lang, dataset in pairs
            for variant in (CLEAN, config["corrupted_variant"])]


def _full_pairs(config: dict) -> list[tuple[str, str]]:
    return [(lang, dataset) for lang in config["langs"]
            for dataset in config["datasets"]]


def _paired_pairs(root: Path, config: dict) -> list[tuple[str, str]] | None:
    """The union of every seed's compare-file compared grid (the (lang,
    dataset) cells the paired numbers rest on); None when a compare file
    is unreadable (the caller then requires the full language/dataset
    grid)."""
    inp = config["inputs"]
    pairs: set[tuple[str, str]] = set()
    for seed in config["students"]["seeds"]:
        try:
            doc = json.loads(
                (root / inp["compare_dir"] / seed["compare"])
                .read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        for variant in (CLEAN, config["corrupted_variant"]):
            for pair in ((doc.get("variants") or {}).get(variant) or
                         {}).get("compared_grid") or []:
                pairs.add((pair[0], pair[1]))
    return sorted(pairs) if pairs else None


def collect_input_paths(config: dict,
                        root: Path) -> list[tuple[str, Path, bool]]:
    """Every input file the config names, as (kind, path, required) in a
    stable order; a glob timing id with no match is listed by its
    pattern."""
    validate_config(config)
    langs = config["langs"]
    inp = config["inputs"]
    out: list[tuple[str, Path, bool]] = []

    def add(kind: str, path: Path, required: bool = True):
        out.append((kind, path, required))

    # -- the paired cells of every accuracy system (the compare files'
    #    compared grids; the full grid while a compare file is unreadable)
    pairs = _paired_pairs(root, config) or _full_pairs(config)
    for row in config["sat_rows"]:
        for p in _cells_entries(config, root, row["system"], pairs):
            add("cell", p)
    for seed in config["students"]["seeds"]:
        for p in _cells_entries(config, root, seed["system"], pairs):
            add("cell", p)
    # -- compare files of the seeds and the ablations
    for seed in config["students"]["seeds"]:
        add("compare", root / inp["compare_dir"] / seed["compare"])
    abl = config["tables"].get("ablations") or {}
    entries = ([abl["reference"]] if abl.get("reference") else []) + \
        list(abl.get("rows") or [])
    for entry in entries:
        add("compare", root / inp["ablations_compare_dir"]
            / entry["compare"])
        if entry.get("compare_reference"):
            add("compare", root / inp["ablations_compare_dir"]
                / entry["compare_reference"])
    # -- repro's two committed compare files
    repro = config["tables"].get("repro") or {}
    for key in ("mosesne", "sacrene"):
        if repro.get(key):
            add("compare", root / repro[key])
    # -- tools: gate files, coverage JSONs and one ud__clean cell per
    #    compared language (the contamination marker)
    tools_cfg = config["tables"].get("tools") or {}
    gate_langs: dict[str, list] = {}
    for name in tools_cfg.get("gate_files", []):
        gate = root / inp["tools_gate_dir"] / name
        add("tools_gate", gate)
        try:
            doc = json.loads(gate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for row in doc.get("rows") or []:
            gate_langs[row.get("tool")] = row.get("langs") or []
    # -- secondary cells (run_secondary.py's output root)
    secondary = config["tables"].get("secondary") or {}
    if inp.get("secondary_root") and secondary:
        systems = [_sat_reference(config)["system"]] + \
            [seed["system"] for seed in config["students"]["seeds"]]
        for extra in secondary.get("extra") or []:
            systems += list(extra.get("systems") or [])
        tweet_variants = (secondary.get("tweets") or {}).get("variants") \
            or [config["corrupted_variant"]]
        for system in systems:
            for lang in (secondary.get("sepp") or {}).get("langs", []):
                add("secondary_cell", root / inp["secondary_root"] / system
                    / "sepp" / lang / "surprise_test.json")
            for lang in (secondary.get("tweets") or {}).get("langs", []):
                for variant in tweet_variants:
                    add("secondary_cell",
                        root / inp["secondary_root"] / system / "tweets"
                        / lang / f"short-sequences__{variant}.json")
            if secondary.get("pairs") is not None:
                for lang in langs:
                    for dataset in config["datasets"]:
                        for variant in (CLEAN,
                                        config["corrupted_variant"]):
                            add("secondary_cell",
                                root / inp["secondary_root"] / system
                                / "pairs" / lang
                                / f"{dataset}__{variant}.json")
    # -- timing records of every table and the figure: optional (an em
    #    dash, or an omitted figure point) except the figure's library
    #    default, without which the figure has no vertical line
    timing_dir = root / inp["timing_dir"]

    def add_timing(kind: str, timing_id: str | None, required: bool = False):
        if not timing_id:
            return
        add(kind, timing_path(timing_dir, timing_id)
            or timing_dir / f"{timing_id}.json", required)

    for row in config["sat_rows"]:
        add_timing("timing", row.get("timing_t1"))
        add_timing("timing", row.get("timing_t4"))
    for seed in config["students"]["seeds"]:
        add_timing("timing", seed.get("timing_t1"))
        add_timing("timing", seed.get("timing_t4"))
    speed_cfg = config["tables"].get("speed") or {}
    for row in speed_cfg.get("systems", []):
        if row.get("timing_dir"):
            for key in ("timing_t1", "timing_t4", "latency"):
                if row.get(key):
                    add("timing", root / row["timing_dir"]
                        / f"{row[key]}.json", False)
            continue
        add_timing("timing", row.get("timing_t1"))
        add_timing("timing", row.get("timing_t4"))
        add_timing("timing_latency", row.get("latency"))
    # -- the tables of the two-model system: compare files, gate files,
    #    timing records and threshold sweeps named by their entries
    for tname in ("systems", "seeds"):
        for g in (config["tables"].get(tname) or {}).get("groups", []):
            for name in list(g.get("seeds") or []) + \
                    list(g.get("versus") or []):
                add("compare", root / inp["compare_dir"] / name)
            for key in ("timing_t1", "timing_t4"):
                if g.get(key) and g.get("timing_dir"):
                    add("timing", root / g["timing_dir"] / f"{g[key]}.json",
                        False)
                elif g.get(key):
                    add_timing("timing", g[key])
    for tname in ("frontier_single", "frontier_pair"):
        fcfg = config["tables"].get(tname) or {}
        for name in fcfg.get("gate_files", []):
            add("tools_gate", root / inp["tools_gate_dir"] / name)
        for row in fcfg.get("sat", []):
            for name in row.get("compare") or []:
                add("compare", root / inp["compare_dir"] / name)
            add_timing("timing", row.get("timing_t1"))
        if fcfg.get("timing_t1") and fcfg.get("timing_dir"):
            add("timing", root / fcfg["timing_dir"]
                / f"{fcfg['timing_t1']}.json")
        elif fcfg.get("timing_t1"):
            add_timing("timing", fcfg["timing_t1"], required=True)
    for row in (config["tables"].get("specialists") or {}).get("rows", []):
        add("sweep", root / row["sweep"])
        if row.get("export"):
            add("export", root / row["export"])
    for row in speed_cfg.get("tools") or []:
        add_timing("timing", row.get("timing_t1"))
    pareto = (config.get("figures") or {}).get("pareto") or {}
    for row in pareto.get("sat", []):
        add_timing("timing", row.get("timing_t1"))
        if row.get("compare"):
            add("compare", root / inp["compare_dir"] / row["compare"])
    for row in pareto.get("tools", []):
        add_timing("timing", row.get("timing_t1"))
    if pareto.get("tools_gate"):
        add("tools_gate", root / inp["tools_gate_dir"] / pareto["tools_gate"])
    fig = (config.get("figures") or {}).get("speed_accuracy") or {}
    for row in fig.get("tools", []):
        add_timing("timing", row.get("timing_t1"))
    if fig.get("library_default"):
        add_timing("timing", fig["library_default"].get("timing_t1"),
                   required=True)
    # -- the figure's tool coverage JSONs and cells (its points; the same
    #    paired grid as the other points, so the macros are comparable)
    for row in fig.get("tools", []):
        tool = row.get("system")
        if not tool:
            continue
        add("coverage",
            root / (inp.get("system_cells", {}).get(tool) or
                    inp["cells_root"])
            / f"{tool.replace(':', '_')}.coverage.json")
        for p in _cells_entries(config, root, tool, pairs):
            add("cell", p)
    # -- the tools' coverage JSONs and one contamination cell per language
    #    (the first existing cell of the language, as build_tools reads)
    for tool, tlangs in sorted(gate_langs.items()):
        add("coverage",
            root / (inp.get("system_cells", {}).get(tool) or
                    inp["cells_root"])
            / f"{tool.replace(':', '_')}.coverage.json")
        for lang in tlangs:
            base = root / (inp.get("system_cells", {}).get(tool) or
                           inp["cells_root"]) / tool / lang
            cell = next((base / f"{dataset}__{variant}.json"
                         for dataset in config["datasets"]
                         for variant in (CLEAN,
                                         config["corrupted_variant"])
                         if (base / f"{dataset}__{variant}.json").is_file()),
                        base / f"{config['datasets'][0]}__{CLEAN}.json")
            add("cell", cell)
    # deduplicate, stable order
    seen = set()
    unique = []
    for kind, path, required in out:
        key = (kind, str(path))
        if key in seen:
            continue
        seen.add(key)
        unique.append((kind, path, required))
    return unique


# ------------------------------------------------------------ generation API


def generate_tables(config: dict, root: Path, out_dir: Path) -> list[dict]:
    """Build every configured table, write it to out_dir/<name>.tex and
    return the manifest entries (paths relative to the repo root)."""
    validate_config(config)
    entries = []
    for name in TABLE_NAMES:
        if name not in config["tables"]:
            continue
        if name in REAL_INPUT_TABLES:
            # a table that always reads committed files named by its own
            # config entry, independent of the config's split roots (see
            # build_repro): an Inputs rooted at the repository root
            inputs = Inputs(config, root, repro_table=True)
        else:
            inputs = resolve_inputs(config, root)
        content = BUILDERS[name](config["tables"][name], inputs, config)
        rel = f"paper/tables/{name}.tex"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{name}.tex").write_text(content, encoding="utf-8")
        entries.append({
            "path": rel,
            "table": name,
            "sha256": _sha(content.encode("utf-8")),
        })
    if not entries:
        raise ValueError("config tables: no table configured")
    return entries


def manifest_entries(doc: dict) -> list[dict]:
    """The output entries recorded in the manifest (tables + figures)."""
    outputs = doc.get("outputs", {})
    out = list(outputs.get("tables", []))
    for entry in outputs.get("figures", []):
        out.append(entry)
    return out


def update_manifest(manifest_path: Path, config_path: Path, root: Path,
                    section: str, entries: list[dict]) -> None:
    """Write the generated entries into the manifest's outputs.<section>
    and record which config file they were generated from."""
    doc = load_config(manifest_path) if manifest_path.is_file() else {}
    doc["version"] = 2
    try:
        doc["config_file"] = config_path.resolve().relative_to(
            root.resolve()).as_posix()
    except ValueError:
        doc["config_file"] = str(config_path)
    doc.setdefault("outputs", {})[section] = entries
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, manifest_path)


def check_inputs(config: dict, root: Path) -> int:
    """--check-inputs: list every input file present or missing (the
    optional ones -- every timing record but the figure's library default
    -- are printed as an em dash or an omitted figure point when missing);
    exit 1 if any REQUIRED file is missing."""
    entries = collect_input_paths(config, root)
    n_missing = 0
    n_missing_required = 0
    for kind, path, required in entries:
        present = path.is_file()
        if not present:
            n_missing += 1
            if required:
                n_missing_required += 1
        note = "" if required else ("  (optional: an em dash / an omitted "
                                   "point when missing)")
        print(f"{'present' if present else 'MISSING'}  {kind:14s}  "
              f"{path}{note if not present else ''}")
    print(f"\n{len(entries) - n_missing} of {len(entries)} input files "
          f"present, {n_missing} missing "
          f"({n_missing_required} required).")
    if n_missing_required:
        print("The tables need every required missing file (or a config "
              "that does not name it).")
        return 1
    if n_missing:
        print("Every required input is present; the optional missing "
              "timing records are printed as em dashes (tables) or listed "
              "in the figure sidecar's 'missing' field.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="control file (JSON or YAML) that names, per "
                             "table, the result files and systems")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_JSON,
                        help="the manifest that records the config file "
                             "and the generated files' sha256")
    parser.add_argument("--out-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--check", action="store_true",
                        help="compare the committed tables with a fresh "
                             "regeneration; write nothing")
    parser.add_argument("--check-inputs", action="store_true",
                        help="list every input file present/missing for "
                             "the chosen config; exit 1 if any is missing")
    args = parser.parse_args(argv)

    doc = load_config(args.config)
    config = doc.get("config")
    if config is None:
        raise SystemExit(f"{args.config}: misses the 'config' section")
    if args.check_inputs:
        return check_inputs(config, args.root)
    entries = generate_tables(config, args.root, args.out_dir)

    if args.check:
        bad = 0
        for entry in entries:
            committed = args.root / entry["path"]
            regen = args.out_dir / Path(entry["path"]).name
            if not committed.is_file():
                print(f"FAIL {entry['path']} is missing")
                bad += 1
            elif committed.read_text(encoding="utf-8") != \
                    regen.read_text(encoding="utf-8"):
                print(f"FAIL {entry['path']} does not match a fresh "
                      "regeneration (hand-edited, or an input changed; "
                      "run scripts/paper/make_tables.py and review the "
                      "diff)")
                bad += 1
            else:
                print(f"OK   {entry['path']} matches a fresh regeneration")
        if bad:
            return 1
        print(f"\nAll {len(entries)} generated tables match a fresh "
              "regeneration.")
        return 0

    update_manifest(args.manifest, args.config, args.root, "tables",
                    entries)
    for entry in entries:
        print(f"wrote {entry['path']} (sha256 {entry['sha256'][:12]}...)")
    print(f"updated manifest {args.manifest} (config {args.config.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
