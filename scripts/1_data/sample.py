#!/usr/bin/env python
"""Streaming sampler: write N characters per language as sharded jsonl.zst.

Reads FineWeb-2 (or FineWeb for English, or HPLT v3 WDS shards) as a
stream - never a bulk download - applies the newline policy, basic
filters (min length, max non-letter fraction), document-level exact
dedup (xxhash), optional decontamination, and writes documents with ids,
source config and revision into sharded jsonl.zst (default 100M chars per
shard). Runs are resumable: state.json + the append-only dedup log make a
re-invocation idempotent (documents already seen are skipped; a torn
trailing shard is restarted).

Needs the corpus environment (envs/corpus: `datasets` for streaming;
.venv cannot hold it next to its huggingface-hub pin).
scripts/1_data/run.sh runs one invocation per language at the pinned
dataset revisions:
  envs/corpus/bin/python scripts/1_data/sample.py --lang ru \
      --out data/corpus/full --chars 200000000 --shard-chars 100000000 \
      --decontam-index data/corpus/decontam --on-contaminated drop \
      --revision af9c13333eb981300149d5ca60a8e9d659b276b9

Budgets default to the tier map (high 200M / mid 100M / low 50M; see
byteseg.research.corpus.TIERS). Without --revision the dataset's current
main revision is used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from byteseg.research import corpus  # noqa: E402

# keep HF caches inside the project data dir unless HF_HOME is set
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "cache" / "hf"))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

FW2_REPO = "HuggingFaceFW/fineweb-2"
FINEWEB_REPO = "HuggingFaceFW/fineweb"
HPLT_MAP_URL = "https://data.hplt-project.org/three/sorted/{code}.map"


def fw2_stream(config: str, revision: str | None):
    """Stream FineWeb-2 documents of one config (train split only; the
    card's tiny test split 'should not be trained on')."""
    from datasets import load_dataset

    ds = load_dataset(
        FW2_REPO, config, split="train", streaming=True, revision=revision
    )
    for row in ds:
        yield {
            "id": row["id"],
            "text": row["text"],
            "url": row.get("url"),
            "dump": row.get("dump"),
        }


def fineweb_stream(config: str, revision: str | None):
    """Stream FineWeb (English) documents - default config sample-10BT, a
    published random subset (30.6 GB, 14.9M rows) that is ample for the
    200M-char English budget."""
    from datasets import load_dataset

    ds = load_dataset(
        FINEWEB_REPO, config, split="train", streaming=True, revision=revision
    )
    for row in ds:
        yield {
            "id": row["id"],
            "text": row["text"],
            "url": row.get("url"),
            "dump": row.get("dump"),
        }


def hplt_stream(code: str, bins: tuple[int, ...]):
    """Stream HPLT v3 WDS-sorted shards of one language, best bins first
    (10 = highest Web-Doc-Scorer bin). Documents keep their newline
    structure, which the newline policy then collapses."""
    import urllib.request

    import zstandard as zstd

    with urllib.request.urlopen(
        HPLT_MAP_URL.format(code=code), timeout=120
    ) as r:
        urls = r.read().decode().strip().splitlines()
    wanted = []
    for url in urls:
        name = url.rsplit("/", 1)[-1]
        try:
            b = int(name.split("_")[0])
        except ValueError:
            continue
        if b in bins:
            wanted.append(url)
    for url in wanted:
        req = urllib.request.Request(
            url, headers={"User-Agent": "byteseg-corpus/0.1"}
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(r) as reader:
                buf = b""
                tail = b""
                while True:
                    chunk = reader.read(1 << 20)
                    if not chunk:
                        break
                    buf = tail + chunk
                    lines = buf.split(b"\n")
                    tail = lines.pop()
                    for line in lines:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        yield {
                            "id": row.get("id"),
                            "text": row.get("text") or "",
                            "url": row.get("u"),
                            "dump": row.get("c"),
                        }
                if tail.strip():
                    row = json.loads(tail)
                    yield {
                        "id": row.get("id"),
                        "text": row.get("text") or "",
                        "url": row.get("u"),
                        "dump": row.get("c"),
                    }


def dataset_revision(repo: str) -> str:
    from huggingface_hub import HfApi

    return HfApi().dataset_info(repo).sha


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--lang", help="a single SaT language code")
    g.add_argument("--langs", help="comma-separated SaT language codes")
    ap.add_argument(
        "--out", required=True, type=Path, help="output directory"
    )
    ap.add_argument(
        "--chars",
        type=int,
        default=None,
        help="chars per language (default: tier budget)",
    )
    ap.add_argument(
        "--source",
        choices=["fw2", "fineweb", "hplt"],
        default=None,
        help="primary source (default: fineweb for en, fw2 otherwise; "
             "hplt selected per-language when --source hplt is passed)",
    )
    ap.add_argument("--hplt-bins", default="10,9,8",
                    help="WDS bins to stream for --source hplt")
    ap.add_argument("--shard-chars", type=int, default=40_000_000,
                    help="max chars per output shard (default 40M; the "
                         "corpus was built with 100M)")
    ap.add_argument("--min-chars", type=int, default=500)
    ap.add_argument("--max-nonletter", type=float, default=0.25)
    ap.add_argument("--decontam-index", type=Path, default=None)
    ap.add_argument("--on-contaminated", choices=["drop", "flag"],
                    default="drop")
    ap.add_argument("--revision", default=None,
                    help="pin a dataset revision (default: current main)")
    ap.add_argument("--skip-docs", type=int, default=0,
                    help="leave out the first N documents that would be "
                         "accepted (default 0: off). Exists only to "
                         "reproduce the cs, de and el samples of the original "
                         "corpus build, whose samplers lost the start of their "
                         "stream after an interrupted first shard (counts in "
                         "scripts/1_data/run.sh); needs --lang")
    args = ap.parse_args()

    langs = [args.lang] if args.lang else args.langs.split(",")
    if args.skip_docs and not args.lang:
        ap.error("--skip-docs needs --lang (one language)")
    for lang in langs:
        if lang not in corpus.SAT_LANGUAGES:
            ap.error(f"unknown SaT language {lang}")
    decontam = None
    if args.decontam_index:
        decontam = corpus.DecontamIndex(args.decontam_index)

    all_stats = {}
    for lang in langs:
        budget = args.chars or corpus.tier_budget(lang)
        out_dir = args.out
        if lang == "en":
            source, config = "fineweb", "sample-10BT"
        elif args.source == "hplt":
            source, config = "hplt", "+".join(corpus.HPLT_CODES[lang])
        else:
            source = args.source or "fw2"
            config = corpus.FW2_CONFIG[lang]
        if source == "fineweb":
            rev = args.revision or dataset_revision(FINEWEB_REPO)
            docs = fineweb_stream(config, args.revision)
        elif source == "hplt":
            rev = "v3.0-manifest"
            docs = hplt_stream(config, tuple(int(b) for b in
                                             args.hplt_bins.split(",")))
        else:
            rev = args.revision or dataset_revision(FW2_REPO)
            docs = fw2_stream(config, args.revision)
        stats = corpus.sample_documents(
            lang=lang,
            docs=docs,
            budget_chars=budget,
            out_dir=out_dir,
            source=source,
            config=config,
            revision=rev,
            min_chars=args.min_chars,
            max_nonletter=args.max_nonletter,
            shard_chars=args.shard_chars,
            decontam_index=decontam,
            on_contaminated=args.on_contaminated,
            skip_docs=args.skip_docs,
        )
        all_stats[lang] = stats
        print(
            f"{lang}: {stats['chars']:,}/{budget:,} chars, "
            f"{stats['n_docs_out']:,} docs "
            f"(seen {stats['seen']:,}, short {stats['skipped_short']:,}, "
            f"junk {stats['skipped_junk']:,}, dup {stats['skipped_dup']:,}, "
            f"contaminated {stats['skipped_contaminated']:,}) "
            f"in {stats['elapsed_s']}s -> {stats.get('last_shard')}"
        )
    run_manifest = args.out / "run_manifest.json"
    manifest = {
        "stats": all_stats,
        "policy": {
            "newline": "paragraph break -> one space (ja/km/my/zh: removed)",
            "min_chars": args.min_chars,
            "max_nonletter": args.max_nonletter,
            "shard_chars": args.shard_chars,
            "hash_backend": corpus.HASH_BACKEND,
            "sources": "FineWeb-2 v2.1.1 (main), FineWeb sample-10BT, HPLT v3.0",
        },
    }
    existing = {}
    if run_manifest.exists():
        try:
            existing = json.loads(run_manifest.read_text()).get("stats", {})
        except Exception:
            existing = {}
    existing.update(all_stats)
    manifest["stats"] = existing
    run_manifest.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {run_manifest}")
    # All outputs are fsynced/closed by now; exit without interpreter
    # finalization: fsspec/aiohttp's HTTP client crashes (PyGILState
    # error during finalization) after streaming, which would return a
    # non-zero exit code from an otherwise successful run.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
