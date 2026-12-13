"""Record the machine facts cited by the paper into results/hardware/timing_machine.json.

Reads lscpu (CPU model, topology, the avx512_vnni flag), /proc/meminfo
(RAM), /etc/os-release + uname (OS), and the installed package versions
(Python, ONNX Runtime, PyTorch, transformers). scripts/6_paper/make_numbers.py
turns these facts into the Hw* macros of paper/numbers.tex; the companion
checker re-reads the committed JSON, so the hardware claims in the paper
always match the committed record.

Run it on the machine that produced the timing records (scripts/5_evaluate/
timing/run.sh does, into its output directory), then regenerate
numbers.tex:

    .venv/bin/python scripts/5_evaluate/timing/record_hardware.py [--out PATH]
    .venv/bin/python scripts/6_paper/make_numbers.py

--out defaults to results/hardware/timing_machine.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = REPO_ROOT / "results" / "hardware" / "timing_machine.json"

PACKAGES = ("onnxruntime", "torch", "transformers")
# keys in the JSON -> paper-facing package names
PACKAGE_KEYS = {"onnxruntime": "onnxruntime", "torch": "pytorch"}


def parse_lscpu(text: str) -> dict:
    """Parse `lscpu` output into the machine facts the paper states."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()

    def get(key: str) -> str:
        if key not in fields:
            raise ValueError(f"lscpu output has no {key!r} line")
        return fields[key]

    def get_int(key: str) -> int:
        return int(get(key).split()[0])

    model = get("Model name")
    sockets = get_int("Socket(s)")
    cores_per_socket = get_int("Core(s) per socket")
    threads_per_core = get_int("Thread(s) per core")
    hardware_threads = get_int("CPU(s)")
    cores = sockets * cores_per_socket
    if cores * threads_per_core != hardware_threads:
        raise ValueError(
            "lscpu topology inconsistent: "
            f"{cores} cores x {threads_per_core} threads != {hardware_threads} CPU(s)"
        )
    flags = set(get("Flags").split())
    return {
        "cpu_model": model,
        "architecture": get("Architecture"),
        "sockets": sockets,
        "cores_per_socket": cores_per_socket,
        "cores": cores,
        "threads_per_core": threads_per_core,
        "hardware_threads": hardware_threads,
        "avx512_vnni": "avx512_vnni" in flags,
    }


def parse_meminfo(text: str) -> int:
    """Return MemTotal from /proc/meminfo content, in KiB."""
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1])
    raise ValueError("/proc/meminfo content has no MemTotal line")


def mem_to_gb(kib: int) -> float:
    """KiB -> decimal GB, one decimal (the nominal 'RAM in GB' figure)."""
    return round(kib * 1024 / 1e9, 1)


def mem_to_gib(kib: int) -> float:
    """KiB -> binary GiB, two decimals."""
    return round(kib * 1024 / 2**30, 2)


def parse_os_release(text: str) -> str:
    """Return PRETTY_NAME from /etc/os-release content."""
    for line in text.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip('"')
    raise ValueError("/etc/os-release content has no PRETTY_NAME line")


def package_version(name: str) -> str:
    """Installed distribution version of a package (its metadata is the fact)."""
    return metadata.version(name)


def build_record(
    cpu: dict,
    mem_total_kib: int,
    os_pretty: str,
    kernel: str,
    python_version: str,
    package_versions: dict[str, str],
    recorded_at: str,
) -> dict:
    """Assemble the machine record from the measured facts."""
    missing = [p for p in PACKAGES if p not in package_versions]
    if missing:
        raise ValueError(f"missing package versions: {missing}")
    return {
        "recorded_at": recorded_at,
        "sources": {
            "cpu": "lscpu",
            "memory": "/proc/meminfo (MemTotal)",
            "os": "/etc/os-release (PRETTY_NAME), uname -r",
            "python": "platform.python_version()",
            "packages": "importlib.metadata.version()",
        },
        **cpu,
        "mem_total_kib": mem_total_kib,
        "ram_gb": mem_to_gb(mem_total_kib),
        "ram_gib": mem_to_gib(mem_total_kib),
        "os": os_pretty,
        "kernel": kernel,
        "python": python_version,
        "packages": {
            PACKAGE_KEYS.get(p, p): package_versions[p] for p in PACKAGES
        },
    }


def record_from_system(out: Path = DEFAULT_OUT) -> dict:
    """Measure this machine and write the JSON record (atomic replace)."""
    lscpu = subprocess.run(
        ["lscpu"], capture_output=True, text=True, check=True
    ).stdout
    meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
    os_release = Path("/etc/os-release").read_text(encoding="utf-8")
    record = build_record(
        cpu=parse_lscpu(lscpu),
        mem_total_kib=parse_meminfo(meminfo),
        os_pretty=parse_os_release(os_release),
        kernel=platform.release(),
        python_version=platform.python_version(),
        package_versions={p: package_version(p) for p in PACKAGES},
        recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    tmp.replace(out)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    record = record_from_system(args.out)
    print(f"wrote {args.out} (recorded_at {record['recorded_at']})")
    for key in (
        "cpu_model",
        "cores",
        "hardware_threads",
        "ram_gb",
        "avx512_vnni",
        "os",
        "kernel",
        "python",
    ):
        print(f"  {key}: {record[key]}")
    for name, version in record["packages"].items():
        print(f"  packages.{name}: {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
