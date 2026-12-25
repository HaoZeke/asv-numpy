"""Measure whole-process baselines for stored Cachegrind revisions.

A baseline is the Cachegrind instruction count of the measurement child
without the benchmark call.
The child imports the benchmark module, builds the benchmark object, and
runs setup.
It does not call the benchmark body.
Run this on the host that stored the results.
Counts from different hosts differ by a few percent.
This script does not invent a baseline for another host.
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "baselines.json"


def _has_value(value: Any) -> bool:
    if isinstance(value, list):
        return any(_has_value(item) for item in value)
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _skip_stored_result(path: Path, results: Path) -> bool:
    if path.name in {"machine.json", "benchmarks.json"}:
        return True
    if path.name.endswith(".body-scope.json"):
        return True
    return "body" in path.relative_to(results).parts


def _stored_names(results: Path, commit: str) -> list[str]:
    names: set[str] = set()
    for path in sorted(results.rglob("*.json")):
        if _skip_stored_result(path, results):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not str(data.get("commit_hash", "")).startswith(commit):
            continue
        for name, row in data.get("results", {}).items():
            if "cachegrind_" in name and _has_value(row[0]):
                names.add(name)
    return sorted(names)


def _lookup(name: str) -> Any:
    sys.path.insert(0, str(ROOT))
    module_name, _, rest = name.partition(".")
    module = __import__(
        f"benchmarks.{module_name}",
        fromlist=[module_name],
    )
    obj: Any = module
    for part in rest.split("."):
        obj = getattr(obj, part)
    return obj


def _literal(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _params(results: Path, commit: str, name: str) -> list[tuple[Any, ...]]:
    for path in sorted(results.rglob("*.json")):
        if _skip_stored_result(path, results):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not str(data.get("commit_hash", "")).startswith(commit):
            continue
        row = data.get("results", {}).get(name)
        if row is None:
            continue
        params = row[1] if len(row) > 1 else []
        if not params:
            return [()]
        axes = [[_literal(item) for item in axis] for axis in params]
        return [tuple(combo) for combo in itertools.product(*axes)]
    return [()]


def count_child(python: str, source: str, work: Path) -> float:
    """Whole-process instruction count of one child."""
    script = work / "baseline_child.py"
    script.write_text(source, encoding="utf-8")
    out = work / "baseline.out"
    env = dict(os.environ)
    env.setdefault("PYTHONHASHSEED", "0")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("PYTHONNOUSERSITE", "1")
    proc = subprocess.run(
        [
            "valgrind",
            "--tool=cachegrind",
            "--cache-sim=yes",
            "--branch-sim=yes",
            f"--cachegrind-out-file={out}",
            python,
            str(script),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-800:])
    text = f"{proc.stderr}\n{proc.stdout}"
    for line in text.splitlines():
        folded = " ".join(line.split()).casefold()
        if "i refs:" not in folded:
            continue
        raw = line.split(":", 1)[1]
        token = raw.replace(",", "").split()[0]
        return float(token)
    raise RuntimeError("Cachegrind reported no instruction count.")


def _stored_machines(results: Path, commit: str) -> set[str]:
    found: set[str] = set()
    for path in sorted(results.rglob("*.json")):
        if _skip_stored_result(path, results):
            continue
        stored = json.loads(path.read_text(encoding="utf-8"))
        if str(stored.get("commit_hash", "")) != commit:
            continue
        machine = str(stored.get("params", {}).get("machine", ""))
        if machine:
            found.add(machine)
    return found


def _stored_commit(results: Path, commit: str) -> str:
    for path in sorted(results.rglob("*.json")):
        if _skip_stored_result(path, results):
            continue
        stored = json.loads(path.read_text(encoding="utf-8"))
        full = str(stored.get("commit_hash", ""))
        if full.startswith(commit):
            return full
    return commit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure Cachegrind baselines.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "asv_outputs" / "results",
    )
    parser.add_argument("--out", type=Path, default=BASELINES)
    parser.add_argument("--benchmark", action="append", default=None)
    args = parser.parse_args(argv)
    machine = str(args.machine).strip()
    if not machine:
        raise SystemExit("A blank machine is refused.")
    sys.path.insert(0, str(ROOT))
    from benchmarks.cachegrind_wrapper import child_source_without_body

    names = args.benchmark or _stored_names(args.results_dir, args.commit)
    if not names:
        raise SystemExit(f"No stored Cachegrind rows for {args.commit}.")
    commit = _stored_commit(args.results_dir, args.commit)
    machines = _stored_machines(args.results_dir, commit)
    if machines != {machine}:
        stored_on = ", ".join(sorted(machines)) or "no machine"
        raise SystemExit(f"Stored results for {commit[:8]} are on {stored_on}.")
    measured: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="asv-numpy-baseline-") as raw:
        work = Path(raw)
        for name in names:
            func = _lookup(name)
            counts = [
                count_child(
                    args.python,
                    child_source_without_body(func, param),
                    work,
                )
                for param in _params(args.results_dir, args.commit, name)
            ]
            measured[name] = counts[0] if len(counts) == 1 else counts
            print(f"{name} {measured[name]}")
    data: dict[str, Any] = {"revisions": {}}
    if args.out.is_file():
        data = json.loads(args.out.read_text(encoding="utf-8"))
    data.setdefault("revisions", {})
    release = subprocess.run(
        [args.python, "-c", "import numpy; print(numpy.__version__)"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    data["revisions"][commit] = {
        "mode": "whole-process",
        "machine": machine,
        "numpy": release,
        "benchmarks": measured,
    }
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
