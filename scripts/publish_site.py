"""Publish measured Cachegrind workload counts and install the site UI.

Whole-process rows are published only after a same-machine baseline is
subtracted.
Body-only rows are published as measured.
When neither is available the site still builds, with no Cachegrind series.
Cachegrind profiles are merged when asv-hpc-profiles is installed and a
staging directory holds artifacts.
Otherwise profiles.json is left absent.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "baselines.json"
_SAMPLE_COLUMNS = {
    "stats_ci_99_a",
    "stats_ci_99_b",
    "stats_q_25",
    "stats_q_75",
    "samples",
}
_SKIP_RESULT_NAMES = {"machine.json", "benchmarks.json"}

ANTICS_SNIPPET = (
    '<script defer src="https://antics-api.turtletech.us/antics.js" '
    'data-token="b8ff45cebec74300a73543033d185c9d"></script>'
)


class SiteError(Exception):
    pass


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def _numbers(value: Any) -> list[float]:
    if isinstance(value, list):
        found: list[float] = []
        for item in value:
            found.extend(_numbers(item))
        return found
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return []
    if not math.isfinite(value):
        return []
    return [float(value)]


def load_baselines(path: Path = BASELINES) -> dict[str, Any]:
    """Measured per-revision baselines of the child without the workload."""
    if not path.is_file():
        return {"revisions": {}}
    data = _read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("revisions"), dict):
        raise SiteError(f"{path.name} has no revisions object.")
    return data


def _subtract(value: Any, baseline: Any) -> Any:
    if isinstance(value, list) and isinstance(baseline, list):
        if len(value) != len(baseline):
            raise SiteError("A baseline does not match the stored parameter count.")
        return [_subtract(item, base) for item, base in zip(value, baseline)]
    if isinstance(value, list):
        return [_subtract(item, baseline) for item in value]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if not math.isfinite(value):
        return value
    return float(value) - float(baseline)


def _graph_has_value(data: Any) -> bool:
    if not isinstance(data, list):
        return False
    for point in data:
        if isinstance(point, list) and len(point) >= 2 and _numbers(point[1]):
            return True
    return False


def _result_files(results_dir: Path) -> list[Path]:
    files: list[Path] = []
    if not results_dir.is_dir():
        return files
    for path in sorted(results_dir.rglob("*.json")):
        if path.name in _SKIP_RESULT_NAMES:
            continue
        files.append(path)
    return files


def _numpy_tags() -> dict[str, str]:
    """Map each NumPy tag name without its leading v to its commit."""
    if not (ROOT / "numpy" / ".git").exists():
        return {}
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT / "numpy"),
            "for-each-ref",
            "--format=%(refname:short) %(objectname) %(*objectname)",
            "refs/tags",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    tags: dict[str, str] = {}
    if proc.returncode != 0:
        return tags
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        tag = parts[0]
        commit = parts[2] if len(parts) == 3 else parts[1]
        tags[tag[1:] if tag.startswith("v") else tag] = commit
    return tags


def _same_commit(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    shorter, longer = (left, right) if len(left) < len(right) else (right, left)
    if len(shorter) < 7:
        return False
    if any(char not in "0123456789abcdef" for char in shorter.lower()):
        return False
    return longer.startswith(shorter)


def _body_scopes(results_dir: Path) -> dict[str, set[str]]:
    scopes: dict[str, set[str]] = {}
    if not results_dir.is_dir():
        return scopes
    for path in results_dir.rglob("body-scope-*.txt"):
        release = path.name[len("body-scope-") : -len(".txt")]
        scopes.setdefault(release, set()).update(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return scopes


def _body_only_for(commit: str, scopes: dict[str, set[str]]) -> set[str]:
    tags = _numpy_tags()
    found: set[str] = set()
    for key, names in scopes.items():
        tagged = tags.get(key, "")
        if _same_commit(key, commit) or _same_commit(tagged, commit):
            found |= names
    return found


def stage_results(
    results_dir: Path, staged: Path, baselines: dict[str, Any]
) -> set[str]:
    """Copy results and keep only workload counts.

    A body-only row is kept as measured.
    A whole-process row is kept after its same-machine baseline is subtracted.
    A whole-process row with no baseline is left out.
    Returns the commits that still have a workload count.
    """
    if staged.exists():
        shutil.rmtree(staged)
    shutil.copytree(results_dir, staged)
    scopes = _body_scopes(staged)
    measured: set[str] = set()
    measured_names: set[str] = set()
    omitted = 0
    for path in _result_files(staged):
        data = _read_json(path)
        commit = str(data.get("commit_hash", ""))
        machine = str(data.get("params", {}).get("machine", ""))
        record = baselines["revisions"].get(commit)
        body = _body_only_for(commit, scopes)
        kept_rows: dict[str, Any] = {}
        for name, row in data.get("results", {}).items():
            if "cachegrind_" not in name or not _numbers(row[0]):
                if "cachegrind_" in name:
                    omitted += 1
                continue
            if name in body:
                kept_rows[name] = row
                measured_names.add(name)
                measured.add(commit)
                continue
            if record is None:
                omitted += 1
                continue
            recorded_machine = str(record.get("machine", ""))
            if recorded_machine and machine and recorded_machine != machine:
                raise SiteError(
                    f"The baseline for {commit[:8]} was measured on another machine."
                )
            mode = record.get("mode", "whole-process")
            if mode != "whole-process":
                if mode == "body-only":
                    omitted += 1
                    continue
                raise SiteError(f"Unknown baseline mode {mode} for {commit[:8]}.")
            baseline = record.get("benchmarks", {}).get(
                name, record.get("baseline")
            )
            if baseline is None:
                omitted += 1
                continue
            row[0] = _subtract(row[0], baseline)
            columns = data.get("result_columns", [])
            for index, column in enumerate(columns):
                if index >= len(row) or row[index] is None:
                    continue
                if column in _SAMPLE_COLUMNS:
                    row[index] = _subtract(row[index], baseline)
            if any(item < 0 for item in _numbers(row[0])):
                raise SiteError(f"Baseline exceeds the stored count of {name}.")
            kept_rows[name] = row
            measured_names.add(name)
            measured.add(commit)
        data["results"] = kept_rows
        _write_json(path, data)
    bench_path = staged / "benchmarks.json"
    if bench_path.is_file():
        benches = _read_json(bench_path)
        kept = {
            name: info
            for name, info in benches.items()
            if name == "version" or name in measured_names
        }
        _write_json(bench_path, kept)
    for sidecar in staged.rglob("body-scope-*.txt"):
        sidecar.unlink()
    if omitted:
        print(
            f"Left {omitted} stored rows off the site. "
            "They are not benchmark-body counts."
        )
    return measured


def publish_workload(html_dir: Path, measured: set[str]) -> None:
    """Keep only revisions and benchmarks that have a workload count."""
    index_path = html_dir / "index.json"
    index = _read_json(index_path)
    revision_to_hash = index.get("revision_to_hash", {})
    kept_revs = {
        str(revision)
        for revision, commit in revision_to_hash.items()
        if commit in measured
    }
    if not kept_revs:
        raise SiteError("No measured revision is on the published site.")
    index["revision_to_hash"] = {
        revision: commit
        for revision, commit in revision_to_hash.items()
        if str(revision) in kept_revs
    }
    index["revision_to_date"] = {
        revision: date
        for revision, date in index.get("revision_to_date", {}).items()
        if str(revision) in kept_revs
    }
    index["tags"] = {
        tag: revision
        for tag, revision in index.get("tags", {}).items()
        if str(revision) in kept_revs
    }
    graphs_root = html_dir / "graphs"
    kept_benchmarks: dict[str, Any] = {}
    for name, info in index.get("benchmarks", {}).items():
        graphs = sorted(graphs_root.rglob(f"{name}.json")) if graphs_root.is_dir() else []
        has_data = False
        for graph in graphs:
            data = _read_json(graph)
            if not isinstance(data, list):
                continue
            rewritten = [
                point
                for point in data
                if isinstance(point, list)
                and len(point) >= 2
                and str(point[0]) in kept_revs
            ]
            _write_json(graph, rewritten)
            if _graph_has_value(rewritten):
                has_data = True
        if has_data:
            kept_benchmarks[name] = info
        else:
            for graph in graphs:
                graph.unlink()
    index["benchmarks"] = kept_benchmarks
    _write_json(index_path, index)
    if graphs_root.is_dir():
        for summary in graphs_root.rglob("summary.json"):
            data = _read_json(summary)
            if isinstance(data, list):
                rows = [
                    row
                    for row in data
                    if isinstance(row, dict) and row.get("name") in kept_benchmarks
                ]
                _write_json(summary, rows)


def write_empty_site(html_dir: Path, conf: dict[str, Any]) -> None:
    """Install a tachyon site with no Cachegrind series."""
    resolved = html_dir.resolve()
    if resolved == ROOT.resolve():
        raise SiteError("Refusing to clear the repository root.")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)
    _write_json(
        resolved / "index.json",
        {
            "project": conf.get("project", "numpy"),
            "project_url": conf.get("project_url", "https://numpy.org/"),
            "show_commit_url": conf.get(
                "show_commit_url", "https://github.com/numpy/numpy/commit/"
            ),
            "hash_length": conf.get("hash_length", 8),
            "revision_to_hash": {},
            "revision_to_date": {},
            "params": {},
            "graph_param_list": [],
            "benchmarks": {},
            "machines": [],
            "tags": {},
            "pages": [],
        },
    )


def _publish_measured(
    work: Path, staged: Path, html_dir: Path, conf: dict[str, Any]
) -> None:
    conf = dict(conf)
    conf["results_dir"] = str(staged)
    conf["html_dir"] = str(html_dir.resolve())
    conf["repo"] = str((ROOT / conf.get("repo", "numpy")).resolve())
    conf["benchmark_dir"] = str(
        (ROOT / conf.get("benchmark_dir", "benchmarks")).resolve()
    )
    env_dir = work / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    conf["env_dir"] = str(env_dir)
    staged_conf = work / "asv.conf.json"
    staged_conf.write_text(json.dumps(conf, indent=2) + "\n", encoding="utf-8")
    if html_dir.exists():
        shutil.rmtree(html_dir)
    html_dir.mkdir(parents=True)
    subprocess.run(
        ["asv", "--config", str(staged_conf), "publish", "--no-pull"],
        check=True,
        cwd=ROOT,
    )


def insert_antics(html: str) -> str:
    """Insert the Antics snippet once before </head>."""
    if ANTICS_SNIPPET in html:
        return html
    needle = "</head>"
    if needle not in html:
        raise ValueError("index.html has no closing head tag")
    return html.replace(needle, f"    {ANTICS_SNIPPET}\n  {needle}", 1)


def install_ui(html_dir: Path) -> None:
    subprocess.run(["asv-tachyon", "install", str(html_dir)], check=True)


def publish_profiles(html_dir: Path, staging_dir: Path | None) -> bool:
    if staging_dir is None:
        print("No profile staging directory was set. profiles.json was not written.")
        return False
    exe = shutil.which("asv-hpc-profiles")
    if exe is None:
        print("asv-hpc-profiles is not installed. profiles.json was not written.")
        return False
    proc = subprocess.run(
        [exe, "--html-dir", str(html_dir), "--staging-dir", str(staging_dir)],
        check=False,
    )
    written = (html_dir / "profiles.json").is_file()
    if proc.returncode != 0 or not written:
        print("No cachegrind profiles were published. profiles.json was not written.")
        return False
    return True


def asset_lines(html_dir: Path) -> list[str]:
    lines: list[str] = []
    for name in ("static", "assets"):
        root = html_dir / name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file():
                lines.append(path.relative_to(html_dir).as_posix())
    return lines


def describe_ui(html_dir: Path) -> None:
    print(f"asv-tachyon {version('asv-tachyon')}")
    for line in asset_lines(html_dir):
        print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish the measured benchmark site.")
    parser.add_argument("--html-dir", type=Path, default=Path("asv_outputs/html"))
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--baselines", type=Path, default=BASELINES)
    try:
        return _publish(parser.parse_args(argv))
    except SiteError as exc:
        print(exc, file=sys.stderr)
        return 1


def _publish(args: argparse.Namespace) -> int:
    html_dir = args.html_dir
    baselines = load_baselines(args.baselines)
    conf = _read_json(ROOT / "asv.conf.json")
    results_dir = args.results_dir or (
        ROOT / conf.get("results_dir", "asv_outputs/results")
    )
    if not results_dir.is_dir():
        print("No stored results were found. The site has no Cachegrind series.")
        write_empty_site(html_dir, conf)
    else:
        with tempfile.TemporaryDirectory(prefix="asv-numpy-publish-") as raw:
            work = Path(raw)
            staged = work / "results"
            measured = stage_results(results_dir, staged, baselines)
            if measured:
                _publish_measured(work, staged, html_dir, conf)
                publish_workload(html_dir, measured)
            else:
                print(
                    "No workload counts are available. "
                    "The site has no Cachegrind series."
                )
                write_empty_site(html_dir, conf)
    install_ui(html_dir)
    index = html_dir / "index.html"
    index.write_text(insert_antics(index.read_text(encoding="utf-8")), encoding="utf-8")
    staging = args.staging_dir
    if staging is None:
        env_dir = os.environ.get("ASV_HPC_PROFILE_DIR", "").strip()
        staging = Path(env_dir) if env_dir else None
    publish_profiles(html_dir, staging)
    describe_ui(html_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
