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
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# asv.conf.json sends a plain asv run into the body directory.
# The stored whole-process rows stay in this parent directory.
STORED_RESULTS = ROOT / "asv_outputs" / "results"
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
SITE_ASSETS = ROOT / "site_assets"
SITE_URL = "https://haozeke.github.io/asv-numpy/"
SITE_TITLE = "NumPy Cachegrind Benchmarks | Archived asv Viewer"
SITE_DESCRIPTION = (
    "Archived Valgrind Cachegrind instruction-count benchmarks for NumPy "
    "releases in a static asv-tachyon viewer."
)
OG_IMAGE_URL = f"{SITE_URL}og-card.png"
OG_IMAGE_ALT = "NumPy Cachegrind Benchmarks archived asv-tachyon viewer preview card"
HEAD_METADATA_MARKER = f'<link rel="canonical" href="{SITE_URL}" />'
_TITLE_RE = re.compile(r"<title>.*?</title>", re.DOTALL)
_SITE_JSON_LD = json.dumps(
    {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "NumPy Cachegrind Benchmarks",
        "description": SITE_DESCRIPTION,
        "url": SITE_URL,
        "isAccessibleForFree": True,
        "license": "https://github.com/HaoZeke/asv-numpy/blob/main/LICENSE",
        "creator": {
            "@type": "Person",
            "name": "Rohit Goswami",
            "url": "https://rgoswami.me/",
        },
        "distribution": [
            {
                "@type": "DataDownload",
                "encodingFormat": "application/json",
                "contentUrl": f"{SITE_URL}index.json",
            }
        ],
        "sameAs": [
            "https://github.com/HaoZeke/asv-numpy",
            "https://huggingface.co/datasets/HaoZeke/asv-numpy-results",
        ],
    },
    separators=(",", ":"),
)
SITE_HEAD_METADATA = "\n".join(
    [
        '    <meta name="color-scheme" content="light dark" />',
        f'    <meta name="description" content="{SITE_DESCRIPTION}" />',
        f"    {HEAD_METADATA_MARKER}",
        f'    <link rel="service-doc" href="{SITE_URL}llms.txt" type="text/markdown" />',
        '    <meta property="og:type" content="website" />',
        '    <meta property="og:site_name" content="NumPy Cachegrind Benchmarks" />',
        f'    <meta property="og:title" content="{SITE_TITLE}" />',
        f'    <meta property="og:description" content="{SITE_DESCRIPTION}" />',
        f'    <meta property="og:url" content="{SITE_URL}" />',
        f'    <meta property="og:image" content="{OG_IMAGE_URL}" />',
        '    <meta property="og:image:width" content="1200" />',
        '    <meta property="og:image:height" content="630" />',
        f'    <meta property="og:image:alt" content="{OG_IMAGE_ALT}" />',
        '    <meta name="twitter:card" content="summary_large_image" />',
        f'    <meta name="twitter:title" content="{SITE_TITLE}" />',
        f'    <meta name="twitter:description" content="{SITE_DESCRIPTION}" />',
        f'    <meta name="twitter:image" content="{OG_IMAGE_URL}" />',
        f'    <meta name="twitter:image:alt" content="{OG_IMAGE_ALT}" />',
        f'    <script type="application/ld+json">{_SITE_JSON_LD}</script>',
        f'    <script defer src="{SITE_URL}webmcp.js"></script>',
    ]
)
FALLBACK_ROOT_HTML = (
    '<div id="root"><main>'
    "<h1>NumPy Cachegrind Benchmarks</h1>"
    f"<p>{SITE_DESCRIPTION}</p>"
    '<p>Enable JavaScript to inspect interactive benchmark series, or open the '
    '<a href="./index.json">published JSON index</a> and '
    '<a href="https://github.com/HaoZeke/asv-numpy">source repository</a>.</p>'
    "</main></div>"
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
        if path.name in _SKIP_RESULT_NAMES or path.name.endswith(".body-scope.json"):
            continue
        files.append(path)
    return files


def _recorded_counts(values: Any) -> list[float]:
    if not isinstance(values, list):
        return []
    found: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            continue
        if not math.isfinite(item):
            continue
        found.append(float(item))
    return found


def _body_scope(path: Path, data: dict[str, Any]) -> dict[str, list[float]]:
    """Counts recorded beside this result file for its commit and env."""
    sidecar = path.with_name(path.stem + ".body-scope.json")
    if not sidecar.is_file():
        return {}
    recorded = _read_json(sidecar)
    if not isinstance(recorded, dict):
        return {}
    if str(recorded.get("commit_hash", "")) != str(data.get("commit_hash", "")):
        return {}
    if str(recorded.get("env_name", "")) != str(data.get("env_name", "")):
        return {}
    rows = recorded.get("results", {})
    if not isinstance(rows, dict):
        return {}
    found: dict[str, list[float]] = {}
    for name, values in rows.items():
        counts = _recorded_counts(values)
        if counts:
            found[str(name)] = counts
    return found


def _body_only_row(row: Any, recorded: list[float] | None) -> bool:
    if not recorded or not isinstance(row, list) or not row:
        return False
    values = _numbers(row[0])
    if not values:
        return False
    return all(any(value == item for item in recorded) for value in values)


def _machine_name(data: dict[str, Any]) -> str:
    params = data.get("params", {})
    if not isinstance(params, dict):
        return ""
    return str(params.get("machine", "")).strip()


def _proven_body_rows(
    path: Path, data: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    if not _machine_name(data):
        return {}, {}
    recorded = _body_scope(path, data)
    rows = data.get("results", {})
    if not isinstance(rows, dict):
        return {}, {}
    proven_rows: dict[str, Any] = {}
    proven_counts: dict[str, list[float]] = {}
    for name, row in rows.items():
        counts = recorded.get(str(name))
        if "cachegrind_" not in str(name) or not _body_only_row(row, counts):
            continue
        proven_rows[str(name)] = row
        proven_counts[str(name)] = list(counts or [])
    return proven_rows, proven_counts


def _same_stored_result(stored: dict[str, Any], body: dict[str, Any]) -> bool:
    if str(stored.get("commit_hash", "")) != str(body.get("commit_hash", "")):
        return False
    if str(stored.get("env_name", "")) != str(body.get("env_name", "")):
        return False
    stored_machine = _machine_name(stored)
    body_machine = _machine_name(body)
    return bool(stored_machine) and stored_machine == body_machine


def _merge_benchmarks(body_benches: Path, staged_benches: Path) -> None:
    if not body_benches.is_file():
        return
    if not staged_benches.is_file():
        shutil.copy2(body_benches, staged_benches)
        return
    benches = _read_json(staged_benches)
    incoming = _read_json(body_benches)
    if not isinstance(benches, dict) or not isinstance(incoming, dict):
        return
    for name, info in incoming.items():
        benches.setdefault(name, info)
    _write_json(staged_benches, benches)


def _overlay_body_results(
    staged: Path, source_is_body: bool
) -> dict[Path, dict[str, list[float]]]:
    """Proven body counts, keyed by the staged result that holds them.

    The record has to sit beside the body result and list its count.
    A record beside a stored whole-process row is not proof.
    """
    proven_at: dict[Path, dict[str, list[float]]] = {}
    body_root = staged / "body"
    if body_root.is_dir():
        for path in _result_files(body_root):
            data = _read_json(path)
            if not isinstance(data, dict):
                continue
            proven_rows, counts = _proven_body_rows(path, data)
            if not proven_rows:
                continue
            dest = staged / path.relative_to(body_root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file():
                stored = _read_json(dest)
                if not isinstance(stored, dict) or not _same_stored_result(stored, data):
                    continue
                stored_rows = stored.setdefault("results", {})
                if not isinstance(stored_rows, dict):
                    continue
                stored_rows.update(proven_rows)
                _write_json(dest, stored)
            else:
                data["results"] = proven_rows
                _write_json(dest, data)
                machine_src = path.parent / "machine.json"
                machine_dest = dest.parent / "machine.json"
                if machine_src.is_file() and not machine_dest.is_file():
                    shutil.copy2(machine_src, machine_dest)
            proven_at[dest.resolve()] = counts
        _merge_benchmarks(body_root / "benchmarks.json", staged / "benchmarks.json")
        shutil.rmtree(body_root)
        return proven_at
    if not source_is_body:
        return proven_at
    for path in _result_files(staged):
        data = _read_json(path)
        if not isinstance(data, dict):
            continue
        _rows, counts = _proven_body_rows(path, data)
        if counts:
            proven_at[path.resolve()] = counts
    return proven_at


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
    proven_at = _overlay_body_results(staged, results_dir.name == "body")
    measured: set[str] = set()
    measured_names: set[str] = set()
    omitted = 0
    for path in _result_files(staged):
        data = _read_json(path)
        commit = str(data.get("commit_hash", ""))
        machine = str(data.get("params", {}).get("machine", ""))
        record = baselines["revisions"].get(commit)
        body = proven_at.get(path.resolve(), {})
        kept_rows: dict[str, Any] = {}
        for name, row in data.get("results", {}).items():
            if "cachegrind_" not in name or not _numbers(row[0]):
                if "cachegrind_" in name:
                    omitted += 1
                continue
            if _body_only_row(row, body.get(name)):
                kept_rows[name] = row
                measured_names.add(name)
                measured.add(commit)
                continue
            if record is None:
                omitted += 1
                continue
            recorded_machine = str(record.get("machine", ""))
            if not recorded_machine or recorded_machine != machine:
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
    for sidecar in staged.rglob("*.body-scope.json"):
        sidecar.unlink()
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


def enhance_index_html(html: str) -> str:
    """Insert page title, discovery metadata, structured data, and static fallback."""
    needle = "</head>"
    if needle not in html:
        raise ValueError("index.html has no closing head tag")
    title_tag = f"<title>{SITE_TITLE}</title>"
    if _TITLE_RE.search(html):
        html = _TITLE_RE.sub(title_tag, html, count=1)
    else:
        html = html.replace(needle, f"    {title_tag}\n  {needle}", 1)
    if HEAD_METADATA_MARKER not in html:
        html = html.replace(needle, f"{SITE_HEAD_METADATA}\n  {needle}", 1)
    if '<div id="root"></div>' in html:
        html = html.replace('<div id="root"></div>', FALLBACK_ROOT_HTML, 1)
    return insert_antics(html)


def install_site_assets(
    html_dir: Path, assets_dir: Path = SITE_ASSETS
) -> list[str]:
    """Copy crawler, discovery, and social-preview assets into the built HTML directory."""
    if not assets_dir.is_dir():
        return []
    copied: list[str] = []
    for path in sorted(assets_dir.iterdir()):
        if path.is_file():
            shutil.copy2(path, html_dir / path.name)
            copied.append(path.name)
        elif path.is_dir():
            shutil.copytree(path, html_dir / path.name, dirs_exist_ok=True)
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    copied.append(child.relative_to(assets_dir).as_posix())
    return copied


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
    results_dir = args.results_dir or STORED_RESULTS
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
    install_site_assets(html_dir)
    index = html_dir / "index.html"
    index.write_text(
        enhance_index_html(index.read_text(encoding="utf-8")), encoding="utf-8"
    )
    staging = args.staging_dir
    if staging is None:
        env_dir = os.environ.get("ASV_HPC_PROFILE_DIR", "").strip()
        staging = Path(env_dir) if env_dir else None
    publish_profiles(html_dir, staging)
    describe_ui(html_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
