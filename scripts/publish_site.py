"""Install the tachyon UI and Antics tracker on a published site.

Cachegrind profiles are merged when asv-hpc-profiles is installed and a
staging directory holds artifacts.
Otherwise profiles.json is left absent.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

ANTICS_SNIPPET = (
    '<script defer src="https://antics-api.turtletech.us/antics.js" '
    'data-token="b8ff45cebec74300a73543033d185c9d"></script>'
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
    parser = argparse.ArgumentParser(description="Install the published benchmark UI.")
    parser.add_argument("--html-dir", type=Path, default=Path("asv_outputs/html"))
    parser.add_argument("--staging-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    html_dir = args.html_dir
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
