"""Write subsets/tag_commits.txt from stable tags in the numpy submodule.

A stable tag is v plus numeric components, with an optional post suffix.
Pre-release tags are omitted.
Tags newer than the stable tag on HEAD are omitted.
Each line holds the tag, a space, and a nine-character commit prefix.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMPY = ROOT / "numpy"
OUT = ROOT / "subsets" / "tag_commits.txt"
STABLE = re.compile(r"^v(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){0,3}(?:\.post(?:0|[1-9]\d*))?$")


def is_stable(tag: str) -> bool:
    return STABLE.fullmatch(tag) is not None


def version_key(tag: str) -> tuple[int, ...]:
    """Numeric components, with the post number last."""
    body = tag[1:]
    post = 0
    if ".post" in body:
        body, post_text = body.split(".post", 1)
        post = int(post_text)
    parts = [int(part) for part in body.split(".")]
    parts.append(post)
    return tuple(parts)


def _padded(key: tuple[int, ...], width: int = 6) -> tuple[int, ...]:
    return key + (0,) * (width - len(key))


def _at_most(left: tuple[int, ...], right: tuple[int, ...]) -> bool:
    return _padded(left) <= _padded(right)


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(NUMPY), *args],
        text=True,
    ).strip()


def pin_version() -> tuple[int, ...]:
    names = [line for line in _git("tag", "--points-at", "HEAD").splitlines() if line]
    stable = [name for name in names if is_stable(name)]
    if not stable:
        raise RuntimeError("HEAD is not a stable numpy release tag.")
    return version_key(max(stable, key=version_key))


def collect_rows() -> list[tuple[tuple[int, ...], str, str]]:
    limit = pin_version()
    tags = [line for line in _git("tag").splitlines() if line]
    rows: list[tuple[tuple[int, ...], str, str]] = []
    for tag in tags:
        if not is_stable(tag):
            continue
        key = version_key(tag)
        if not _at_most(key, limit):
            continue
        commit = _git("rev-parse", "--short=9", f"{tag}^{{commit}}")
        rows.append((key, tag, commit))
    rows.sort(key=lambda row: (_padded(row[0]), row[1]))
    return rows


def render(rows: list[tuple[tuple[int, ...], str, str]]) -> str:
    return "".join(f"{tag} {commit}\n" for _, tag, commit in rows)


def main() -> int:
    if not (NUMPY / ".git").exists():
        print("The numpy submodule is not checked out.", file=sys.stderr)
        return 2
    rows = collect_rows()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(rows), encoding="utf-8")
    print(f"wrote {len(rows)} stable tags")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
