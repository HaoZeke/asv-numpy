"""Pull and push asv result files for a Hugging Face dataset.

The dataset id and pinned revision default to results-store.json.
CLI flags and environment variables override those defaults.
Nothing in this file holds a token.
Pull works without a token for public datasets; push requires a token.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

SKIP_PARTS = frozenset({".cache", ".git", "__pycache__"})
DEFAULT_RESULTS = Path("asv_outputs/results")
DEFAULT_PATH = "results"
DEFAULT_TOKEN_ENV = "HF_TOKEN"
COMMIT_SHA = re.compile(r"[0-9a-f]{7,40}")
PULLED_REVISION_FILE = Path(".cache") / "pulled-revision"
INCOMPLETE_PULL = "incomplete"
STORE_CONFIG = Path(__file__).resolve().parents[1] / "results-store.json"
UPLOAD_IGNORE = (
    ".cache/**",
    "**/.cache/**",
    ".git/**",
    "**/.git/**",
    "__pycache__/**",
    "**/__pycache__/**",
    "*.pyc",
    "**/*.pyc",
)


def store_config() -> dict[str, str]:
    """The pinned dataset id and revisions from results-store.json."""
    if not STORE_CONFIG.is_file():
        return {}
    data = json.loads(STORE_CONFIG.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.items()}


class SyncError(Exception):
    pass


@dataclass(frozen=True)
class Options:
    action: str
    repo_id: str
    revision: str
    pulled_revision: str
    token_env: str
    results_dir: Path
    path_in_repo: str
    dry_run: bool


def iter_result_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix == ".pyc":
            continue
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        files.append(path)
    return files


def _env_or_flag(flag: str | None, env_name: str) -> str:
    if flag:
        return flag
    return os.environ.get(env_name, "").strip()


def _path_env(name: str, default: Path) -> Path:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return Path(raw)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync asv result files with a Hugging Face dataset.",
    )
    parser.add_argument("action", choices=("pull", "push"))
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--token-env",
        default=None,
        help=(
            "Name of the environment variable that holds the token. "
            f"Defaults to {DEFAULT_TOKEN_ENV} when HF_RESULTS_TOKEN_ENV is unset."
        ),
    )
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--path-in-repo", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and do not contact the dataset host.",
    )
    return parser


def options_from_args(argv: list[str] | None = None) -> Options:
    args = build_parser().parse_args(argv)
    pinned = store_config()
    repo_id = _env_or_flag(args.repo_id, "HF_RESULTS_REPO_ID") or pinned.get("repo_id", "")
    pulled_revision = _env_or_flag(None, "HF_RESULTS_REVISION") or pinned.get("revision", "")
    if args.action == "push":
        revision = (
            _env_or_flag(args.revision, "HF_RESULTS_PUSH_REVISION")
            or pinned.get("push_revision", "")
        )
    else:
        revision = (
            _env_or_flag(args.revision, "HF_RESULTS_REVISION")
            or pinned.get("revision", "")
        )
    token_env = _env_or_flag(args.token_env, "HF_RESULTS_TOKEN_ENV") or DEFAULT_TOKEN_ENV
    results = args.results_dir or _path_env("HF_RESULTS_DIR", DEFAULT_RESULTS)
    path_in_repo = (
        args.path_in_repo
        if args.path_in_repo is not None
        else os.environ.get("HF_RESULTS_PATH", pinned.get("path_in_repo", DEFAULT_PATH))
    ).strip("/")
    missing = []
    if not repo_id:
        missing.append("repo id (--repo-id or HF_RESULTS_REPO_ID)")
    if not revision:
        missing.append("revision (--revision or HF_RESULTS_REVISION)")
    if missing:
        raise SyncError("Missing " + " and ".join(missing) + ".")
    return Options(
        action=args.action,
        repo_id=repo_id,
        revision=revision,
        pulled_revision=pulled_revision,
        token_env=token_env,
        results_dir=results,
        path_in_repo=path_in_repo,
        dry_run=args.dry_run,
    )


def optional_token(token_env: str) -> str | None:
    token = os.environ.get(token_env, "").strip()
    return token or None


def require_token(token_env: str) -> str:
    """Return the token. The value is never included in the error text."""
    token = optional_token(token_env)
    if not token:
        raise SyncError(f"Set the token in the environment variable {token_env}.")
    return token


def _pulled_revision_path(results_dir: Path) -> Path:
    return results_dir / PULLED_REVISION_FILE


def _read_pulled_revision(results_dir: Path) -> str | None:
    path = _pulled_revision_path(results_dir)
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8").strip()


def _real_directory(root: Path, rel: Path) -> None:
    if not root.is_dir():
        if root.is_symlink() or root.exists():
            raise SyncError(f"{root} is not a directory.")
        root.mkdir(parents=True, exist_ok=True)
    cursor = root
    for part in rel.parts:
        if part in (".", ".."):
            continue
        cursor = cursor / part
        if cursor.is_symlink():
            cursor.unlink()
        if cursor.exists() and not cursor.is_dir():
            raise SyncError(f"{cursor} is not a directory.")
        cursor.mkdir(exist_ok=True)


def _prepare_marker_path(results_dir: Path) -> Path:
    _real_directory(results_dir, PULLED_REVISION_FILE.parent)
    marker = _pulled_revision_path(results_dir)
    if marker.is_symlink():
        marker.unlink()
    return marker


def _mark_pull_incomplete(results_dir: Path) -> None:
    _prepare_marker_path(results_dir).write_text(f"{INCOMPLETE_PULL}\n", encoding="utf-8")


def _write_pulled_revision(results_dir: Path, revision: str) -> None:
    if not COMMIT_SHA.fullmatch(revision):
        return
    _prepare_marker_path(results_dir).write_text(f"{revision}\n", encoding="utf-8")


def _copy_fetched_file(path: Path, dest: Path, rel: Path) -> None:
    _real_directory(dest, rel.parent)
    target = dest / rel
    fd, name = tempfile.mkstemp(prefix=".fetch-", dir=target.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        shutil.copyfile(path, temporary)
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _overlay_files(source: Path, dest: Path) -> None:
    if not source.is_dir():
        raise SyncError(f"Snapshot has no {source.name} directory.")
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        if any(part in SKIP_PARTS for part in rel.parts):
            continue
        if path.is_dir() and not path.is_symlink():
            _real_directory(dest, rel)
            continue
        if path.is_symlink() and path.is_dir():
            continue
        if not path.is_file() and not path.is_symlink():
            continue
        _copy_fetched_file(path, dest, rel)


def pull(opts: Options) -> int:
    if opts.dry_run:
        print(f"dry-run pull {opts.repo_id} revision {opts.revision} into {opts.results_dir}")
        return 0
    token = optional_token(opts.token_env)
    allow = f"{opts.path_in_repo}/**" if opts.path_in_repo else None
    resolved = HfApi().repo_info(
        opts.repo_id, repo_type="dataset", revision=opts.revision, token=token
    ).sha
    if not resolved or not COMMIT_SHA.fullmatch(resolved):
        raise SyncError(
            f"Could not resolve {opts.repo_id} revision {opts.revision} to a commit sha."
        )
    _mark_pull_incomplete(opts.results_dir)
    # huggingface_hub returns a non-empty local_dir unchanged when the tree
    # listing fails. An empty directory makes that failure raise.
    try:
        with tempfile.TemporaryDirectory() as tmp:
            snapshot_download(
                repo_id=opts.repo_id,
                repo_type="dataset",
                revision=resolved,
                local_dir=tmp,
                allow_patterns=allow,
                token=token,
            )
            source = Path(tmp) / opts.path_in_repo if opts.path_in_repo else Path(tmp)
            _overlay_files(source, opts.results_dir)
    except SyncError:
        raise
    except Exception as exc:
        raise SyncError(
            f"Pull of {opts.repo_id} revision {resolved} did not finish: {exc}"
        ) from exc
    _write_pulled_revision(opts.results_dir, resolved)
    print(f"pulled {opts.repo_id} revision {opts.revision} ({resolved})")
    return 0


def push(opts: Options) -> int:
    files = iter_result_files(opts.results_dir)
    if opts.dry_run:
        print(
            f"dry-run push {len(files)} files from {opts.results_dir} "
            f"to {opts.repo_id} revision {opts.revision}"
        )
        return 0
    if not opts.results_dir.is_dir():
        raise SyncError(f"Results directory does not exist: {opts.results_dir}")
    token = require_token(opts.token_env)
    recorded = _read_pulled_revision(opts.results_dir)
    if recorded == INCOMPLETE_PULL:
        raise SyncError(
            f"Cannot push to {opts.repo_id} revision {opts.revision}: "
            "the last pull did not finish. "
            "Run a complete pull before pushing."
        )
    expected = opts.pulled_revision if recorded is None else recorded
    if not re.fullmatch(r"[0-9a-f]{40}", expected):
        raise SyncError(
            f"Cannot guard push to {opts.repo_id} revision {opts.revision}: "
            f"pulled revision {expected!r} is not a full commit sha. "
            "Pull results first or set HF_RESULTS_REVISION to the full "
            "40-character commit sha."
        )
    api = HfApi()
    head = api.repo_info(
        opts.repo_id, repo_type="dataset", revision=opts.revision, token=token
    ).sha
    # A shared prefix is a different commit. parent_commit is that head,
    # so a prefix match would write this tree onto a moved branch.
    if head != expected:
        raise SyncError(
            f"{opts.repo_id} revision {opts.revision} is at {head}, "
            f"but the results were pulled from {expected}. "
            f"Pull {opts.revision} ({head}) and rerun before pushing."
        )
    commit = api.upload_folder(
        repo_id=opts.repo_id,
        repo_type="dataset",
        folder_path=opts.results_dir,
        path_in_repo=opts.path_in_repo or None,
        revision=opts.revision,
        parent_commit=head,
        token=token,
        commit_message="Update asv results",
        ignore_patterns=list(UPLOAD_IGNORE),
    )
    oid = getattr(commit, "oid", None)
    if isinstance(oid, str) and COMMIT_SHA.fullmatch(oid):
        _write_pulled_revision(opts.results_dir, oid)
    print(f"pushed {len(files)} files to {opts.repo_id} revision {opts.revision}")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        opts = options_from_args(argv)
        if opts.action == "pull":
            return pull(opts)
        return push(opts)
    except SyncError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
