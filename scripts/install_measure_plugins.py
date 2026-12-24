"""Install Cachegrind measurement plugins into the active environment.

ASV_HPC_KIT_SPEC and ASV_BENCH_VALGRIND_SPEC are pip requirement strings
such as pinned git URLs or local paths supplied by the caller.
Nothing in this file hard-codes a repository URL or token.
The kit is installed before the valgrind plugin because the plugin
depends on it.
When both variables are unset, this command does nothing so wall clock
benchmarks still run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

KIT_ENV = "ASV_HPC_KIT_SPEC"
VALGRIND_ENV = "ASV_BENCH_VALGRIND_SPEC"
ROOT = Path(__file__).resolve().parents[1]
REGION_SOURCE = ROOT / "benchmarks" / "cachegrind_region.c"
REGION_LIBRARY = ROOT / "benchmarks" / "libcachegrind_region.so"


class SpecError(Exception):
    pass


def resolve_specs(
    environ: dict[str, str] | None = None,
) -> tuple[str, str] | None:
    """Return (kit, valgrind) specs, or None when neither is requested."""
    source = os.environ if environ is None else environ
    kit = source.get(KIT_ENV, "").strip()
    valgrind = source.get(VALGRIND_ENV, "").strip()
    if not kit and not valgrind:
        return None
    if not kit or not valgrind:
        raise SpecError(
            f"Set both {KIT_ENV} and {VALGRIND_ENV}. "
            "One requirement string on its own cannot be installed."
        )
    for spec in (kit, valgrind):
        if "\n" in spec or "\r" in spec:
            raise SpecError("A requirement string must be a single line.")
    return kit, valgrind


def install(specs: tuple[str, str]) -> None:
    """Install the kit and valgrind plugin without printing the specs."""
    for spec in specs:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", spec],
            check=True,
        )


def build_region_library() -> None:
    """Build the library that toggles Cachegrind around the benchmark body."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise SpecError(
            "A C compiler is needed to build the Cachegrind region library."
        )
    subprocess.run(
        [
            compiler,
            "-shared",
            "-fPIC",
            "-O2",
            "-o",
            str(REGION_LIBRARY),
            str(REGION_SOURCE),
        ],
        check=True,
    )


def main() -> int:
    try:
        specs = resolve_specs()
    except SpecError as exc:
        print(exc, file=sys.stderr)
        return 2
    if specs is None:
        print(
            "Measurement plugins were not requested. Wall clock runs still work.",
            file=sys.stderr,
        )
        return 0
    try:
        install(specs)
    except subprocess.CalledProcessError:
        print("pip install failed for a measurement plugin.", file=sys.stderr)
        return 1
    try:
        build_region_library()
    except (subprocess.CalledProcessError, SpecError) as exc:
        print(
            f"The Cachegrind region library was not built: {exc}",
            file=sys.stderr,
        )
        return 1
    print("Installed measurement plugins.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
