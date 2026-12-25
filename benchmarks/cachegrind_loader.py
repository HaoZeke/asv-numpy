"""Bind NumPy benchmark functions under Cachegrind names.

asv_runner selects a benchmark type by function name prefix.
The measurement child imports a function by its module and qualname.
Rebinding the original function object keeps the child import scoped to
one NumPy benchmark module and preserves the upstream version hash.
timeraw methods are skipped because they return source strings rather
than running the workload directly.
"""

from __future__ import annotations

import importlib
import inspect
import os
import pkgutil
import sys
from pathlib import Path
from types import FunctionType, ModuleType

from .cachegrind_wrapper import adapt_installed_wrapper

PACKAGE = "numpy_bench_src"
TIMED_PREFIXES = ("time_", "peakmem_", "track_", "mem_")
DEFAULT_COUNT_PREFIXES = ("cachegrind_ir_",)
METRIC_CACHEGRIND = "cachegrind"
METRIC_WALLCLOCK = "wallclock"
METRIC_BOTH = "both"
METRICS = (METRIC_CACHEGRIND, METRIC_WALLCLOCK, METRIC_BOTH)
CACHEGRIND_TIMEOUT = 600
_CLASS_TIMEOUTS = {"SearchSorted": 3600}
_SKIP_ATTRS = {"setup", "teardown", "setup_cache"}


def install(
    module_globals: dict[str, object],
    source_root: str | Path,
    metric: str | None = None,
    count_prefixes: tuple[str, ...] = DEFAULT_COUNT_PREFIXES,
) -> None:
    """Export benchmarks from source_root/numpy_bench_src into globals."""
    chosen = _metric(metric)
    if chosen != METRIC_WALLCLOCK:
        adapt_installed_wrapper()
    link = _package_link(Path(source_root))
    package = _load_package(link)
    for module in _iter_modules(package):
        _export_module(module, module_globals, chosen, count_prefixes)
    _force_path(package, link)


def _metric(metric: str | None) -> str:
    if metric is None:
        metric = os.environ.get("ASV_NUMPY_METRIC", METRIC_CACHEGRIND)
    chosen = metric.strip() or METRIC_CACHEGRIND
    if chosen not in METRICS:
        known = ", ".join(METRICS)
        raise ValueError(f"unknown metric {chosen!r}; expected one of {known}")
    return chosen


def _package_link(source_root: Path) -> Path:
    link = (source_root / PACKAGE).absolute()
    if not link.exists():
        raise FileNotFoundError(
            f"Missing {link}. Initialize the numpy submodule before running benchmarks."
        )
    return link


def _load_package(link: Path) -> ModuleType:
    parent = str(link.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    package = importlib.import_module(PACKAGE)
    _force_path(package, link)
    return package


def _force_path(package: ModuleType, link: Path) -> None:
    # Keep the symlink path so the child imports by the same package name.
    package.__path__ = [str(link)]


def _iter_modules(package: ModuleType) -> list[ModuleType]:
    modules = [package]
    prefix = f"{PACKAGE}."
    for info in pkgutil.walk_packages(package.__path__, prefix=prefix):
        try:
            modules.append(importlib.import_module(info.name))
        except Exception as exc:
            print(f"skipping {info.name}: {exc}", file=sys.stderr)
    return modules


def _export_module(
    module: ModuleType,
    module_globals: dict[str, object],
    metric: str,
    count_prefixes: tuple[str, ...],
) -> None:
    want_cachegrind = metric in (METRIC_CACHEGRIND, METRIC_BOTH)
    want_wallclock = metric in (METRIC_WALLCLOCK, METRIC_BOTH)
    for name, value in list(module.__dict__.items()):
        if name.startswith("_"):
            continue
        if inspect.isclass(value) and value.__module__ == module.__name__:
            _export_class(
                value, module, module_globals, want_cachegrind, want_wallclock, count_prefixes
            )
        elif isinstance(value, FunctionType) and value.__module__ == module.__name__:
            _export_function(
                name, value, module_globals, want_cachegrind, want_wallclock, count_prefixes
            )


def _export_class(
    cls: type,
    module: ModuleType,
    module_globals: dict[str, object],
    want_cachegrind: bool,
    want_wallclock: bool,
    count_prefixes: tuple[str, ...],
) -> None:
    methods = _bench_methods(cls)
    if not methods:
        return
    if want_wallclock:
        wall_name = _disambiguate(module_globals, cls.__name__, module)
        wall_cls = cls if wall_name == cls.__name__ else type(wall_name, (cls,), {})
        _claim(module_globals, wall_cls.__name__, wall_cls)
    if not want_cachegrind:
        return
    namespace: dict[str, object] = _plain_attrs(cls)
    if not _keep_constructor(cls, namespace):
        return
    namespace["timeout"] = _timeout(namespace.get("timeout"), cls)
    namespace["rounds"] = 1
    for prefix in count_prefixes:
        for name, descriptor in methods:
            namespace[f"{prefix}{name}"] = descriptor
    exported_name = _disambiguate(module_globals, f"cachegrind_ir_{cls.__name__}", module)
    exported = type(exported_name, (), namespace)
    _claim(module_globals, exported.__name__, exported)


def _export_function(
    name: str,
    func: FunctionType,
    module_globals: dict[str, object],
    want_cachegrind: bool,
    want_wallclock: bool,
    count_prefixes: tuple[str, ...],
) -> None:
    if not _is_bench_name(name):
        return
    if want_wallclock:
        _claim(module_globals, _disambiguate(module_globals, name, func.__module__), func)
    if want_cachegrind:
        for prefix in count_prefixes:
            exported_name = _disambiguate(module_globals, f"{prefix}{name}", func.__module__)
            _claim(module_globals, exported_name, func)


def _rebind_inherited(value: object, cls: type, name: str) -> object:
    kind = type(value) if isinstance(value, (staticmethod, classmethod)) else None
    func = value.__func__ if kind is not None else value
    copied = FunctionType(
        func.__code__,
        func.__globals__,
        name,
        func.__defaults__,
        func.__closure__,
    )
    copied.__module__ = func.__module__
    copied.__qualname__ = f"{cls.__name__}.{name}"
    copied.__kwdefaults__ = func.__kwdefaults__
    copied.__dict__.update(func.__dict__)
    if kind is staticmethod:
        return staticmethod(copied)
    if kind is classmethod:
        return classmethod(copied)
    return copied


def _without_stored_name(value: object, cls: type, name: str) -> object:
    """Drop benchmark_name so discovery uses the cachegrind attribute name."""
    raw = value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
    if not isinstance(raw, FunctionType):
        return value
    if "benchmark_name" not in getattr(raw, "__dict__", {}):
        return value
    copied = _rebind_inherited(value, cls, name)
    copied_raw = copied.__func__ if isinstance(copied, (staticmethod, classmethod)) else copied
    copied_raw.__dict__.pop("benchmark_name", None)
    return copied


def _bench_methods(cls: type) -> list[tuple[str, object]]:
    methods: list[tuple[str, object]] = []
    seen: set[str] = set()
    for base in cls.__mro__:
        if base is object:
            continue
        for name, value in base.__dict__.items():
            if name in seen or not _is_bench_name(name):
                continue
            seen.add(name)
            raw = value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
            if not isinstance(raw, FunctionType):
                continue
            if base is cls:
                chosen = value
            else:
                chosen = _rebind_inherited(value, cls, name)
            methods.append((name, _without_stored_name(chosen, cls, name)))
    return methods


def _plain_attrs(cls: type) -> dict[str, object]:
    attrs: dict[str, object] = {}
    for base in reversed(cls.__mro__):
        if base is object:
            continue
        for name, value in base.__dict__.items():
            if name.startswith("_") or name in _SKIP_ATTRS:
                continue
            if isinstance(value, (FunctionType, staticmethod, classmethod, property)):
                continue
            attrs[name] = value
    return attrs


_INSTANCE_DISCOVERY_ATTRS = ("params", "param_names", "skip_params", "timeout")


def _original_init(cls: type) -> FunctionType | None:
    for base in cls.__mro__:
        if base is object:
            continue
        init = base.__dict__.get("__init__")
        if init is not None:
            return init if isinstance(init, FunctionType) else None
    return None


def _keep_constructor(cls: type, namespace: dict[str, object]) -> bool:
    """Copy the constructor and its discovery attributes.

    Returns False when the constructor raises.
    Discovery constructs every exported class, so one that raises would
    stop discovery of the whole suite.
    """
    init = _original_init(cls)
    if init is None:
        return True
    try:
        inspect.signature(init).bind(None)
    except (TypeError, ValueError):
        return True
    namespace["__init__"] = init
    try:
        probe = cls()
    except Exception as exc:
        print(
            f"skipping {cls.__qualname__}: it could not be constructed for discovery: {exc}",
            file=sys.stderr,
        )
        return False
    assigned = vars(probe)
    for attr in _INSTANCE_DISCOVERY_ATTRS:
        if attr in assigned:
            namespace[attr] = assigned[attr]
    return True


def _timeout(current: object, cls: type | None = None) -> int:
    try:
        value = int(current) if current is not None else 0
    except (TypeError, ValueError):
        value = 0
    floor = CACHEGRIND_TIMEOUT
    if cls is not None:
        floor = max(floor, _CLASS_TIMEOUTS.get(cls.__name__, 0))
    return max(value, floor)


def _is_bench_name(name: str) -> bool:
    return name.startswith(TIMED_PREFIXES)


def _disambiguate(module_globals: dict[str, object], name: str, module: ModuleType | str) -> str:
    if name not in module_globals:
        return name
    module_name = module if isinstance(module, str) else module.__name__
    candidate = f"{name}_{module_name.rsplit('.', 1)[-1]}"
    if candidate in module_globals:
        raise RuntimeError(f"duplicate benchmark name {name}")
    return candidate


def _claim(module_globals: dict[str, object], name: str, value: object) -> None:
    if name in module_globals:
        raise RuntimeError(f"duplicate benchmark name {name}")
    module_globals[name] = value
