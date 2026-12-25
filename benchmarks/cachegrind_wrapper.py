"""Adapt an installed Cachegrind wrapper for NumPy parameters and skips.

The measurement wrapper comes from the asv-hpc-kit plugin.
This module adds behaviours to that installed wrapper.
A child that declines its parameters is recorded as a skipped row.
NumPy parameters are rebuilt in the child after the benchmark module loads.
Cachegrind counts only the benchmark body of the measurement child.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

_VALGRIND_LINE = re.compile(r"^(==|--|\*\*)\d+(==|--|\*\*)")
_EXCEPTION_LINE = re.compile(r"^([A-Za-z_][\w.]*)(?::(?: (.*))?)?$")
_SKIP_EXCEPTIONS = frozenset({"NotImplementedError", "SkipNotImplemented"})
_UNSUPPORTED_DESCENDING = re.compile(
    r"^(?:sort|argsort)\(\) got an unexpected keyword argument 'descending'$"
)
_EMPTY_PARAM = "_param = ()\n"
_ADAPTER_MARK = "_asv_numpy_adapted"
_BODY_CALL = "_obj(*_param)\n"
_BODY_REGION = (
    "_cg_start()\n"
    "try:\n"
    "    _obj(*_param)\n"
    "finally:\n"
    "    _cg_stop()\n"
)
_REGION_LIBRARY = Path(__file__).resolve().parents[1] / "scripts" / "libcachegrind_region.so"
_PARAM_SOURCE: Any = None
_BODY_HOOKED = False


def child_terminal_exception(stderr: str) -> tuple[str, str] | None:
    """The uncaught exception a failed child printed, as (type, message).

    Only the last traceback counts.
    Profiler lines that Valgrind writes around the traceback are ignored.
    """
    lines = [ln for ln in stderr.splitlines() if not _VALGRIND_LINE.match(ln)]
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith("Traceback (most recent call last):"):
            start = i
    if start is None:
        return None
    for ln in lines[start + 1 :]:
        if not ln.strip() or ln[:1].isspace():
            continue
        match = _EXCEPTION_LINE.match(ln.rstrip())
        if match is None:
            return None
        return match.group(1), (match.group(2) or "")
    return None


def child_skip_reason(stderr: str) -> str | None:
    """Why a failed child is a skip, or None when it is a real failure."""
    terminal = child_terminal_exception(stderr)
    if terminal is None:
        return None
    kind, message = terminal
    short = kind.rsplit(".", 1)[-1]
    if short in _SKIP_EXCEPTIONS:
        return message or kind
    if kind == "TypeError" and _UNSUPPORTED_DESCENDING.match(message):
        return (
            "this NumPy does not accept the 'descending' keyword: "
            f"TypeError: {message}"
        )
    return None


def _repr_evaluates(param: tuple[Any, ...]) -> bool:
    try:
        literal = repr(tuple(param))
        compile(literal, "<param>", "eval")
        eval(literal, {"__builtins__": __builtins__}, {})
    except Exception:
        return False
    return True


class _ParamNeeds:
    def __init__(self) -> None:
        self.numpy = False
        self.argpack_module: str | None = None


def _plain_literal(value: Any) -> str | None:
    if isinstance(value, float):
        if value != value:
            return "float('nan')"
        if value == float("inf"):
            return "float('inf')"
        if value == float("-inf"):
            return "float('-inf')"
    literal = repr(value)
    try:
        compile(literal, "<param>", "eval")
        eval(literal, {"__builtins__": __builtins__}, {})
    except Exception:
        return None
    return literal


def _dtype_expression(dtype: Any, needs: _ParamNeeds) -> str:
    needs.numpy = True
    if type(dtype).__name__ == "StringDType":
        na_object = _encode_param_value(dtype.na_object, needs)
        return f"numpy.dtypes.StringDType(na_object={na_object})"
    return f"numpy.dtype({dtype.name!r})"


def _encode_param_value(value: Any, needs: _ParamNeeds) -> str:
    import types

    if isinstance(value, types.ModuleType):
        return f"importlib.import_module({value.__name__!r})"

    if isinstance(value, list):
        return "[" + ", ".join(_encode_param_value(v, needs) for v in value) + "]"
    if isinstance(value, tuple):
        parts = [_encode_param_value(v, needs) for v in value]
        if len(parts) == 1:
            return "(" + parts[0] + ",)"
        return "(" + ", ".join(parts) + ")"

    plain = _plain_literal(value)
    if plain is not None and type(value).__module__ == "builtins":
        return plain

    module = type(value).__module__

    if isinstance(value, type):
        owner = value.__module__
        if owner == "builtins":
            return value.__qualname__
        if owner == "numpy" or owner.startswith("numpy."):
            needs.numpy = True
            return f"numpy.{value.__qualname__}"
        raise RuntimeError(
            f"parameter {value!r} cannot be passed to a wrapper child: "
            f"type {owner}.{value.__qualname__} has no source form"
        )

    if module == "numpy" and type(value).__name__ == "ufunc":
        needs.numpy = True
        import numpy

        name = value.__name__
        if getattr(numpy, name, None) is value:
            return f"numpy.{name}"
        return f"numpy._core.umath.{name}"

    if module == "numpy" and type(value).__name__ == "ndarray":
        needs.numpy = True
        data = _encode_param_value(value.tolist(), needs)
        dtype = _dtype_expression(value.dtype, needs)
        return f"numpy.array({data}, dtype={dtype})"

    if module == "numpy.ma.core" and type(value).__name__ == "MaskedConstant":
        needs.numpy = True
        return "numpy.ma.masked"

    if module.startswith("numpy"):
        import numpy

        if isinstance(value, numpy.dtype):
            return _dtype_expression(value, needs)
        if isinstance(value, numpy.bool_):
            needs.numpy = True
            return "numpy.True_" if bool(value) else "numpy.False_"
        if isinstance(value, numpy.generic):
            needs.numpy = True
            item = value.item()
            item_expr = _encode_param_value(item, needs)
            return f"numpy.{type(value).__name__}({item_expr})"

    if (
        hasattr(value, "args")
        and hasattr(value, "kwargs")
        and type(value).__name__ == "ArgPack"
    ):
        needs.argpack_module = type(value).__module__
        args = ", ".join(_encode_param_value(a, needs) for a in value.args)
        kwargs = ", ".join(
            f"{key}={_encode_param_value(val, needs)}" for key, val in value.kwargs.items()
        )
        inner = ", ".join(part for part in (args, kwargs) if part)
        return f"_ArgPack({inner})"

    raise RuntimeError(
        f"parameter {value!r} cannot be passed to a wrapper child: "
        f"{module}.{type(value).__qualname__} has no source form"
    )


def param_statement(param: tuple[Any, ...]) -> str:
    """Child statements that rebuild param after the benchmark module loads."""
    if _repr_evaluates(param):
        return f"_param = {tuple(param)!r}\n"

    needs = _ParamNeeds()
    expr = _encode_param_value(tuple(param), needs)
    lines: list[str] = []
    if needs.numpy:
        lines.append("import numpy\n")
    if needs.argpack_module is not None:
        lines.append(
            f"_ArgPack = getattr(importlib.import_module({needs.argpack_module!r}), "
            '"ArgPack")\n'
        )
    lines.append(f"_param = {expr}\n")
    return "".join(lines)


def _adapt_skips(wrapper: ModuleType) -> None:
    from asv_runner.benchmarks.mark import SkipNotImplemented

    base = wrapper.WrapperBenchmark
    original = base.run_child

    def run_child(self: Any, *param: Any) -> Any:
        try:
            return original(self, *param)
        except RuntimeError as exc:
            text = str(exc)
            if "wrapper subprocess exited" not in text:
                raise
            reason = child_skip_reason(text)
            if reason is None:
                raise
            raise SkipNotImplemented(reason) from exc

    run_child.__doc__ = original.__doc__
    base.run_child = run_child


def _restore_run(base: type) -> None:
    if "run" not in base.__dict__:
        def run(self: Any, *param: Any) -> float:
            proc = self.run_child(*param)
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError(f"{self.name}: wrapper subprocess produced no stdout")
            return self.collect(lines[-1])

        base.run = run


def _adapt_params(wrapper: ModuleType) -> None:
    original = wrapper.child_call_source

    def child_call_source(
        func: Any,
        param: tuple[Any, ...] = (),
        path: list[str] | None = None,
        capture: str | None = None,
    ) -> str:
        values = tuple(param)
        source = original(func, (), path=path, capture=capture)
        module = getattr(func, "__module__", None)
        imported = f"_obj = importlib.import_module({module!r})\n"
        statement = param_statement(values)
        if _EMPTY_PARAM + imported in source:
            return source.replace(_EMPTY_PARAM + imported, imported + statement, 1)
        if imported + _EMPTY_PARAM in source:
            return source.replace(imported + _EMPTY_PARAM, imported + statement, 1)
        raise RuntimeError("The wrapper child source has no parameter assignment.")

    child_call_source.__doc__ = original.__doc__
    wrapper.child_call_source = child_call_source
    global _PARAM_SOURCE
    _PARAM_SOURCE = child_call_source
    package = sys.modules.get("asv_hpc_kit")
    if package is not None and getattr(package, "child_call_source", None) is original:
        package.child_call_source = child_call_source


def region_library() -> Path:
    """The shared library that toggles Cachegrind instrumentation."""
    raw = os.environ.get("ASV_NUMPY_CACHEGRIND_REGION", "").strip()
    return Path(raw) if raw else _REGION_LIBRARY


def _configured_results_dir(root: Path) -> Path | None:
    conf_path = root / "asv.conf.json"
    if not conf_path.is_file():
        return None
    try:
        conf = json.loads(conf_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(conf, dict):
        return None
    configured = str(conf.get("results_dir", "")).strip()
    if not configured:
        return None
    path = Path(configured)
    if not path.is_absolute():
        path = root / path
    return path


def _results_dir() -> Path:
    raw = os.environ.get("ASV_NUMPY_RESULTS_DIR", "").strip()
    if raw:
        return Path(raw)
    conf_dir = os.environ.get("ASV_CONF_DIR", "").strip()
    root = Path(conf_dir) if conf_dir else Path(__file__).resolve().parents[1]
    configured = _configured_results_dir(root)
    if configured is not None and configured.name == "body":
        return configured
    if configured is not None:
        return configured / "body"
    return root / "asv_outputs" / "results" / "body"


def _result_filename(commit: str, env_name: str) -> str:
    # asv stores an env name of 128 characters or more as an md5 hash.
    if env_name and len(env_name) >= 128:
        digest = hashlib.md5(env_name.encode("utf-8")).hexdigest()
        env_name = "env-" + digest
    return f"{commit[:8]}-{env_name}.json"


def body_scope_path(result_file: Path) -> Path:
    return result_file.with_name(result_file.stem + ".body-scope.json")


def _measurement_machine(root: Path) -> str:
    raw = os.environ.get("ASV_NUMPY_MACHINE", "").strip()
    if raw:
        return raw
    found = sorted(
        path.parent.name
        for path in root.glob("*/machine.json")
        if path.is_file()
    )
    if len(found) == 1:
        return found[0]
    return ""


def _record_body_scope(name: str, value: float) -> None:
    """Record one body-only count beside that run's result file."""
    commit = os.environ.get("ASV_COMMIT", "").strip()
    env_name = os.environ.get("ASV_ENV_NAME", "").strip()
    if not commit or not env_name or not name or not math.isfinite(value):
        raise RuntimeError(
            "The body-only Cachegrind count has no commit, environment, or finite value."
        )
    root = _results_dir()
    machine = _measurement_machine(root)
    if not machine:
        raise RuntimeError(
            "The body-only Cachegrind count has no machine. "
            "Run asv --config asv-body.conf.json machine."
        )
    result_file = root / machine / _result_filename(commit, env_name)
    sidecar = body_scope_path(result_file)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "commit_hash": commit,
        "env_name": env_name,
        "results": {},
    }
    if sidecar.is_file():
        try:
            loaded = json.loads(sidecar.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"The body-scope record {sidecar} is not valid JSON."
            ) from exc
        if (
            isinstance(loaded, dict)
            and loaded.get("commit_hash") == commit
            and loaded.get("env_name") == env_name
        ):
            data = loaded
    rows = data.setdefault("results", {})
    if not isinstance(rows, dict):
        rows = {}
        data["results"] = rows
    recorded = rows.setdefault(name, [])
    if not isinstance(recorded, list):
        recorded = []
        rows[name] = recorded
    if value not in recorded:
        recorded.append(value)
    payload = json.dumps(data, sort_keys=True) + "\n"
    temporary = sidecar.with_name(f"{sidecar.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, sidecar)
    finally:
        temporary.unlink(missing_ok=True)


def body_only_source(source: str, library: Path) -> str:
    """Return child source that counts only the benchmark body.

    Instrumentation stays off until the benchmark call.
    The library load, the module import, and setup stay uncounted.
    ``START`` does not reset a counter that is already running, so the
    child also needs ``--instr-at-start=no``.
    """
    if not source.endswith(_BODY_CALL):
        raise RuntimeError(
            "The wrapper child source does not end with the benchmark call."
        )
    prelude = (
        "import ctypes as _ctypes\n"
        f"_cg = _ctypes.CDLL({str(library)!r})\n"
        "_cg_start = _cg.asv_numpy_cachegrind_start\n"
        "_cg_stop = _cg.asv_numpy_cachegrind_stop\n"
        "_cg_start.restype = None\n"
        "_cg_stop.restype = None\n"
    )
    before = source[: -len(_BODY_CALL)]
    return prelude + before + _BODY_REGION


def strip_benchmark_call(source: str) -> str:
    """Drop the benchmark call so a baseline counts the child without it."""
    if source.endswith(_BODY_REGION):
        source = source[: -len(_BODY_REGION)]
        kept = [
            line
            for line in source.splitlines(keepends=True)
            if "_cg" not in line and "_ctypes" not in line
        ]
        return "".join(kept)
    if source.endswith(_BODY_CALL):
        return source[: -len(_BODY_CALL)]
    raise RuntimeError(
        "The wrapper child source does not end with the benchmark call."
    )


def child_source_without_body(
    func: Any, param: tuple[Any, ...] = ()
) -> str:
    """The wrapper child of func with the benchmark call left out."""
    adapt_installed_wrapper()
    source_fn = _PARAM_SOURCE
    if source_fn is None:
        wrapper = importlib.import_module("asv_hpc_kit.wrapper")
        source_fn = wrapper.child_call_source
    return strip_benchmark_call(source_fn(func, param))


def _with_instr_off(argv: list[str]) -> list[str]:
    """Start Cachegrind with instrumentation off.

    ``CACHEGRIND_START_INSTRUMENTATION`` does not clear a count that
    already includes interpreter startup.
    """
    kept = [arg for arg in argv if not arg.startswith("--instr-at-start=")]
    flag = "--instr-at-start=no"
    for index, arg in enumerate(kept):
        if Path(arg).name == "valgrind":
            kept.insert(index + 1, flag)
            return kept
    kept.insert(0, flag)
    return kept


def _adapt_body(wrapper: ModuleType) -> None:
    """Count Cachegrind instructions only around the benchmark call."""
    global _BODY_HOOKED
    if _BODY_HOOKED:
        return
    try:
        counts = importlib.import_module("asv_bench_valgrind.benchmarks.counts")
    except ImportError:
        original_kit_run = wrapper.WrapperBenchmark.run

        def kit_run(self: Any, *param: Any) -> float:
            if "cachegrind_" in str(getattr(self, "name", "")):
                raise RuntimeError(
                    "The Cachegrind plugin is missing, so the benchmark body cannot be counted."
                )
            return original_kit_run(self, *param)

        kit_run.__doc__ = original_kit_run.__doc__
        wrapper.WrapperBenchmark.run = kit_run
        _BODY_HOOKED = True
        return
    base = counts._CachegrindBenchmark
    original_argv = base.valgrind_argv
    original_run = base.run

    def child_source(self: Any, *param: Any) -> str:
        source = wrapper.child_call_source(self.func, param)
        library = region_library()
        if not library.is_file():
            raise RuntimeError(
                "The Cachegrind region library is missing. "
                "Build it with scripts/install_measure_plugins.py."
            )
        return body_only_source(source, library)

    child_source.__doc__ = base.child_source.__doc__
    base.child_source = child_source

    def valgrind_argv(self: Any) -> list[str]:
        return _with_instr_off(list(original_argv(self)))

    valgrind_argv.__doc__ = original_argv.__doc__
    base.valgrind_argv = valgrind_argv

    def run(self: Any, *param: Any) -> float:
        value = original_run(self, *param)
        _record_body_scope(str(self.name), float(value))
        return value

    run.__doc__ = original_run.__doc__
    base.run = run
    _BODY_HOOKED = True


def adapt_installed_wrapper() -> bool:
    """Adapt the installed asv-hpc-kit wrapper when it lacks these fixes.

    Returns True when the wrapper is present, whether or not it was changed.
    """
    try:
        wrapper = importlib.import_module("asv_hpc_kit.wrapper")
    except ImportError:
        return False
    if not getattr(wrapper, _ADAPTER_MARK, False):
        _restore_run(wrapper.WrapperBenchmark)
        if not hasattr(wrapper, "child_skip_reason"):
            _adapt_skips(wrapper)
        if not hasattr(wrapper, "_param_statement"):
            _adapt_params(wrapper)
        setattr(wrapper, _ADAPTER_MARK, True)
    _adapt_body(wrapper)
    return True
