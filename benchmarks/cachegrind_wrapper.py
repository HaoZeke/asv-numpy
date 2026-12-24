"""Adapt an installed Cachegrind wrapper for NumPy parameters and skips.

The measurement wrapper comes from the asv-hpc-kit plugin.
This module adds two behaviours to that installed wrapper when it lacks them.
A child that declines its parameters is recorded as a skipped row.
NumPy parameters are rebuilt in the child after the benchmark module loads.
"""

from __future__ import annotations

import importlib
import re
import sys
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
    """True when the tuple's repr evaluates with only builtins."""
    try:
        literal = repr(tuple(param))
        compile(literal, "<param>", "eval")
        eval(literal, {"__builtins__": __builtins__}, {})
    except Exception:
        return False
    return True


class _ParamNeeds:
    """Support bindings the child must define before it rebuilds a parameter."""

    def __init__(self) -> None:
        self.numpy = False
        self.argpack_module: str | None = None


def _plain_literal(value: Any) -> str | None:
    """Repr of a value that evaluates with builtins, or a nan or inf float."""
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
    """Python expression that rebuilds value in the wrapper child."""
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
    """Record a child that declines its parameters as a skipped row."""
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
    """Keep WrapperBenchmark.run a method of the wrapper class."""
    if "run" not in base.__dict__:
        def run(self: Any, *param: Any) -> float:
            proc = self.run_child(*param)
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError(f"{self.name}: wrapper subprocess produced no stdout")
            return self.collect(lines[-1])

        base.run = run


def _adapt_params(wrapper: ModuleType) -> None:
    """Rebuild NumPy parameters after the child imports the benchmark module."""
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
    package = sys.modules.get("asv_hpc_kit")
    if package is not None and getattr(package, "child_call_source", None) is original:
        package.child_call_source = child_call_source


def adapt_installed_wrapper() -> bool:
    """Adapt the installed asv-hpc-kit wrapper when it lacks these fixes.

    Returns True when the wrapper is present, whether or not it was changed.
    """
    try:
        wrapper = importlib.import_module("asv_hpc_kit.wrapper")
    except ImportError:
        return False
    if getattr(wrapper, _ADAPTER_MARK, False):
        return True
    _restore_run(wrapper.WrapperBenchmark)
    if not hasattr(wrapper, "child_skip_reason"):
        _adapt_skips(wrapper)
    if not hasattr(wrapper, "_param_statement"):
        _adapt_params(wrapper)
    setattr(wrapper, _ADAPTER_MARK, True)
    return True
