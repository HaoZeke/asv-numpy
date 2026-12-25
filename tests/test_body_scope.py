"""Body-scope records keep earlier counts when a later write or replacement fails."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.cachegrind_wrapper import _record_body_scope

_COMMIT = "a" * 40


def _env(root: Path) -> dict[str, str]:
    return {
        "ASV_COMMIT": _COMMIT,
        "ASV_ENV_NAME": "py",
        "ASV_NUMPY_RESULTS_DIR": str(root),
        "ASV_NUMPY_MACHINE": "cachegrind",
    }


def _sidecar(root: Path) -> Path:
    return root / "cachegrind" / f"{_COMMIT[:8]}-py.body-scope.json"


class TestBodyScope(unittest.TestCase):
    def test_records_stay_and_a_torn_file_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = _env(root)
            with patch.dict(os.environ, env):
                _record_body_scope("bench.one", 1.0)
                _record_body_scope("bench.two", 2.0)
            sidecar = _sidecar(root)
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(data["results"]["bench.one"], [1.0])
            self.assertEqual(data["results"]["bench.two"], [2.0])
            self.assertEqual(list(sidecar.parent.glob("*.tmp")), [])
            sidecar.write_text("{", encoding="utf-8")
            with patch.dict(os.environ, env), self.assertRaises(RuntimeError):
                _record_body_scope("bench.three", 3.0)
            self.assertEqual(sidecar.read_text(encoding="utf-8"), "{")

    def test_a_failed_write_leaves_no_temporary_file(self) -> None:
        real_write = Path.write_text
        created: list[Path] = []

        def write_then_fail(path: Path, *args: object, **kwargs: object) -> int:
            written = real_write(path, *args, **kwargs)
            if not path.name.endswith(".tmp"):
                return written
            if not path.is_file() or path.stat().st_size == 0:
                raise AssertionError("the temporary file was not created")
            created.append(path)
            raise OSError("write failed")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = _env(root)
            sidecar = _sidecar(root)
            with patch.dict(os.environ, env):
                _record_body_scope("bench.one", 1.0)
            before = sidecar.read_text(encoding="utf-8")
            with (
                patch.dict(os.environ, env),
                patch(
                    "benchmarks.cachegrind_wrapper.Path.write_text",
                    write_then_fail,
                ),
                self.assertRaises(OSError),
            ):
                _record_body_scope("bench.two", 2.0)
            self.assertEqual(len(created), 1)
            self.assertFalse(created[0].exists())
            self.assertEqual(list(sidecar.parent.glob("*.tmp")), [])
            self.assertEqual(sidecar.read_text(encoding="utf-8"), before)

    def test_a_failed_replace_leaves_no_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = _env(root)
            sidecar = _sidecar(root)
            seen: list[Path] = []

            def replace_then_fail(
                src: str | os.PathLike[str], dst: str | os.PathLike[str]
            ) -> None:
                source = Path(src)
                if not source.is_file() or source.stat().st_size == 0:
                    raise AssertionError("os.replace ran before the temporary file existed")
                if Path(dst) != sidecar:
                    raise AssertionError("os.replace did not target the body-scope record")
                seen.append(source)
                raise OSError("replace failed")

            with patch.dict(os.environ, env):
                _record_body_scope("bench.one", 1.0)
            before = sidecar.read_text(encoding="utf-8")
            with (
                patch.dict(os.environ, env),
                patch(
                    "benchmarks.cachegrind_wrapper.os.replace",
                    replace_then_fail,
                ),
                self.assertRaises(OSError),
            ):
                _record_body_scope("bench.two", 2.0)
            self.assertEqual(len(seen), 1)
            self.assertTrue(seen[0].name.endswith(".tmp"))
            self.assertFalse(seen[0].exists())
            self.assertEqual(list(sidecar.parent.glob("*.tmp")), [])
            self.assertEqual(sidecar.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
