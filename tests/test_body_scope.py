"""Body-scope records keep earlier counts when a later write fails."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.cachegrind_wrapper import _record_body_scope


class TestBodyScope(unittest.TestCase):
    def test_records_stay_and_a_torn_file_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            commit = "a" * 40
            env = {
                "ASV_COMMIT": commit,
                "ASV_ENV_NAME": "py",
                "ASV_NUMPY_RESULTS_DIR": str(root),
                "ASV_NUMPY_MACHINE": "cachegrind",
            }
            with patch.dict(os.environ, env):
                _record_body_scope("bench.one", 1.0)
                _record_body_scope("bench.two", 2.0)
            sidecar = root / "cachegrind" / f"{commit[:8]}-py.body-scope.json"
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(data["results"]["bench.one"], [1.0])
            self.assertEqual(data["results"]["bench.two"], [2.0])
            self.assertEqual(list(sidecar.parent.glob("*.tmp")), [])
            sidecar.write_text("{", encoding="utf-8")
            with patch.dict(os.environ, env):
                with self.assertRaises(RuntimeError):
                    _record_body_scope("bench.three", 3.0)
            self.assertEqual(sidecar.read_text(encoding="utf-8"), "{")


if __name__ == "__main__":
    unittest.main()
