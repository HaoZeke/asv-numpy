"""The publish workflow ships the dataset named in results-store.json."""

from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TestPublishPin(unittest.TestCase):
    def test_publish_run_passes_the_pinned_dataset(self) -> None:
        workflow = (ROOT / ".github" / "workflows" / "publish.yml").read_text(
            encoding="utf-8"
        )
        store = json.loads((ROOT / "results-store.json").read_text(encoding="utf-8"))
        self.assertEqual(len(store["revision"]), 40)
        self.assertIn(
            'python scripts/sync_results.py pull --revision "${HF_RESULTS_PUSH_REVISION}"',
            workflow,
        )
        self.assertIn(
            'python scripts/sync_results.py pull --repo-id "${pin_repo}" '
            '--revision "${pin_rev}" \\\n'
            '              --path-in-repo "${pin_path}" --results-dir asv_outputs/results',
            workflow,
        )
        self.assertIn('["path_in_repo"]', workflow)
        self.assertNotIn("python scripts/sync_results.py pull\n", workflow)
        self.assertIn('open("results-store.json")', workflow)


if __name__ == "__main__":
    unittest.main()
