"""Focused unit tests for the benchmark refresh scripts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts import (
    gen_cachegrind_suite,
    gen_tag_commits,
    install_measure_plugins,
    publish_site,
    sync_results,
)


class TestRefresh(unittest.TestCase):
    def test_generated_suite_is_current(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(gen_cachegrind_suite.main(["--root", str(root), "--check"]), 0)

    def test_plugin_specs_validation(self) -> None:
        self.assertIsNone(install_measure_plugins.resolve_specs({}))
        with self.assertRaises(install_measure_plugins.SpecError):
            install_measure_plugins.resolve_specs({"ASV_HPC_KIT_SPEC": "pkg"})
        self.assertEqual(
            install_measure_plugins.resolve_specs(
                {"ASV_HPC_KIT_SPEC": "kit", "ASV_BENCH_VALGRIND_SPEC": "vg"}
            ),
            ("kit", "vg"),
        )

    def test_sync_dry_run_and_missing_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample.json").write_text("{}", encoding="utf-8")
            rc = sync_results.main(
                [
                    "push",
                    "--repo-id",
                    "owner/ds",
                    "--revision",
                    "main",
                    "--results-dir",
                    str(root),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

    def test_stable_tag_filter(self) -> None:
        self.assertTrue(gen_tag_commits.is_stable("v2.5.5"))
        self.assertTrue(gen_tag_commits.is_stable("v1.10.0.post2"))
        self.assertFalse(gen_tag_commits.is_stable("v2.6.0rc1"))
        self.assertFalse(gen_tag_commits.is_stable("v1.25.0.dev0"))

    def test_antics_insertion_idempotent(self) -> None:
        html = "<html><head><title>x</title></head><body></body></html>"
        once = publish_site.insert_antics(html)
        twice = publish_site.insert_antics(once)
        self.assertEqual(once, twice)
        self.assertEqual(once.count(publish_site.ANTICS_SNIPPET), 1)


if __name__ == "__main__":
    unittest.main()
