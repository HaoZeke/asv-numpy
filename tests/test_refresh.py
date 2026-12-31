from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import httpx2
from huggingface_hub import HfApi
from huggingface_hub.hf_api import HfApi as HubApi
from huggingface_hub.hf_api import RepoFile

from benchmarks.cachegrind_loader import install
from scripts import (
    gen_cachegrind_suite,
    gen_tag_commits,
    install_measure_plugins,
    publish_site,
    sync_results,
)


def _fetch_empty_results(**kwargs: object) -> None:
    (Path(str(kwargs["local_dir"])) / "results").mkdir(parents=True, exist_ok=True)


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

    def test_plugin_install_failure_hides_requirement(self) -> None:
        marker = "git+https://dummyuser:dummymarker@127.0.0.1/x.git"
        err = install_measure_plugins.subprocess.CalledProcessError(
            1, [sys.executable, "-m", "pip", "install", marker]
        )
        buf = io.StringIO()
        env = {
            "ASV_HPC_KIT_SPEC": marker,
            "ASV_BENCH_VALGRIND_SPEC": marker,
        }
        with patch.object(install_measure_plugins.subprocess, "run", side_effect=err):
            with patch.dict(install_measure_plugins.os.environ, env):
                with redirect_stderr(buf):
                    code = install_measure_plugins.main()
        text = buf.getvalue()
        self.assertEqual(code, 1)
        self.assertNotIn(marker, text)
        self.assertIn("pip install failed for a measurement plugin.", text)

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

    def test_push_refuses_a_moved_dataset_branch(self) -> None:
        pinned = sync_results.store_config()["revision"]
        env = {"HF_TOKEN": "dummy", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sample.json").write_text("{}", encoding="utf-8")
            argv = ["push", "--results-dir", tmp]
            for head, code in ((pinned, 0), ("f" * 40, 2)):
                with patch.object(sync_results, "HfApi") as api, patch.dict(
                    sync_results.os.environ, env
                ), redirect_stderr(io.StringIO()):
                    api.return_value.repo_info.return_value.sha = head
                    self.assertEqual(sync_results.main(argv), code)
                upload = api.return_value.upload_folder
                if code == 0:
                    self.assertEqual(upload.call_args.kwargs["parent_commit"], pinned)
                else:
                    upload.assert_not_called()

    def test_pull_branch_records_resolved_sha_for_guarded_push(self) -> None:
        first_head = "a" * 40
        pushed_head = "b" * 40
        moved_head = "c" * 40
        env = {"HF_TOKEN": "dummy", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp) / "results"
            results_dir.mkdir()
            (results_dir / "sample.json").write_text("{}", encoding="utf-8")
            with patch.object(sync_results, "HfApi") as api, patch.object(
                sync_results, "snapshot_download", side_effect=_fetch_empty_results
            ) as download, patch.dict(sync_results.os.environ, env):
                api.return_value.repo_info.return_value.sha = first_head
                rc = sync_results.main(
                    ["pull", "--revision", "main", "--results-dir", str(results_dir)]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(download.call_args.kwargs["revision"], first_head)
            self.assertEqual(
                sync_results.iter_result_files(results_dir),
                [results_dir / "sample.json"],
            )
            with patch.object(sync_results, "HfApi") as api, patch.dict(
                sync_results.os.environ, env
            ):
                api.return_value.repo_info.return_value.sha = first_head
                api.return_value.upload_folder.return_value.oid = pushed_head
                rc = sync_results.main(["push", "--results-dir", str(results_dir)])
            self.assertEqual(rc, 0)
            self.assertEqual(
                api.return_value.upload_folder.call_args.kwargs["parent_commit"],
                first_head,
            )
            with patch.object(sync_results, "HfApi") as api, patch.dict(
                sync_results.os.environ, env
            ), redirect_stderr(io.StringIO()):
                api.return_value.repo_info.return_value.sha = moved_head
                rc = sync_results.main(["push", "--results-dir", str(results_dir)])
            self.assertEqual(rc, 2)
            api.return_value.upload_folder.assert_not_called()

    def test_push_refuses_after_a_failed_pull(self) -> None:
        pinned = sync_results.store_config()["revision"]
        older = "b" * 40
        env = {"HF_TOKEN": "dummy", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp) / "results"
            row = results_dir / "sample.json"
            unpushed = results_dir / "local.json"
            results_dir.mkdir()
            row.write_text("pinned", encoding="utf-8")
            unpushed.write_text("local", encoding="utf-8")
            sync_results._write_pulled_revision(results_dir, pinned)

            def partial_download(**kwargs: object) -> None:
                row.write_text("older", encoding="utf-8")
                raise OSError("connection reset")

            err = io.StringIO()
            with patch.object(sync_results, "HfApi") as api, patch.object(
                sync_results, "snapshot_download", side_effect=partial_download
            ), patch.dict(sync_results.os.environ, env), redirect_stderr(err):
                api.return_value.repo_info.return_value.sha = older
                self.assertEqual(
                    sync_results.main(
                        ["pull", "--revision", older, "--results-dir", str(results_dir)]
                    ),
                    2,
                )
            self.assertNotIn("Traceback", err.getvalue())
            self.assertEqual(
                sync_results._read_pulled_revision(results_dir),
                sync_results.INCOMPLETE_PULL,
            )
            with patch.object(sync_results, "HfApi") as api, patch.dict(
                sync_results.os.environ, env
            ), redirect_stderr(io.StringIO()):
                api.return_value.repo_info.return_value.sha = pinned
                rc = sync_results.main(["push", "--results-dir", str(results_dir)])
            self.assertEqual(rc, 2)
            api.return_value.upload_folder.assert_not_called()

            with patch.object(sync_results, "HfApi") as api, patch.object(
                sync_results, "snapshot_download", side_effect=_fetch_empty_results
            ), patch.dict(sync_results.os.environ, env):
                api.return_value.repo_info.return_value.sha = pinned
                self.assertEqual(
                    sync_results.main(
                        ["pull", "--revision", "main", "--results-dir", str(results_dir)]
                    ),
                    0,
                )
            self.assertEqual(unpushed.read_text(encoding="utf-8"), "local")
            self.assertEqual(sync_results._read_pulled_revision(results_dir), pinned)

    def test_pull_does_not_record_sha_when_the_snapshot_listing_fails(self) -> None:
        pinned = sync_results.store_config()["revision"]
        requested = "c" * 40
        env = {"HF_TOKEN": "dummy", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            results.mkdir()
            sample = results / "sample.json"
            local = results / "local.json"
            sample.write_text("old", encoding="utf-8")
            local.write_text("keep", encoding="utf-8")
            sync_results._write_pulled_revision(results, pinned)
            err = io.StringIO()
            with patch.object(sync_results, "HfApi") as api, patch.object(
                HubApi,
                "list_repo_tree",
                side_effect=httpx2.ConnectError("tree listing failed"),
            ), patch.dict(sync_results.os.environ, env), redirect_stderr(err):
                api.return_value.repo_info.return_value.sha = requested
                rc = sync_results.main(
                    ["pull", "--revision", requested, "--results-dir", str(results)]
                )
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", err.getvalue())
            self.assertEqual(sample.read_text(encoding="utf-8"), "old")
            self.assertEqual(local.read_text(encoding="utf-8"), "keep")
            self.assertEqual(
                sync_results._read_pulled_revision(results),
                sync_results.INCOMPLETE_PULL,
            )
            with patch.object(sync_results, "HfApi") as api, patch.dict(
                sync_results.os.environ, env
            ), redirect_stderr(io.StringIO()):
                api.return_value.repo_info.return_value.sha = pinned
                rc = sync_results.main(["push", "--results-dir", str(results)])
            self.assertEqual(rc, 2)
            api.return_value.upload_folder.assert_not_called()

    def test_pull_does_not_record_sha_when_file_metadata_fails(self) -> None:
        pinned = sync_results.store_config()["revision"]
        requested = "e" * 40
        env = {"HF_TOKEN": "dummy", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            results.mkdir()
            sample = results / "benchmarks.json"
            local = results / "local.json"
            sample.write_text("old", encoding="utf-8")
            local.write_text("keep", encoding="utf-8")
            sync_results._write_pulled_revision(results, pinned)

            def listing(*args: object, **kwargs: object):
                yield RepoFile(path="results/benchmarks.json", size=3, oid="a" * 40)

            err = io.StringIO()
            with patch.object(sync_results, "HfApi") as api, patch.object(
                HubApi, "list_repo_tree", side_effect=listing
            ), patch(
                "huggingface_hub.file_download.get_hf_file_metadata",
                side_effect=httpx2.ConnectError("metadata failed"),
            ), patch.dict(sync_results.os.environ, env), redirect_stderr(err):
                api.return_value.repo_info.return_value.sha = requested
                rc = sync_results.main(
                    ["pull", "--revision", requested, "--results-dir", str(results)]
                )
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", err.getvalue())
            self.assertEqual(sample.read_text(encoding="utf-8"), "old")
            self.assertEqual(local.read_text(encoding="utf-8"), "keep")
            self.assertEqual(
                sync_results._read_pulled_revision(results),
                sync_results.INCOMPLETE_PULL,
            )

    def test_pull_overlays_fetched_files_and_keeps_local_ones(self) -> None:
        fetched = "d" * 40
        env = {"HF_TOKEN": "", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            results.mkdir()
            (results / "sample.json").write_text("old", encoding="utf-8")
            (results / "local.json").write_text("keep", encoding="utf-8")
            seen: dict[str, Path] = {}

            def fetch(**kwargs: object) -> None:
                self.assertEqual(
                    sync_results._read_pulled_revision(results),
                    sync_results.INCOMPLETE_PULL,
                )
                local_dir = Path(str(kwargs["local_dir"]))
                seen["local_dir"] = local_dir
                root = local_dir / "results"
                root.mkdir(parents=True, exist_ok=True)
                (root / "payload.json").write_text("new", encoding="utf-8")
                (root / "sample.json").symlink_to("payload.json")

            with patch.object(sync_results, "HfApi") as api, patch.object(
                sync_results, "snapshot_download", side_effect=fetch
            ), patch.dict(sync_results.os.environ, env):
                api.return_value.repo_info.return_value.sha = fetched
                self.assertEqual(
                    sync_results.main(
                        ["pull", "--revision", "main", "--results-dir", str(results)]
                    ),
                    0,
                )
            self.assertNotEqual(seen["local_dir"].resolve(), results.parent.resolve())
            sample = results / "sample.json"
            self.assertEqual(sample.read_text(encoding="utf-8"), "new")
            self.assertFalse(sample.is_symlink())
            self.assertEqual((results / "payload.json").read_text(encoding="utf-8"), "new")
            self.assertEqual((results / "local.json").read_text(encoding="utf-8"), "keep")
            self.assertEqual(sync_results._read_pulled_revision(results), fetched)

    def test_pull_rejects_a_snapshot_without_the_results_directory(self) -> None:
        pinned = sync_results.store_config()["revision"]
        requested = "f" * 40
        env = {"HF_TOKEN": "", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results"
            results.mkdir()
            sample = results / "sample.json"
            local = results / "local.json"
            sample.write_text("old", encoding="utf-8")
            local.write_text("keep", encoding="utf-8")
            sync_results._write_pulled_revision(results, pinned)

            def fetch(**kwargs: object) -> None:
                self.assertEqual(
                    sync_results._read_pulled_revision(results),
                    sync_results.INCOMPLETE_PULL,
                )
                local_dir = Path(str(kwargs["local_dir"]))
                self.assertNotEqual(local_dir.resolve(), results.resolve())
                (local_dir / "readme.txt").write_text("no results", encoding="utf-8")

            err = io.StringIO()
            with patch.object(sync_results, "HfApi") as api, patch.object(
                sync_results, "snapshot_download", side_effect=fetch
            ), patch.dict(sync_results.os.environ, env), redirect_stderr(err):
                api.return_value.repo_info.return_value.sha = requested
                rc = sync_results.main(
                    ["pull", "--revision", requested, "--results-dir", str(results)]
                )
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", err.getvalue())
            self.assertIn("results", err.getvalue())
            self.assertEqual(sample.read_text(encoding="utf-8"), "old")
            self.assertEqual(local.read_text(encoding="utf-8"), "keep")
            self.assertEqual(
                sync_results._read_pulled_revision(results),
                sync_results.INCOMPLETE_PULL,
            )

    def test_pull_replaces_a_destination_directory_symlink(self) -> None:
        fetched = "a" * 40
        env = {"HF_TOKEN": "", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside"
            outside.mkdir()
            leaked = outside / "a.json"
            leaked.write_text("outside", encoding="utf-8")
            results = root / "results"
            results.mkdir()
            (results / "local.json").write_text("keep", encoding="utf-8")
            (results / "sub").symlink_to(outside, target_is_directory=True)

            def fetch(**kwargs: object) -> None:
                local_dir = Path(str(kwargs["local_dir"]))
                got = local_dir / "results" / "sub"
                got.mkdir(parents=True)
                (got / "a.json").write_text("fetched", encoding="utf-8")

            with patch.object(sync_results, "HfApi") as api, patch.object(
                sync_results, "snapshot_download", side_effect=fetch
            ), patch.dict(sync_results.os.environ, env):
                api.return_value.repo_info.return_value.sha = fetched
                self.assertEqual(
                    sync_results.main(
                        ["pull", "--revision", "main", "--results-dir", str(results)]
                    ),
                    0,
                )
            placed = results / "sub" / "a.json"
            self.assertEqual(leaked.read_text(encoding="utf-8"), "outside")
            self.assertFalse((results / "sub").is_symlink())
            self.assertEqual(placed.read_text(encoding="utf-8"), "fetched")
            self.assertFalse(placed.is_symlink())
            self.assertTrue(placed.resolve().is_relative_to(results.resolve()))
            self.assertEqual((results / "local.json").read_text(encoding="utf-8"), "keep")
            self.assertEqual(sync_results._read_pulled_revision(results), fetched)

    def test_pull_keeps_the_marker_off_a_cache_symlink(self) -> None:
        fetched = "b" * 40
        env = {"HF_TOKEN": "", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside"
            outside.mkdir()
            leaked = outside / "pulled-revision"
            leaked.write_text("outside\n", encoding="utf-8")
            (outside / "note.txt").write_text("keep", encoding="utf-8")
            results = root / "results"
            results.mkdir()
            (results / "sample.json").write_text("old", encoding="utf-8")
            (results / ".cache").symlink_to(outside, target_is_directory=True)

            def fetch(**kwargs: object) -> None:
                self.assertEqual(leaked.read_text(encoding="utf-8"), "outside\n")
                self.assertFalse((results / ".cache").is_symlink())
                marker = results / ".cache" / "pulled-revision"
                self.assertFalse(marker.is_symlink())
                self.assertTrue(marker.resolve().is_relative_to(results.resolve()))
                self.assertEqual(
                    sync_results._read_pulled_revision(results),
                    sync_results.INCOMPLETE_PULL,
                )
                local_dir = Path(str(kwargs["local_dir"]))
                got = local_dir / "results"
                got.mkdir()
                (got / "sample.json").write_text("new", encoding="utf-8")

            with patch.object(sync_results, "HfApi") as api, patch.object(
                sync_results, "snapshot_download", side_effect=fetch
            ), patch.dict(sync_results.os.environ, env):
                api.return_value.repo_info.return_value.sha = fetched
                self.assertEqual(
                    sync_results.main(
                        ["pull", "--revision", "main", "--results-dir", str(results)]
                    ),
                    0,
                )
            marker = results / ".cache" / "pulled-revision"
            self.assertEqual(leaked.read_text(encoding="utf-8"), "outside\n")
            self.assertEqual((outside / "note.txt").read_text(encoding="utf-8"), "keep")
            self.assertFalse((results / ".cache").is_symlink())
            self.assertFalse(marker.is_symlink())
            self.assertEqual(marker.read_text(encoding="utf-8"), fetched + "\n")
            self.assertTrue(marker.resolve().is_relative_to(results.resolve()))
            self.assertEqual((results / "sample.json").read_text(encoding="utf-8"), "new")

    def test_pull_keeps_the_marker_off_a_pulled_revision_symlink(self) -> None:
        fetched = "c" * 40
        env = {"HF_TOKEN": "", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside-marker"
            outside.write_text("outside\n", encoding="utf-8")
            results = root / "results"
            results.mkdir()
            cache = results / ".cache"
            cache.mkdir()
            (cache / "pulled-revision").symlink_to(outside)
            (results / "sample.json").write_text("old", encoding="utf-8")

            def fetch(**kwargs: object) -> None:
                self.assertEqual(outside.read_text(encoding="utf-8"), "outside\n")
                marker = cache / "pulled-revision"
                self.assertFalse(marker.is_symlink())
                self.assertEqual(marker.read_text(encoding="utf-8"), "incomplete\n")
                self.assertTrue(marker.resolve().is_relative_to(results.resolve()))
                local_dir = Path(str(kwargs["local_dir"]))
                got = local_dir / "results"
                got.mkdir()
                (got / "sample.json").write_text("new", encoding="utf-8")

            with patch.object(sync_results, "HfApi") as api, patch.object(
                sync_results, "snapshot_download", side_effect=fetch
            ), patch.dict(sync_results.os.environ, env):
                api.return_value.repo_info.return_value.sha = fetched
                self.assertEqual(
                    sync_results.main(
                        ["pull", "--revision", "main", "--results-dir", str(results)]
                    ),
                    0,
                )
            marker = cache / "pulled-revision"
            self.assertEqual(outside.read_text(encoding="utf-8"), "outside\n")
            self.assertFalse(marker.is_symlink())
            self.assertEqual(marker.read_text(encoding="utf-8"), fetched + "\n")
            self.assertTrue(marker.resolve().is_relative_to(results.resolve()))
            self.assertEqual((results / "sample.json").read_text(encoding="utf-8"), "new")

    def test_upload_omits_the_pulled_revision_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample.json").write_text("{}", encoding="utf-8")
            sync_results._write_pulled_revision(root, "a" * 40)
            ops = HfApi()._prepare_upload_folder_additions(
                root,
                "results",
                ignore_patterns=list(sync_results.UPLOAD_IGNORE),
            )
            self.assertEqual([op.path_in_repo for op in ops], ["results/sample.json"])

    def test_push_refuses_a_branch_that_only_shares_a_prefix(self) -> None:
        prefix = "ab58ca7"
        pulled = prefix + ("1" * 33)
        moved = prefix + ("0" * 33)
        env = {"HF_TOKEN": "dummy", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            (results / "sample.json").write_text("{}", encoding="utf-8")
            sync_results._write_pulled_revision(results, pulled)
            self.assertTrue(pulled.startswith(prefix))
            self.assertTrue(moved.startswith(prefix))
            self.assertNotEqual(moved, pulled)
            with patch.object(sync_results, "HfApi") as api, patch.dict(
                sync_results.os.environ, env
            ), redirect_stderr(io.StringIO()):
                api.return_value.repo_info.return_value.sha = moved
                rc = sync_results.main(["push", "--results-dir", str(results)])
            self.assertEqual(rc, 2)
            api.return_value.upload_folder.assert_not_called()

    def test_push_refuses_a_short_pulled_revision(self) -> None:
        env = {"HF_TOKEN": "dummy", "HF_RESULTS_REVISION": ""}
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            (results / "sample.json").write_text("{}", encoding="utf-8")
            sync_results._write_pulled_revision(results, "ab58ca7")
            err = io.StringIO()
            with patch.object(sync_results, "HfApi") as api, patch.dict(
                sync_results.os.environ, env
            ), redirect_stderr(err):
                rc = sync_results.main(["push", "--results-dir", str(results)])
            self.assertEqual(rc, 2)
            self.assertIn("full 40-character commit sha", err.getvalue())
            api.return_value.repo_info.assert_not_called()
            api.return_value.upload_folder.assert_not_called()

    def test_push_refuses_non_sha_pulled_revision_without_marker(self) -> None:
        env = {"HF_TOKEN": "dummy", "HF_RESULTS_REVISION": "main"}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sample.json").write_text("{}", encoding="utf-8")
            with patch.object(sync_results, "HfApi") as api, patch.dict(
                sync_results.os.environ, env
            ), redirect_stderr(io.StringIO()):
                rc = sync_results.main(["push", "--results-dir", tmp])
            self.assertEqual(rc, 2)
            api.return_value.upload_folder.assert_not_called()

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

    def test_enhance_index_html_idempotent_and_complete(self) -> None:
        html = (
            '<!doctype html><html lang="en"><head>'
            "<title>asv · tachyon</title></head>"
            '<body><div id="root"></div></body></html>'
        )
        once = publish_site.enhance_index_html(html)
        twice = publish_site.enhance_index_html(once)
        self.assertEqual(once, twice)
        self.assertIn(f"<title>{publish_site.SITE_TITLE}</title>", once)
        self.assertIn(publish_site.HEAD_METADATA_MARKER, once)
        self.assertIn('property="og:image:alt"', once)
        self.assertIn('name="twitter:image:alt"', once)
        self.assertIn('type="application/ld+json"', once)
        self.assertIn("<h1>NumPy Cachegrind Benchmarks</h1>", once)
        self.assertEqual(once.count(publish_site.ANTICS_SNIPPET), 1)

    def test_install_site_assets_copies_crawler_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            html_dir = Path(tmp) / "html"
            html_dir.mkdir()
            copied = publish_site.install_site_assets(html_dir)
            for name in ("robots.txt", "sitemap.xml", "llms.txt"):
                self.assertIn(name, copied)
                self.assertTrue((html_dir / name).is_file())

    def test_inherited_timed_method_names_public_subclass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "numpy_bench_src"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "bench_child.py").write_text(
                "class Base:\n"
                "    params = [0]\n"
                "    def setup(self):\n"
                "        self.seen = 'base'\n"
                "    def time_work(self):\n"
                "        return 1\n"
                "\n"
                "\n"
                "class Core(Base):\n"
                "    def time_array_1(self):\n"
                "        return 2\n"
                "\n"
                "\n"
                "class Child(Base):\n"
                "    params = [1]\n"
                "\n"
                "\n"
                "class Grand(Child):\n"
                "    flag = True\n",
                encoding="utf-8",
            )
            for key in list(sys.modules):
                if key == "numpy_bench_src" or key.startswith("numpy_bench_src."):
                    del sys.modules[key]
            ns: dict[str, object] = {}
            install(ns, root, metric="cachegrind")
            bench = sys.modules["numpy_bench_src.bench_child"]
            core = ns["cachegrind_ir_Core"]
            self.assertIs(core.cachegrind_ir_time_array_1, bench.Core.time_array_1)
            self.assertEqual(core.cachegrind_ir_time_array_1.__module__, bench.__name__)
            self.assertEqual(core.cachegrind_ir_time_array_1.__qualname__, "Core.time_array_1")
            child = ns["cachegrind_ir_Child"]
            child_fn = child.cachegrind_ir_time_work
            self.assertIsNot(child_fn, bench.Base.time_work)
            self.assertEqual(child_fn.__module__, bench.__name__)
            self.assertEqual(child_fn.__qualname__, "Child.time_work")
            self.assertEqual(child.params, [1])
            grand = ns["cachegrind_ir_Grand"]
            self.assertEqual(grand.params, [1])
            self.assertTrue(grand.flag)
            self.assertEqual(grand.cachegrind_ir_time_work.__qualname__, "Grand.time_work")

    def test_stored_benchmark_name_stays_on_the_original_method(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "numpy_bench_src"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "bench_named.py").write_text(
                "class Owner:\n"
                "    def time_work(self):\n"
                "        return 1\n"
                "    time_work.benchmark_name = 'bench_named.Owner.time_work'\n"
                "\n"
                "\n"
                "class Plain:\n"
                "    def time_plain(self):\n"
                "        return 2\n",
                encoding="utf-8",
            )
            for key in list(sys.modules):
                if key == "numpy_bench_src" or key.startswith("numpy_bench_src."):
                    del sys.modules[key]
            ns: dict[str, object] = {}
            install(ns, root, metric="cachegrind")
            bench = sys.modules["numpy_bench_src.bench_named"]
            exported = ns["cachegrind_ir_Owner"].cachegrind_ir_time_work
            self.assertFalse(hasattr(exported, "benchmark_name"))
            self.assertEqual(exported.__qualname__, "Owner.time_work")
            self.assertEqual(exported.__module__, bench.__name__)
            self.assertIsNot(exported, bench.Owner.time_work)
            self.assertEqual(
                bench.Owner.time_work.benchmark_name,
                "bench_named.Owner.time_work",
            )
            plain = ns["cachegrind_ir_Plain"].cachegrind_ir_time_plain
            self.assertIs(plain, bench.Plain.time_plain)


if __name__ == "__main__":
    unittest.main()
