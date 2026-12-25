"""Only main and develop replace gh-pages, in the workflow and in the script."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "publish_gh_pages.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"
DEPLOY_REFS = {"refs/heads/main", "refs/heads/develop"}
OTHER_REFS = ("refs/heads/feature/x", "refs/tags/v1", "refs/pull/1/merge", "")


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    # Settings such as push.followTags in the caller's git config change what a push sends.
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.pop("GITHUB_REF", None)
    return env


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        cwd=cwd,
        env=_git_env(),
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()


class TestPublishGhPages(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.remote = base / "remote.git"
        _git("init", "-q", "--bare", str(self.remote), cwd=base)
        seed = base / "seed"
        _git("init", "-q", "-b", "gh-pages", str(seed), cwd=base)
        (seed / "index.html").write_text("old\n", encoding="utf-8")
        _git("add", "index.html", cwd=seed)
        _git("commit", "-q", "-m", "Seed the published site.", cwd=seed)
        _git("push", "-q", str(self.remote), "gh-pages", cwd=seed)
        self.checkout = base / "checkout"
        _git("init", "-q", "-b", "main", str(self.checkout), cwd=base)
        _git("commit", "-q", "--allow-empty", "-m", "Start the checkout.", cwd=self.checkout)
        _git("remote", "add", "origin", str(self.remote), cwd=self.checkout)
        self.site = base / "site"
        self.site.mkdir()
        (self.site / "index.html").write_text("new\n", encoding="utf-8")

    def _published(self) -> str:
        return _git("rev-parse", "refs/heads/gh-pages", cwd=self.remote)

    def _run(self, ref: str) -> subprocess.CompletedProcess[str]:
        env = _git_env()
        env["GITHUB_REF"] = ref
        return subprocess.run(
            ["bash", str(SCRIPT), str(self.site)],
            cwd=self.checkout,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_main_and_develop_replace_gh_pages(self) -> None:
        for ref in sorted(DEPLOY_REFS):
            with self.subTest(ref=ref):
                before = self._published()
                (self.site / "index.html").write_text(f"{ref}\n", encoding="utf-8")
                proc = self._run(ref)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotEqual(self._published(), before)
                index = _git("show", "gh-pages:index.html", cwd=self.remote)
                self.assertEqual(index, ref)

    def test_other_refs_leave_gh_pages_unchanged(self) -> None:
        before = self._published()
        for ref in OTHER_REFS:
            with self.subTest(ref=ref):
                proc = self._run(ref)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("gh-pages stays as it is", proc.stdout)
                self.assertEqual(self._published(), before)

    def test_deploy_push_does_not_send_tags(self) -> None:
        _git(
            "fetch", "-q", "--no-tags", "origin", "refs/heads/gh-pages", cwd=self.checkout
        )
        _git("tag", "-a", "v0", "-m", "Local tag.", "FETCH_HEAD", cwd=self.checkout)
        _git("config", "push.followTags", "true", cwd=self.checkout)
        proc = self._run("refs/heads/main")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        index = _git("show", "gh-pages:index.html", cwd=self.remote)
        self.assertEqual(index, "new")
        self.assertEqual(_git("tag", "--list", cwd=self.remote), "")

    def test_workflow_uploads_and_deploys_only_main_and_develop(self) -> None:
        text = WORKFLOW.read_text(encoding="utf-8")
        guards = re.findall(r"^\s*if: \$\{\{ (.*github\.ref .*) \}\}$", text, re.MULTILINE)
        self.assertEqual(len(guards), 2, guards)
        for guard in guards:
            refs = set(re.findall(r"github\.ref == '([^']+)'", guard))
            self.assertEqual(refs, DEPLOY_REFS, guard)
            self.assertNotIn("&&", guard)
            self.assertNotIn("!=", guard)
        upload_start = text.index("      - name: Upload built site")
        deploy_start = text.index("\n  deploy:\n")
        upload = text[upload_start:deploy_start]
        deploy = text[deploy_start : text.index("    steps:", deploy_start)]
        self.assertIn("uses: actions/upload-artifact@", upload)
        self.assertIn("if: ${{ github.ref", upload)
        self.assertIn("if: ${{ github.ref", deploy)
        self.assertIn("bash scripts/publish_gh_pages.sh asv_outputs/html", text[deploy_start:])


if __name__ == "__main__":
    unittest.main()
