#!/usr/bin/env bash
set -euo pipefail

html_dir="${1:?html directory}"
remote="${2:-origin}"

if [[ "${GITHUB_REF:-}" != "refs/heads/develop" && "${GITHUB_REF:-}" != "refs/heads/main" ]]; then
  echo "This run is not on main or develop, so gh-pages stays as it is."
  exit 0
fi

if [[ ! -f "$html_dir/index.html" ]]; then
  echo "The built site has no index.html." >&2
  exit 1
fi

html_dir="$(cd "$html_dir" && pwd)"
repo="$(git rev-parse --show-toplevel)"
site="$(mktemp -d)"
work_parent="$(mktemp -d)"
work="$work_parent/pages"

cleanup() {
  git -C "$repo" worktree remove --force "$work" >/dev/null 2>&1 || true
  rm -rf "$site" "$work_parent"
}
trap cleanup EXIT

cp -a "$html_dir/." "$site/"
rm -rf "$site/.git"
if [[ ! -e "$site/.nojekyll" ]]; then
  : > "$site/.nojekyll"
fi

git -C "$repo" fetch "$remote" "+refs/heads/gh-pages:refs/remotes/${remote}/gh-pages"
git -C "$repo" worktree add --detach "$work" "refs/remotes/${remote}/gh-pages"
find "$work" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
cp -a "$site/." "$work/"
# Ignore rules must not drop files from the published site.
git -C "$work" add --all --force
if ! git -C "$work" ls-files --error-unmatch -- index.html >/dev/null 2>&1; then
  echo "The staged site has no index.html." >&2
  exit 1
fi
if git -C "$work" diff --cached --quiet; then
  echo "The published site is unchanged."
  exit 0
fi
git -C "$work" \
  -c user.name='github-actions[bot]' \
  -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
  -c commit.gpgsign=false \
  commit -q -m "Publish the benchmark site."
git -C "$work" push --no-follow-tags "$remote" HEAD:refs/heads/gh-pages
echo "Published the built site to gh-pages."
