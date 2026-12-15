#!/usr/bin/env bash
set -euo pipefail

source_dir="$RUNNER_TEMP/icc-coverage"
if [[ ! -d "$source_dir" ]]; then
  echo "No temporary coverage directory; skipping archive."
  exit 0
fi
if [[ -z "$(find "$source_dir" -maxdepth 1 -type f -print -quit)" ]]; then
  echo "No coverage files generated in this step."
  exit 0
fi

branch="icc-coverage-archive"
archive_worktree="$RUNNER_TEMP/icc-coverage-archive-$(date +%s%N)"
git fetch --no-tags --depth=1 origin "refs/heads/$branch:refs/remotes/origin/$branch"
cleanup() {
  git worktree remove "$archive_worktree" --force >/dev/null 2>&1 || true
}
trap cleanup EXIT

git worktree add --detach "$archive_worktree" "refs/remotes/origin/$branch"
python -m backend.archive_coverage \
  --source-dir "$source_dir" \
  --archive-root "$archive_worktree" \
  --source-commit "$(git rev-parse HEAD)"

git -C "$archive_worktree" config user.name "github-actions[bot]"
git -C "$archive_worktree" config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git -C "$archive_worktree" add -A data/coverage coverage_manifest.json
if ! git -C "$archive_worktree" diff --cached --quiet; then
  git -C "$archive_worktree" commit -m "Archive ICC coverage diagnostics $ICC_ASOF_DATE"
  git -C "$archive_worktree" push origin "HEAD:refs/heads/$branch"
fi
