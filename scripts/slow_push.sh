#!/usr/bin/env bash
# Push local commits one at a time, pausing between pushes.
set -euo pipefail
REMOTE=${REMOTE:-origin}
BRANCH=${BRANCH:-main}
DELAY=${PUSH_DELAY:-45}

git fetch "$REMOTE" "$BRANCH" 2>/dev/null || true
if git rev-parse --verify -q "$REMOTE/$BRANCH" >/dev/null; then
  RANGE="$REMOTE/$BRANCH..HEAD"
else
  RANGE=HEAD
fi
COMMITS=$(git rev-list --reverse "$RANGE")
[[ -z "$COMMITS" ]] && echo 'Nothing to push.' && exit 0
for c in $COMMITS; do
  echo "Pushing $(git log -1 --format='%h %s' "$c")"
  git push "$REMOTE" "$c:refs/heads/$BRANCH"
  sleep "$DELAY"
done
