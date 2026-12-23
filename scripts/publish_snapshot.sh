#!/usr/bin/env bash
# Publishes the database as the only file in the only commit of the `data` branch.
# Replacing that commit each time keeps hourly binary files from growing the repository.
set -euo pipefail

database="${DATABASE_PATH:-data/news.db}"

export GIT_AUTHOR_NAME="github-actions[bot]" GIT_COMMITTER_NAME="github-actions[bot]"
export GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com"
export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"

blob=$(git hash-object -w --no-filters "$database")
tree=$(printf '100644 blob %s\tnews.db\n' "$blob" | git mktree)
commit=$(git commit-tree "$tree" -m "News snapshot")
git push --quiet --force origin "$commit:refs/heads/data"
echo "Published $(wc -c <"$database") bytes."
