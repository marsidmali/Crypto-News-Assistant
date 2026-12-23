#!/usr/bin/env bash
# Puts the database from the `data` branch in place, so a run adds to the earlier news.
set -euo pipefail

database="${DATABASE_PATH:-data/news.db}"

status=0
git ls-remote --exit-code --heads origin data >/dev/null || status=$?
if [[ $status -eq 2 ]]; then
  echo "No data branch yet: starting with an empty database."
  exit 0
elif [[ $status -ne 0 ]]; then
  # Going on would publish an empty database over the good one.
  echo "Could not reach the remote to look for the data branch." >&2
  exit "$status"
fi

git fetch --quiet --depth=1 origin data
mkdir -p "$(dirname "$database")"
git cat-file blob FETCH_HEAD:news.db >"$database"
echo "Restored $(wc -c <"$database") bytes."
