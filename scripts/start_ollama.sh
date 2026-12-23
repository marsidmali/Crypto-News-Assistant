#!/usr/bin/env bash
# Runs a language model with Ollama on a Linux machine such as GitHub's, for free and without a key.
# Usage: start_ollama.sh MODEL, with or without the "ollama:" prefix
set -euo pipefail

version=0.40.25
sha256=48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99
model="${1#ollama:}"
folder="${RUNNER_TEMP:-/tmp}/ollama"
archive="$folder.tar.zst"

mkdir -p "$folder"
curl --fail --silent --show-error --location --retry 3 --output "$archive" \
  "https://github.com/ollama/ollama/releases/download/v$version/ollama-linux-amd64.tar.zst"
echo "$sha256  $archive" | sha256sum --check
# Most of the archive is graphics card libraries, which these machines cannot use.
tar --extract --zstd --file "$archive" --directory "$folder" \
  --exclude='*cuda*' --exclude='*vulkan*' --exclude='*mlx*'
rm "$archive"

OLLAMA_CONTEXT_LENGTH=8192 nohup "$folder/bin/ollama" serve >"$folder/server.log" 2>&1 &
curl --fail --silent --show-error --retry 30 --retry-delay 1 --retry-connrefused \
  http://localhost:11434/api/version
echo
"$folder/bin/ollama" pull "$model" 2>/dev/null
"$folder/bin/ollama" list
