#!/usr/bin/env bash
# Installs Ollama on a Linux CI machine and serves a model.
# Usage: start_ollama.sh MODEL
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
# CI machines have no GPU.
tar --extract --zstd --file "$archive" --directory "$folder" \
  --exclude='*cuda*' --exclude='*vulkan*' --exclude='*mlx*'
rm "$archive"

# Ollama would keep up to 8 GB of earlier prompts in memory, more than the machine has left.
LLAMA_ARG_CACHE_RAM=0 OLLAMA_CONTEXT_LENGTH=8192 nohup "$folder/bin/ollama" serve >"$folder/server.log" 2>&1 &
curl --fail --silent --show-error --retry 30 --retry-delay 1 --retry-connrefused \
  http://localhost:11434/api/version
echo
"$folder/bin/ollama" pull "$model" 2>/dev/null
"$folder/bin/ollama" list
