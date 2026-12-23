#!/usr/bin/env bash
# Shows the end of a text file as an annotation on the GitHub Actions run page.
# Usage: annotate.sh TITLE FILE
set -euo pipefail

[[ -s "$2" ]] || exit 0
text=$(tail -n 40 "$2" | sed 's/%/%25/g' | awk '{printf "%s%%0A", $0}')
echo "::notice title=$1::$text"
