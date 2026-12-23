#!/usr/bin/env bash
# Shows the end of a text file as an annotation on the GitHub Actions run page.
# Usage: annotate.sh TITLE FILE
set -euo pipefail

[[ -s "$2" ]] || exit 0
# Terminal colours would garble the annotation, and a percent sign starts an escape code.
text=$(tail -n 40 "$2" | sed -e 's/\x1b\[[0-9;]*m//g' -e 's/%/%25/g' | awk '{printf "%s%%0A", $0}')
echo "::notice title=$1::$text"
