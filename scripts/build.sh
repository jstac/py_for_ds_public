#!/usr/bin/env bash
# Build the book, in lectures/_build/html/, and the notebooks that readers
# download, in lectures/exports/.  See README.md.
set -euo pipefail
cd "$(dirname "$0")/../lectures"
myst=(node ../.mystmd/src/packages/mystmd/dist/myst.cjs)

rm -rf exports _build/html
"${myst[@]}" build --ipynb --site --strict --ci --execute
python ../scripts/fix_notebooks.py
# This picks up the notebooks as they are, without exporting them again
"${myst[@]}" build --html --strict --ci --execute
cat ../scripts/site.css >> _build/html/myst-theme.css
