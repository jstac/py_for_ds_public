#!/usr/bin/env bash
# Build QuantEcon's fork of mystmd, which can export notebooks, at a fixed
# commit.  It goes in .mystmd/ (not in git).  Needs git, Node 22.22 or later
# and npm.  Run again after changing the commit.
set -euo pipefail
commit=e3927d0234cc5c28b283236b1fa5a47e0164d215   # qe-v19, 23 December 2026
bun_version=1.3.10                                # the version the fork uses

cd "$(dirname "$0")/.."
root=$PWD
if [ ! -d .mystmd/src/.git ]; then
  git init -q .mystmd/src
  git -C .mystmd/src remote add origin https://github.com/QuantEcon/mystmd
fi
git -C .mystmd/src fetch -q --depth 1 origin "$commit"
git -C .mystmd/src checkout -q --force "$commit"
npm install --silent --prefix .mystmd/bun "bun@$bun_version"
export PATH="$root/.mystmd/bun/node_modules/.bin:$PATH"
cd .mystmd/src
bun install --frozen-lockfile
bun run build
node packages/mystmd/dist/myst.cjs --version
