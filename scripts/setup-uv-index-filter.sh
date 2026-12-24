#!/usr/bin/env bash
# One-time (idempotent) setup of the uv.lock index filter.
#
# Run this once per clone on machines behind the corporate Artifactory mirror
# (and on any machine that wants a working uv.lock after checkout):
#
#   bash scripts/setup-uv-index-filter.sh
#
# It does three things:
#   1. Registers the repo-local git filter "uvindex" (smudge/clean) pointing
#      at scripts/uv-index-filter.sh (absolute path, computed from the repo).
#   2. Makes sure .gitattributes enables the filter for uv.lock (appends the
#      line only if it is missing — normally it is already committed).
#   3. Refreshes the working-copy uv.lock from the index, which runs the
#      smudge filter and yields Artifactory URLs locally.
#
# Safe to run repeatedly: re-registering the config is a no-op, and the
# refresh just re-checks out the file.

set -euo pipefail

if ! root="$(git rev-parse --show-toplevel 2>/dev/null)"; then
    echo "error: run this script from inside the repository" >&2
    exit 1
fi

filter_script="$root/scripts/uv-index-filter.sh"
if [[ ! -x "$filter_script" ]]; then
    chmod +x "$filter_script"
fi

git config filter.uvindex.smudge "\"$filter_script\" smudge"
git config filter.uvindex.clean "\"$filter_script\" clean"

attributes="$root/.gitattributes"
if [[ ! -f "$attributes" ]] || ! grep -q '^uv\.lock filter=uvindex$' "$attributes"; then
    printf 'uv.lock filter=uvindex\n' >> "$attributes"
    echo "added 'uv.lock filter=uvindex' to .gitattributes"
fi

rm -f "$root/uv.lock"
git -C "$root" checkout -- uv.lock

echo "uvindex filter configured; uv.lock re-checked out (smudged)."
if grep -q 'artifactory.x5.ru' "$root/uv.lock"; then
    echo "working copy uv.lock points at the Artifactory mirror."
else
    echo "note: uv.lock has no Artifactory URLs (canonical PyPI copy)."
fi
