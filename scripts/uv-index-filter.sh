#!/usr/bin/env bash
# Git smudge/clean filter for uv.lock ("uvindex").
#
# uv.lock stores absolute registry URLs, and uv downloads packages exactly by
# those URLs (it never reads PIP_INDEX_URL). To keep ONE canonical lock in git
# while letting machines behind the corporate Artifactory mirror work normally,
# URLs are rewritten on checkout/checkin:
#
#   clean  (working tree -> git):  Artifactory URLs -> canonical public PyPI
#   smudge (git -> working tree):  canonical PyPI URLs -> Artifactory
#
# Artifactory mirrors PyPI 1:1 (same hashes, same paths under
# /artifactory/api/pypi/pypi/packages/), so the rewrite is purely mechanical
# and the roundtrip smudge->clean is an identity.
#
# Canonical registry:        https://pypi.org/simple
# Canonical package files:   https://files.pythonhosted.org/packages/
# Artifactory simple index:  https://artifactory.x5.ru/artifactory/api/pypi/pypi/simple
# Artifactory packages:      https://artifactory.x5.ru/artifactory/api/pypi/pypi/packages/
#
# Usage: uv-index-filter.sh smudge|clean   (stdin -> stdout)
# Registered by scripts/setup-uv-index-filter.sh via
#   git config filter.uvindex.smudge/clean; enabled by ".gitattributes:
#   uv.lock filter=uvindex".

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 smudge|clean" >&2
    exit 2
fi

readonly MIRROR_SIMPLE='https://artifactory\.x5\.ru/artifactory/api/pypi/pypi/simple'
readonly MIRROR_PACKAGES='https://artifactory\.x5\.ru/artifactory/api/pypi/pypi/packages/'
readonly CANONICAL_SIMPLE='https://pypi\.org/simple'
readonly CANONICAL_PACKAGES='https://files\.pythonhosted\.org/packages/'

case "$1" in
    # Packages first: the mirrors' package URLs share the /api/pypi/pypi/
    # prefix with the simple index, so rewrite the longer, more specific
    # pattern first. Both are safe in either order today, but the order
    # keeps the script correct if the URL scheme ever starts to overlap.
    clean)
        sed -e "s|$MIRROR_PACKAGES|$CANONICAL_PACKAGES|g" \
            -e "s|$MIRROR_SIMPLE|$CANONICAL_SIMPLE|g"
        ;;
    smudge)
        sed -e "s|$CANONICAL_PACKAGES|$MIRROR_PACKAGES|g" \
            -e "s|$CANONICAL_SIMPLE|$MIRROR_SIMPLE|g"
        ;;
    *)
        echo "usage: $0 smudge|clean" >&2
        exit 2
        ;;
esac
