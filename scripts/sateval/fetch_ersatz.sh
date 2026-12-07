#!/usr/bin/env bash
# Fetch the Ersatz test suite (Wicks & Post 2021) exactly as the wtpsplit
# data_acquisition scripts do (ERSATZ_DATA_PATH = ".../ersatz-test-suite/segmented").
# Source: https://github.com/rewicks/ersatz-test-suite
# Untrusted download -> extracted into its own directory; nothing here executes it.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"             # sat-cascade/
DEST="$ROOT/data/sateval/external/ersatz-test-suite"

if [ -d "$DEST" ]; then
    echo "ersatz-test-suite already present at $DEST (delete it to re-fetch)"
    exit 0
fi

TMP="$(mktemp -d "$( [ -d /tmp/opencode ] && echo /tmp/opencode || echo /tmp )/ersatz-XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

git clone --quiet --depth 1 https://github.com/rewicks/ersatz-test-suite "$TMP/ersatz-test-suite"
COMMIT="$(git -C "$TMP/ersatz-test-suite" rev-parse HEAD)"
mkdir -p "$(dirname "$DEST")"
mv "$TMP/ersatz-test-suite" "$DEST"
echo "ersatz-test-suite at commit $COMMIT"
