#!/usr/bin/env bash
# Stage the ONLY G0c inputs that are not in git: the three training-view
# index maps data/distill_pilot/targets/{en,de,fr}/corr_train_map.npz
# (gitignored, 50 MB file limit; regenerable with
# scripts/distill0/rebuild_corr_maps.py). Everything else the remaining
# G0c phases read is in git and arrived on the desktop with the pull:
#   data/distill_pilot/{corpus,decontam,raw,smoke,targets en/de/fr},
#   data/v219 (dev splits of the ten treebanks; the smoke's parity slice),
#   results/speed/bench_text.json, results/distill0/state/ (done markers
#   prep_decontam/fetch/assemble), results/distill0/logs/.
# targets/es is absent by design: no done_clean.json, so the desktop's
# teacher_clean recomputes it. No test split is staged.
#
# Runs ON CODESERVER (uses dpush + dsh). Records sha256 of every staged
# file on both machines and fails on any mismatch. The listings are kept
# in ${Q15_LOG_DIR:-/tmp/q15_staging} (NOT the repo: this machine's
# results/ is not owned by Q15); the full output is the record.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
DEST=/home/richard/sat-cascade-src
OUT="${Q15_LOG_DIR:-/tmp/q15_staging}"
mkdir -p "$OUT"

FILES="data/distill_pilot/targets/en/corr_train_map.npz \
data/distill_pilot/targets/de/corr_train_map.npz \
data/distill_pilot/targets/fr/corr_train_map.npz"

echo "== local (codeserver) sha256 =="
sha256sum $FILES | tee "$OUT/staged_sha256.local"
echo "sizes:"
du -c $FILES | tail -1

STAGE=$(mktemp -d /tmp/q15-stage.XXXXXX)
trap 'rm -rf "$STAGE"' EXIT
for f in $FILES; do
  mkdir -p "$STAGE/$(dirname "$f")"
  cp "$f" "$STAGE/$f"
done

echo "== dpush -> desktop =="
dpush "$STAGE/data/distill_pilot/targets" "$DEST/data/distill_pilot/targets"

echo "== remote (desktop) sha256 =="
printf 'cd %s && sha256sum %s\n' "$DEST" "$FILES" \
  | dsh | tee "$OUT/staged_sha256.remote"

if diff -q "$OUT/staged_sha256.local" "$OUT/staged_sha256.remote" >/dev/null; then
  echo "sha256 AGREE on both machines"
  cat "$OUT/staged_sha256.local" "$OUT/staged_sha256.remote" \
    > "$OUT/staged_sha256.txt"
  echo "(both listings saved in $OUT/staged_sha256.txt)"
else
  echo "sha256 MISMATCH between codeserver and desktop:" >&2
  diff "$OUT/staged_sha256.local" "$OUT/staged_sha256.remote" >&2 || true
  exit 1
fi
