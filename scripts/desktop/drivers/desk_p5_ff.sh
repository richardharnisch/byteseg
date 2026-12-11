#!/usr/bin/env bash
# desk_p5_ff.sh <commit>: fast-forward the desktop clone to <commit> (already
# fetched as refs/remotes/bundle/p5). Untracked files the merge would
# overwrite are MOVED (not deleted) to /home/richard/p5_data/untracked_aside/,
# then compared with the merged versions (identical / different counts).
set -euo pipefail
C=$1
cd /home/richard/sat-cascade-src
[ "$(git rev-parse refs/remotes/bundle/p5)" = "$C" ] || { echo "bundle ref is not $C"; exit 1; }
pgrep -f train_byte_student >/dev/null && { echo "REFUSING: a trainer runs"; exit 1; }
A=/home/richard/p5_data/untracked_aside
mkdir -p $A
git diff --name-only --diff-filter=A HEAD "$C" > $A/added_by_merge.txt
n=0
while IFS= read -r f; do
  if [ -e "$f" ] && ! git ls-files --error-unmatch -- "$f" >/dev/null 2>&1; then
    mkdir -p "$A/$(dirname "$f")"
    mv -- "$f" "$A/$f"
    echo "$f" >> $A/moved.txt
    n=$((n+1))
  fi
done < $A/added_by_merge.txt
echo "moved aside: $n"
git merge -q --ff-only "$C"
echo "clone $(git rev-parse HEAD)"
same=0; diff=0
if [ -f $A/moved.txt ]; then
  while IFS= read -r f; do
    if cmp -s -- "$f" "$A/$f"; then same=$((same+1)); else diff=$((diff+1)); echo "DIFFERS: $f" >> $A/differs.txt; fi
  done < $A/moved.txt
fi
echo "identical: $same different: $diff"
[ -f $A/differs.txt ] && head -5 $A/differs.txt || true
