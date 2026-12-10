#!/usr/bin/env bash
# deploy_abl.sh (D40/D41): once the desktop answers, bring reviewed commit
# $1 (full hash) to the detached worktree /home/richard/sat-cascade-abl via a
# git bundle (only commits the desktop lacks), push abl_train.sh and launch
# it detached (setsid). The desktop's main clone and running jobs are not
# touched (fetch into refs/remotes/bundle/abl only; no checkout of the clone).
set -uo pipefail
C=$1
S=/home/richard/.hermes-sat-cascade/cache/scratch
L=$S/deploy_abl.log
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
cd /home/richard/sat-cascade
git cat-file -e "$C^{commit}" || { log "unknown commit $C"; exit 1; }
log "waiting for the desktop (commit $C)"
until timeout 20 dsh <<< true >/dev/null 2>&1; do sleep 120; done
log "desktop up"
known=$(timeout 60 dsh 2>/dev/null <<'EOS' | grep -E '^[0-9a-f]{40}$' | sort -u
cd /home/richard/sat-cascade-src
git rev-parse HEAD
git for-each-ref --format='%(objectname)' refs/remotes refs/heads
git -C /home/richard/sat-cascade-hash rev-parse HEAD 2>/dev/null
EOS
)
excl=""
for k in $known; do git cat-file -e "$k^{commit}" 2>/dev/null && excl="$excl ^$k"; done
[ -n "$excl" ] || { log "no common commit found; refusing a full bundle"; exit 1; }
B=$S/abl_bundle; rm -rf $B; mkdir -p $B
git branch -f abl-deploy $C
# shellcheck disable=SC2086
git bundle create $B/repo.bundle abl-deploy $excl >> $L 2>&1 || { log "bundle failed"; exit 1; }
git branch -D abl-deploy >/dev/null
log "bundle $(du -h $B/repo.bundle | cut -f1) excluding $(echo $excl | wc -w) known commits"
dpush $B /home/richard/abl_bundle >> $L 2>&1 || { log "dpush bundle failed"; exit 1; }
dpush $S/desk_abl /home/richard/desk_abl >> $L 2>&1 || { log "dpush desk_abl failed"; exit 1; }
out=$(timeout 300 dsh 2>&1 <<EOS
set -e
cd /home/richard/sat-cascade-src
git fetch -q /home/richard/abl_bundle/repo.bundle abl-deploy:refs/remotes/bundle/abl
if [ -d /home/richard/sat-cascade-abl ]; then git -C /home/richard/sat-cascade-abl checkout -q --detach $C
else git worktree add -q --detach /home/richard/sat-cascade-abl $C; fi
echo "worktree \$(git -C /home/richard/sat-cascade-abl rev-parse HEAD)"
sha256sum /home/richard/desk_abl/abl_train.sh
pgrep -f 'desk_abl/abl_train.sh' >/dev/null && { echo "already running"; exit 0; }
(setsid nohup bash /home/richard/desk_abl/abl_train.sh $C > /home/richard/desk_abl/abl_train.out 2>&1 &)
sleep 3; pgrep -af 'desk_abl/abl_train.sh' | head -2
EOS
)
log "desktop: $out"
log "local abl_train.sh sha256 $(sha256sum $S/desk_abl/abl_train.sh | cut -c1-64)"
