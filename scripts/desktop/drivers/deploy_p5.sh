#!/usr/bin/env bash
# deploy_p5.sh (D45 leads 3+4): once the desktop answers inside its day
# window (08:00-22:00 Europe/Amsterdam for a START), bring commit $1 to the
# desktop's main clone (git bundle, fast-forward only, refused if the clone
# has local changes or a trainer is running), push the dev index and
# p5_train.sh, and launch p5_train.sh detached with the runs given.
# usage: deploy_p5.sh <full commit> <run>...
set -uo pipefail
C=$1; shift
S=/home/richard/.hermes-sat-cascade/cache/scratch
L=$S/deploy_p5.log
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
cd /home/richard/sat-cascade
git cat-file -e "$C^{commit}" || { log "unknown commit $C"; exit 1; }
in_window() { local h; h=$(TZ=Europe/Amsterdam date +%H); [ "$h" -ge 8 ] && [ "$h" -lt 22 ]; }
log "waiting for the desktop (commit $C, runs $*)"
until in_window && timeout 20 dsh <<< true >/dev/null 2>&1; do sleep 120; done
log "desktop up $(TZ=Europe/Amsterdam date +%H:%M) CET"
st=$(timeout 60 dsh 2>&1 <<'EOS'
uptime
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
free -m | sed -n 2p
pgrep -af 'train_byte_student|label|run_eval' | grep -v pgrep | head -5
git -C /home/richard/sat-cascade-src status --short | grep -v '^??' | head -5
git -C /home/richard/sat-cascade-src rev-parse HEAD
EOS
)
log "desktop state: $(echo "$st" | tr '\n' '|')"
known=$(timeout 60 dsh 2>/dev/null <<'EOS' | grep -E '^[0-9a-f]{40}$' | sort -u
cd /home/richard/sat-cascade-src
git rev-parse HEAD
git for-each-ref --format='%(objectname)' refs/remotes refs/heads
EOS
)
excl=""
for k in $known; do git cat-file -e "$k^{commit}" 2>/dev/null && excl="$excl ^$k"; done
[ -n "$excl" ] || { log "no common commit found; refusing a full bundle"; exit 1; }
B=$S/p5_bundle; rm -rf $B; mkdir -p $B
git branch -f p5-deploy $C
# shellcheck disable=SC2086
git bundle create $B/repo.bundle p5-deploy $excl >> $L 2>&1 || { log "bundle failed"; exit 1; }
git branch -D p5-deploy >/dev/null
log "bundle $(du -h $B/repo.bundle | cut -f1)"
# the dev index (npy + json) with local pins
DI=$S/p5_data/decontam_dev; rm -rf $S/p5_data; mkdir -p $DI
cp data/corpus/decontam_dev/*.json data/corpus/decontam_dev/*.npy $DI/
cp -r data/corpus/decontam_dev/parts $DI/ 2>/dev/null || true
(cd $DI && sha256sum merged.*.npy index.json > PINS.local)
dpush $B /home/richard/p5_bundle >> $L 2>&1 || { log "dpush bundle failed"; exit 1; }
dpush $S/p5_data /home/richard/p5_data >> $L 2>&1 || { log "dpush p5_data failed"; exit 1; }
dpush $S/desk_p5 /home/richard/desk_p5 >> $L 2>&1 || { log "dpush desk_p5 failed"; exit 1; }
out=$(timeout 600 dsh 2>&1 <<EOS
set -e
cd /home/richard/p5_data/decontam_dev && sha256sum -c --quiet PINS.local && echo "pins ok"
cd /home/richard/sat-cascade-src
if pgrep -f 'train_byte_student' >/dev/null; then echo "REFUSING: a trainer is running"; exit 1; fi
used=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "\$used" -gt 1500 ]; then echo "REFUSING: GPU busy (\$used MiB used)"; exit 1; fi
if [ -n "\$(git status --short | grep -v '^??')" ]; then echo "REFUSING: local changes"; exit 1; fi
git fetch -q /home/richard/p5_bundle/repo.bundle p5-deploy:refs/remotes/bundle/p5
git merge -q --ff-only $C
echo "clone \$(git rev-parse HEAD)"
sha256sum /home/richard/desk_p5/p5_train.sh
pgrep -f 'desk_p5/p5_train.sh' >/dev/null && { echo "already running"; exit 0; }
(setsid nohup bash /home/richard/desk_p5/p5_train.sh $C $* > /home/richard/desk_p5/p5_train.out 2>&1 &)
sleep 5; pgrep -af 'desk_p5/p5_train.sh' | head -2
EOS
)
log "desktop: $(echo "$out" | tr '\n' '|')"
log "local p5_train.sh sha256 $(sha256sum $S/desk_p5/p5_train.sh | cut -c1-64)"
