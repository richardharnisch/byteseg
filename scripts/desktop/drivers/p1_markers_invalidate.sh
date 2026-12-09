#!/usr/bin/env bash
# p1_markers_invalidate.sh (D34): after leg 2's label phase, Phase 1's
# sat-3l-sm done markers describe targets that now hold sat-12l-sm labels;
# rename them (*.invalid-d34) so no later run treats those targets as
# sat-3l-sm. Only renames markers whose language's targets say sat-12l-sm.
W=/home/richard/sat-cascade-src/results/phase1
while [ ! -f $W/state/phase_label.done ]; do sleep 60; done
for m in $W/state/label/sat-3l-sm/*/*.done; do
  l=$(basename "$(dirname "$m")")
  t=$(python3 -c "import json,glob; print(','.join(sorted({json.load(open(p)).get('teacher') for p in glob.glob('$W/cuts/$l/*.jsonl.targets/meta.json')})))")
  if [ "$t" = "sat-12l-sm" ]; then mv "$m" "$m.invalid-d34"; echo "$l: marker invalidated (targets $t)"; else echo "$l: kept (targets $t)"; fi
done > $W/logs/p1_markers_invalidate.log 2>&1
echo "done $(date -u +%FT%TZ)" >> $W/logs/p1_markers_invalidate.log
