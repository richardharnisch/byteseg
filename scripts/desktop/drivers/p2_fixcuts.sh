#!/usr/bin/env bash
# p2_fixcuts.sh (D34 fix): results/phase2/cuts/<P1 lang> were symlinks to
# Phase 1's cut directories, whose `<shard>.targets` paths carry no teacher:
# leg 2 overwrote the sat-3l-sm targets with sat-12l-sm ones in place, while
# the sat-3l-sm done markers stayed. Phase 2 therefore gets its own
# directory per P1 language with symlinks to the TEXT shards only; labels
# are written there per run, and a Phase-1 targets dir is reused only when
# its meta.json names the requested teacher (p2_label_t.sh). The marker
# symlinks this lead created under phase2/state/label/sat-3l-sm for the P1
# languages are removed (they point at markers that no longer describe
# the targets). Phase 1 itself is not touched.
set -uo pipefail
cd /home/richard/sat-cascade-src/results
for src in phase1/cuts/*; do
  l=$(basename "$src"); dst=phase2/cuts/$l
  if [ -L "$dst" ]; then
    rm "$dst"; mkdir -p "$dst"
    for f in "$src"/*.jsonl "$src"/*.jsonl.json; do
      [ -e "$f" ] && ln -s "../../../phase1/cuts/$l/$(basename "$f")" "$dst/$(basename "$f")"
    done
    echo "$l: own dir, $(ls "$dst" | wc -l) text links"
  fi
  m=phase2/state/label/sat-3l-sm/$l
  [ -L "$m" ] && rm "$m" && echo "$l: sat-3l-sm marker link removed"
done
