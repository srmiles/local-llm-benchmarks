#!/usr/bin/env bash
# 2026-12-05 archive pass: rejected/old bench models + Gemma-26B fallback weights (not running). Same pattern as 20261031.
# (rsync -aH, verify bytes + file count, remove source only on match, leave a symlink, verify [ -L ]).
set -uo pipefail
C=/docker/llm-cold-models
for src in /data/llm/benchmarks/bench-models/qwen4-35b-a3b /data/llm/clover-35b-a3b-GGUF /data/llm/xing4.0-29b-a4b-GGUF /data/llm/Inkling-2-Mini-GGUF /data/llm/benchmarks/bench-models/mellum21 /data/llm/benchmarks/bench-models/decision /data/llm/benchmarks/bench-models/lfm3-1.7b /data/llm/lmstudio-community; do
  name=$(basename $src); dst=$C/$name; [ -e "$dst" ] && { echo "SKIP  $dst exists"; continue; }
  [ -L "$src" ] && { echo "SKIP  $src already a symlink"; continue; }
  echo "START $src -> $dst $(date -Is)"
  rsync -aH "$src/" "$dst/" || { echo "FAIL  rsync $src"; continue; }
  sb=$(du -sxb "$src" | cut -f1); db=$(du -sb "$dst" | cut -f1)
  sn=$(find "$src" -type f | wc -l); dn=$(find "$dst" -type f | wc -l)
  if [[ "$sb" == "$db" && "$sn" == "$dn" ]]; then
    rm -rf "$src" && ln -s "$dst" "$src" && [ -L "$src" ] && echo "OK    $src  $((sb/1048576)) MiB moved, symlink verified" || echo "FAIL  symlink step $src (data is on NFS at $dst)"
  else echo "FAIL  verify $src bytes $sb/$db files $sn/$dn - source kept"; fi
done
echo ALLDONE $(date -Is)
