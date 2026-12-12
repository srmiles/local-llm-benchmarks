#!/usr/bin/env bash
# 2026-12-12: downloads for bench.sh. No card time.
# Qwen3.8-27B repo holds two shard sets; its index names only the 7-shard one, so the 4-shard set (17.3 GB) is skipped.
# Inkling only if >= 29 GB free after the 27B (leaves ~8 GB on /).
set -euo pipefail
log(){ echo "== $(date -u +%FT%TZ) $*"; }
free_gb(){ df -BG --output=avail / | tail -1 | tr -dc 0-9; }
log "free $(free_gb) GB"
hf download urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --exclude "model-0000?-of-00004.safetensors" >/dev/null
hf download urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound >/dev/null
log "27B done, free $(free_gb) GB"
if [ "$(free_gb)" -ge 29 ]; then
  hf download thinkingmachines/Inkling-2-Mini >/dev/null
  hf download urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound >/dev/null
  log "Inkling done"
else log "skip Inkling: only $(free_gb) GB free"; fi
du -sh ~/.cache/huggingface/hub/models--urakozz--Qwen3.8-27B-* ~/.cache/huggingface/hub/models--*Inkling* 2>/dev/null || true
df -h /; echo ALLDONE
