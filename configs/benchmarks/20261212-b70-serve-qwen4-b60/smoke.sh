#!/usr/bin/env bash
# 2026-12-12: step 1 of PLAN.md. b70-serve 1.8.0 + Qwen4-35B-A3B, card 2 (0000:0b:00.0), --spec off, 16k.
# Waits for the step-0 download, stops :8011, runs one guarded load + one greedy sample, restores :8011 (EXIT trap).
# Aborts on: VRAM > 22.5 GiB, a new ccs reset, a GuC "job timeout", 15 min without /health 200.
set -uo pipefail
OUT=/data/llm/benchmarks/b70-qwen4-20261212; mkdir -p $OUT
L=/data/llm/repos/local-llm-benchmarks/configs/launchers
IMG=urakozz/intel-arc-inference-server:1.8.0; NAME=b70-bench; PORT=8020
Q4=urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
CAP_MIB=23040   # 22.5 GiB; 23.9 GiB on this card = DEVICE_LOST 2026-10-24
log(){ echo "== $(date -u +%FT%TZ) $*"; }

until grep -q ALLDONE /data/llm/build/dl-b70-qwen4-20261212.log; do
  pgrep -f dl-b70-qwen4-20261212 >/dev/null || { log "download died"; exit 1; }; sleep 30; done
log "download done"

restore(){ log "teardown + restore nemotron"; [ -n "${WPID:-}" ] && kill $WPID 2>/dev/null
  docker logs $NAME > $OUT/smoke.server.log 2>&1
  /data/llm/launch/gpu-teardown.sh $NAME 30 >/dev/null 2>&1; docker rm -f $NAME >/dev/null 2>&1
  docker start llamacpp-nemotron >/dev/null
  for i in $(seq 1 40); do [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:8011/health)" = 200 ] && break; sleep 5; done
  r=$(curl -s -m 60 localhost:8011/v1/chat/completions -H 'content-type: application/json' \
      -d '{"messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"temperature":0}' | grep -o '"content":"[^"]*"' | head -1)
  [ -n "$r" ] && log "nemotron healthy, generated $r" || log "!! nemotron NOT healthy"
  log "peak VRAM MiB: $(sort -n $OUT/smoke.vram 2>/dev/null | tail -1)"; log DONE; }
trap restore EXIT

RESETS0=$(sudo -n dmesg | grep -c 'engine_class=ccs'); TO0=$(sudo -n dmesg | grep -c 'Check job timeout')
bad(){ [ "$(sudo -n dmesg | grep -c 'engine_class=ccs')" -gt "$RESETS0" ] || [ "$(sudo -n dmesg | grep -c 'Check job timeout')" -gt "$TO0" ]; }
DEV=$(xpu-smi discovery 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && /Device Name/ {id=$1} /PCI BDF Address: 0000:0b:00.0/{print id; exit}')

docker stop -t 120 llamacpp-nemotron >/dev/null; log "STOPPED nemotron"; $L/card2-empty.sh 120 || exit 1

docker run -d --name $NAME --memory=40g --memory-swap=40g --ulimit memlock=-1 \
  --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
  -e ZE_AFFINITY_MASK=1 -e ALLOW_B60_EXPERIMENT=1 \
  -v /home/srmiles/.cache/huggingface:/root/.cache/huggingface -p 0.0.0.0:$PORT:8000 \
  $IMG $Q4 --parallel 1 --spec off --max-len 16384 --prefix-cache-gb 0 >/dev/null || { log "docker run failed"; exit 1; }
log "started $NAME"

guard(){ while sleep 2; do
    m=$(xpu-smi stats -d "$DEV" 2>/dev/null | awk '/GPU Memory Used/{for(i=1;i<=NF;i++) if($i=="current:"){print int($(i+1)); exit}}')
    [ -n "$m" ] && echo "$m" >> $OUT/smoke.vram
    [ -n "$m" ] && [ "$m" -gt $CAP_MIB ] && { log "!! GUARD: VRAM ${m} MiB > cap"; docker kill $NAME >/dev/null; return; }
    bad && { log "!! GUARD: ccs reset / job timeout in dmesg"; sudo -n dmesg | grep -E 'engine_class=ccs|Check job timeout' | tail -5 > $OUT/kernel.txt; docker kill $NAME >/dev/null; return; }
  done; }
guard & WPID=$!

ok=0; for i in $(seq 1 180); do
  c=$(curl -s -o /dev/null -w '%{http_code}' localhost:$PORT/health); [ "$c" = 200 ] && { ok=1; break; }
  docker ps -q -f name=^$NAME$ | grep -q . || break; sleep 5; done
[ $ok = 1 ] || { log "!! not healthy (exited or 15 min)"; exit 1; }
log "healthy after ~$((i*5))s"

curl -s -m 300 localhost:$PORT/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a Python function that returns the n-th Fibonacci number iteratively."}],"max_tokens":300,"temperature":0,"reasoning_effort":"off"}' \
  > $OUT/smoke.sample.json
log "sample rc=$? timings: $(grep -o '"timings":{[^}]*}' $OUT/smoke.sample.json)"
