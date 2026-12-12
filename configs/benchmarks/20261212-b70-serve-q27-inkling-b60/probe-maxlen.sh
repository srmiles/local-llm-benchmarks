#!/usr/bin/env bash
# 2026-12-12: --max-len auto probe on card 2 (0000:0b:00.0): the largest context b70-serve plans per model + drafter,
# int8 KV. Load + one greedy sample each, no bench. Adapted from bench.sh.
# bench-candidate.py --api openai. :8011 restored by the EXIT trap.
# Guards (as smoke.sh): VRAM > 22.5 GiB, new ccs reset / GuC job timeout -> kill the arm and skip the rest.
set -uo pipefail
OUT=/data/llm/benchmarks/b70-maxlen-20261212; mkdir -p $OUT
L=/data/llm/repos/local-llm-benchmarks/configs/launchers; BC=/data/llm/benchmarks/bench-candidate.py
IMG=urakozz/intel-arc-inference-server:1.8.0; NAME=b70-bench; PORT=8020
CAP_MIB=23040
BASE="--parallel 1 --kv-cache int8 --prefix-cache-gb 0"
log(){ echo "== $(date -u +%FT%TZ) $*"; }

teardown(){ docker logs $NAME > $OUT/$1.server.log 2>&1; /data/llm/launch/gpu-teardown.sh $NAME 30 >/dev/null 2>&1; docker rm -f $NAME >/dev/null 2>&1; }
restore(){ log "restore nemotron"; [ -n "${WPID:-}" ] && kill $WPID 2>/dev/null; [ -n "${HPID:-}" ] && kill $HPID 2>/dev/null
  docker ps -aq -f name=^$NAME$ | grep -q . && teardown last
  docker start llamacpp-nemotron >/dev/null
  for i in $(seq 1 40); do [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:8011/health)" = 200 ] && break; sleep 5; done
  r=$(curl -s -m 60 localhost:8011/v1/chat/completions -H 'content-type: application/json' \
      -d '{"messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"temperature":0}' | grep -o '"content":"[^"]*"' | head -1)
  [ -n "$r" ] && log "nemotron healthy, generated $r" || log "!! nemotron NOT healthy"; log DONE; }
trap restore EXIT

RESETS0=$(sudo -n dmesg | grep -c 'engine_class=ccs'); TO0=$(sudo -n dmesg | grep -c 'Check job timeout')
bad(){ [ "$(sudo -n dmesg | grep -c 'engine_class=ccs')" -gt "$RESETS0" ] || [ "$(sudo -n dmesg | grep -c 'Check job timeout')" -gt "$TO0" ]; }
DEV=$(xpu-smi discovery 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && /Device Name/ {id=$1} /PCI BDF Address: 0000:0b:00.0/{print id; exit}')
rm -f $OUT/TRIPPED

guard(){ local n=$1; while sleep 2; do
    m=$(xpu-smi stats -d "$DEV" 2>/dev/null | awk '/GPU Memory Used/{for(i=1;i<=NF;i++) if($i=="current:"){print int($(i+1)); exit}}')
    [ -n "$m" ] && echo "$m" >> $OUT/$n.vram
    [ -n "$m" ] && [ "$m" -gt $CAP_MIB ] && { log "!! GUARD $n: VRAM ${m} MiB > cap"; touch $OUT/TRIPPED; docker kill $NAME >/dev/null; return; }
    bad && { log "!! GUARD $n: ccs reset / job timeout"; sudo -n dmesg | grep -E 'engine_class=ccs|Check job timeout' | tail -5 > $OUT/kernel.txt; touch $OUT/TRIPPED; docker kill $NAME >/dev/null; return; }
  done; }

# arm NAME BENCH(1|0) FLAGS...
arm(){ local n=$1 bench=$2; shift 2
  [ -e $OUT/TRIPPED ] && { log "skip $n: guard tripped earlier"; return; }
  $L/card2-empty.sh 120 || { touch $OUT/TRIPPED; return; }
  docker run -d --name $NAME --memory=40g --memory-swap=40g --ulimit memlock=-1 \
    --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
    -e ZE_AFFINITY_MASK=1 -e ALLOW_B60_EXPERIMENT=1 \
    -v /home/srmiles/.cache/huggingface:/root/.cache/huggingface -p 0.0.0.0:$PORT:8000 \
    $IMG $MODEL $BASE "$@" >/dev/null || { log "$n: docker run failed"; return; }
  log "$n started: $*"; guard $n & WPID=$!
  local ok=0; for i in $(seq 1 180); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:$PORT/health)" = 200 ] && { ok=1; break; }
    docker ps -q -f name=^$NAME$ | grep -q . || break; sleep 5; done
  if [ $ok = 1 ]; then
    log "$n healthy after ~$((i*5))s; $(docker logs $NAME 2>&1 | grep -m1 -E '^b70-serve: ready' | grep -oE 'speculative decoding [a-z0-9]+|context [0-9]+ ids' | tr '\n' ' ')"
    curl -s -m 300 localhost:$PORT/v1/chat/completions -H 'content-type: application/json' \
      -d '{"messages":[{"role":"user","content":"Write a Python function that returns the n-th Fibonacci number iteratively."}],"max_tokens":300,"temperature":0,"reasoning_effort":"'$EFFORT'"}' > $OUT/$n.sample.json
    if [ $bench = 1 ]; then
      python3 $BC --api openai --port $PORT --name $n --card $DEV --out $OUT/$n.json > $OUT/$n.log 2>&1 & HPID=$!
      while kill -0 $HPID 2>/dev/null; do [ -e $OUT/TRIPPED ] && kill $HPID; sleep 5; done; wait $HPID; log "$n harness rc=$?"; HPID=
    fi
  else log "!! $n not healthy (exited or 15 min)"; fi
  kill $WPID 2>/dev/null; WPID=; log "$n peak VRAM MiB: $(sort -n $OUT/$n.vram 2>/dev/null | tail -1)"; teardown $n; }

docker stop -t 120 llamacpp-nemotron >/dev/null; log "STOPPED nemotron"

MODEL=urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ; EFFORT=off
arm q4-dflash   0 --max-len auto --spec auto
arm q4-solo     0 --max-len auto --spec off
MODEL=urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ; EFFORT=off
arm q27-solo    0 --max-len auto --spec off
arm q27-mtp     0 --max-len auto --spec mtp
arm q27-dflash  0 --max-len auto --spec auto
MODEL=thinkingmachines/Inkling-2-Mini; EFFORT=none
arm ink-solo    0 --max-len auto --spec off
arm ink-dflash  0 --max-len auto --spec auto
[ -e $OUT/TRIPPED ] && log "!! a guard tripped; see above"
