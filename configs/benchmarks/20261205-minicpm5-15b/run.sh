#!/usr/bin/env bash
# 2026-12-05: MiniCPM5-15B-A2.5B (minicpm5_moe) on card 2, clean master e339c7d31. Arms: 15B solo, 15B+DSpark, 2B+DSpark control.
# Guards from 20261122 window: card2-empty before every launch, split check (#69), ccs-reset / frozen-decode watcher (#66b).
set -uo pipefail
OUT=/data/llm/benchmarks/minicpm5-15b-20261205
IMG=llama.cpp:sycl-f16-e339c7d31-clean; FULL=$IMG-full
L=/data/llm/repos/local-llm-benchmarks/configs/launchers; BC=/data/llm/benchmarks/bench-candidate.py
D15=/data/llm/benchmarks/bench-models/minicpm5-15b-a2.5b; M15=MiniCPM5-15B-A2.5B-Q4_0.gguf; DR15=MiniCPM5-15B-A2.5B-DSpark.gguf
D2=/data/llm/MiniCPM5-2B-GGUF; M2=MiniCPM5-2B-Q4_K_M.gguf; DR2=MiniCPM5-2B-DSpark-Q8_0.gguf
DN=/data/llm/nemotron-3.5-lightning-30b-a3b-GGUF; MN=NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf
SPEC="--spec-type draft-dspark --spec-draft-n-max 7 --spec-draft-p-min 0.6"
log(){ echo "== $(date -u +%FT%TZ) $*"; }
for f in /data/llm/build/build-e339c7d31.log /data/llm/build/dl-minicpm5-15b-20261205.log; do
  until grep -q ALLDONE $f; do grep -qE 'ERROR|curl: \(' $f && { log "prereq failed: $f"; exit 1; }; sleep 30; done; done
docker image inspect $IMG $FULL >/dev/null || { log "image missing"; exit 1; }
restore(){ log "teardown + restore nemotron"; [ -n "${WPID:-}" ] && kill $WPID 2>/dev/null; [ -n "${HPID:-}" ] && kill $HPID 2>/dev/null
  /data/llm/launch/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1
  docker start llamacpp-nemotron >/dev/null; for i in $(seq 1 40); do [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:8011/health)" = 200 ] && { log "nemotron health 200"; return; }; sleep 5; done; log "!! nemotron NOT healthy"; }
trap restore EXIT
RESETS0=$(sudo -n dmesg | grep -c 'engine_class=ccs')
reset_new(){ [ "$(sudo -n dmesg | grep -c 'engine_class=ccs')" -gt "$RESETS0" ]; }
DEV=$(xpu-smi discovery 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && /Device Name/ {id=$1} /PCI BDF Address: 0000:0b:00.0/{print id; exit}')
docker stop -t 120 llamacpp-nemotron >/dev/null; log "STOPPED nemotron"; $L/card2-empty.sh 120 || exit 1
drun(){ docker run --rm --device /dev/dri -e ZE_AFFINITY_MASK=1 -e ONEAPI_DEVICE_SELECTOR=level_zero:0 -v /data/llm:/data/llm -v /docker/llm-cold-models:/docker/llm-cold-models -v /data/llm/cache/neo:/root/.cache/neo_compiler_cache "$@"; }

log "split check 15B"
timeout 200 drun --entrypoint /app/llama-completion $FULL -m $D15/$M15 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -n 4 --temp 0 -no-cnv -lv 4 -p "Hello" > $OUT/split.out 2> $OUT/split.err
SP=$(grep -oE 'splits = [0-9]+' $OUT/split.err | head -1 | grep -oE '[0-9]+'); log "splits=${SP:-?}"
[ -n "$SP" ] && [ "$SP" -gt 150 ] && { log "SPLIT GATE: CPU fallback, skip harness"; SKIP=1; }
$L/card2-empty.sh 120 || exit 1

watch(){ local last=-1 since=$(date +%s)
  while sleep 5; do
    reset_new && { log "!! WATCHER: new ccs reset"; kill $HPID 2>/dev/null; return; }
    m=$(curl -s -m 4 localhost:8020/metrics); d=$(echo "$m" | awk '/^llamacpp:n_decode_total/{print $2}'); r=$(echo "$m" | awk '/^llamacpp:requests_processing/{print int($2)}')
    if [ "${r:-0}" -gt 0 ] && [ "$d" = "$last" ]; then [ $(( $(date +%s) - since )) -ge 60 ] && { log "!! WATCHER: n_decode_total frozen 60s"; kill $HPID 2>/dev/null; return; }; else last=$d; since=$(date +%s); fi
  done; }
arm(){ local N=$1 MD=$2 MF=$3 DRAFT=$4 SA=$5
  reset_new && { log "skip $N: ccs reset earlier"; return; }
  $L/card2-empty.sh 120 || return
  env MODEL_DIR=$MD MODEL=$MF DRAFT=$DRAFT SPEC_ARGS="$SA" IMAGE=$IMG NAME=llamacpp-bench CTX=131072 ALIAS=$N $L/bench-slot.sh
  local ok=0; for i in $(seq 1 60); do st=$(docker inspect -f '{{.State.Health.Status}}/{{.State.Running}}' llamacpp-bench 2>/dev/null || echo gone); case $st in healthy/*) ok=1; break;; */false|gone) break;; esac; sleep 10; done
  [ $ok = 1 ] || { log "$N failed to start"; docker logs llamacpp-bench > $OUT/$N.server.log 2>&1; /data/llm/launch/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; return; }
  log "$N healthy"
  curl -s localhost:8020/v1/chat/completions -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"Write a Python function that returns the n-th Fibonacci number iteratively."}],"max_tokens":300,"temperature":0}' > $OUT/$N.sample.json
  python3 $BC --port 8020 --name $N --card $DEV --out $OUT/$N.json > $OUT/$N.log 2>&1 & HPID=$!
  watch & WPID=$!; wait $HPID; log "$N harness rc=$?"; kill $WPID 2>/dev/null; WPID=
  docker logs llamacpp-bench > $OUT/$N.server.log 2>&1
  /data/llm/launch/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1; }
if [ -z "${SKIP:-}" ]; then
  arm minicpm5-15b-solo   $D15 $M15 ""    ""
  arm minicpm5-15b-dspark $D15 $M15 $DR15 "$SPEC"
fi
arm minicpm5-2b-dspark $D2 $M2 $DR2 "$SPEC"
lb(){ reset_new && return; $L/card2-empty.sh 120 >/dev/null || return; log "llama-bench $1"
  timeout 900 drun --entrypoint /app/llama-bench $FULL -m $2 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 -p 512,4096 -n 128 -r 3 -o md > $OUT/llama-bench-$1.md 2> $OUT/llama-bench-$1.err; log "llama-bench $1 rc=$?"; }
[ -z "${SKIP:-}" ] && lb minicpm5-15b $D15/$M15
lb nemotron-control $DN/$MN
reset_new && { log "!! ccs reset(s) during window"; sudo -n dmesg | grep engine_class=ccs | tail -5 > $OUT/kernel-resets.txt; }
log DONE
