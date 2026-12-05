#!/usr/bin/env bash
# 2026-12-05: Qwen4-35B-A3B (qwen4_moe, PR #33626) on card 2, image e339c7d31-clean (also :8011 prod since 00:04Z).
# unsloth UD-Q3_K_XL (core 18.03 GiB, shard 1) + IQ4_NL per-layer n-gram table (shard 2, 10.73 GiB) kept in RAM via -ot per_layer_token_embd=CPU.
# Arms: solo, + MTP Q8_0 (n-max 7 / p-min 0.6, Nemotron prod config). Guards: card2-empty, split check, ccs/frozen watcher.
set -uo pipefail
OUT=/data/llm/benchmarks/qwen4-35b-20261205
IMG=llama.cpp:sycl-f16-e339c7d31-clean; FULL=$IMG-full
L=/data/llm/repos/local-llm-benchmarks/configs/launchers; BC=/data/llm/benchmarks/bench-candidate.py
DQ=/data/llm/benchmarks/bench-models/qwen4-35b-a3b; MQ=Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf; DRQ=mtp-Qwen4-35B-A3B-Q8_0.gguf
OT="-ot per_layer_token_embd=CPU"
DR=(docker run --rm --memory=40g --memory-swap=40g --device /dev/dri -e ZE_AFFINITY_MASK=1 -e ONEAPI_DEVICE_SELECTOR=level_zero:0 -v /data/llm:/data/llm -v /data/llm/cache/neo:/root/.cache/neo_compiler_cache)
log(){ echo "== $(date -u +%FT%TZ) $*"; }
until grep -q ALLDONE /data/llm/build/dl-qwen4-35b-20261205.log; do pgrep -f dl-qwen4-35b >/dev/null || { log "download died"; exit 1; }; sleep 30; done
restore(){ log "teardown + restore nemotron"; [ -n "${WPID:-}" ] && kill $WPID 2>/dev/null; [ -n "${HPID:-}" ] && kill $HPID 2>/dev/null
  /data/llm/launch/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1
  docker start llamacpp-nemotron >/dev/null; for i in $(seq 1 40); do [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:8011/health)" = 200 ] && { log "nemotron health 200"; return; }; sleep 5; done; log "!! nemotron NOT healthy"; }
trap restore EXIT
RESETS0=$(sudo -n dmesg | grep -c 'engine_class=ccs')
reset_new(){ [ "$(sudo -n dmesg | grep -c 'engine_class=ccs')" -gt "$RESETS0" ]; }
DEV=$(xpu-smi discovery 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && /Device Name/ {id=$1} /PCI BDF Address: 0000:0b:00.0/{print id; exit}')
docker stop -t 120 llamacpp-nemotron >/dev/null; log "STOPPED nemotron"; $L/card2-empty.sh 120 || exit 1

log "split check"
timeout 400 "${DR[@]}" -e GGML_SCHED_DEBUG=2 --entrypoint /app/llama-completion $FULL -m $DQ/$MQ $OT -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -n 4 --temp 0 -no-cnv -lv 4 -p "Hello" > $OUT/split.out 2> $OUT/split.err
SP=$(grep -oE 'splits = [0-9]+' $OUT/split.err | head -1 | grep -oE '[0-9]+'); log "split rc=$? splits=${SP:-?}"
[ -n "$SP" ] && [ "$SP" -gt 150 ] && { log "SPLIT GATE: CPU fallback, skip harness"; SKIP=1; }

watch(){ local last=-1 since=$(date +%s)
  while sleep 5; do
    reset_new && { log "!! WATCHER: new ccs reset"; kill $HPID 2>/dev/null; return; }
    m=$(curl -s -m 4 localhost:8020/metrics); d=$(echo "$m" | awk '/^llamacpp:n_decode_total/{print $2}'); r=$(echo "$m" | awk '/^llamacpp:requests_processing/{print int($2)}')
    if [ "${r:-0}" -gt 0 ] && [ "$d" = "$last" ]; then [ $(( $(date +%s) - since )) -ge 60 ] && { log "!! WATCHER: n_decode_total frozen 60s"; kill $HPID 2>/dev/null; return; }; else last=$d; since=$(date +%s); fi
  done; }
arm(){ local N=$1 DRAFT=$2 SA=$3
  reset_new && { log "skip $N: ccs reset earlier"; return; }
  $L/card2-empty.sh 120 || return
  env MODEL_DIR=$DQ MODEL=$MQ DRAFT=$DRAFT SPEC_ARGS="$SA" EXTRA_ARGS="$OT" MEM=40g IMAGE=$IMG NAME=llamacpp-bench CTX=131072 ALIAS=$N $L/bench-slot.sh
  local ok=0; for i in $(seq 1 90); do st=$(docker inspect -f '{{.State.Health.Status}}/{{.State.Running}}' llamacpp-bench 2>/dev/null || echo gone); case $st in healthy/*) ok=1; break;; */false|gone) break;; esac; sleep 10; done
  [ $ok = 1 ] || { log "$N failed to start"; docker logs llamacpp-bench > $OUT/$N.server.log 2>&1; /data/llm/launch/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1; return; }
  log "$N healthy"
  curl -s -m 120 localhost:8020/v1/chat/completions -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"Write a Python function that returns the n-th Fibonacci number iteratively."}],"max_tokens":300,"temperature":0}' > $OUT/$N.sample.json
  python3 $BC --port 8020 --name $N --card $DEV --out $OUT/$N.json > $OUT/$N.log 2>&1 & HPID=$!
  watch & WPID=$!; wait $HPID; log "$N harness rc=$?"; kill $WPID 2>/dev/null; WPID=
  docker logs llamacpp-bench > $OUT/$N.server.log 2>&1
  /data/llm/launch/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1; }
if [ -z "${SKIP:-}" ]; then
  arm qwen4-35b-solo "" ""
  arm qwen4-35b-mtp $DRQ "--spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.6"
  if ! reset_new && $L/card2-empty.sh 120 >/dev/null; then log "llama-bench"
    timeout 900 "${DR[@]}" --entrypoint /app/llama-bench $FULL -m $DQ/$MQ $OT -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 -p 512,4096 -n 128 -r 3 -o md > $OUT/llama-bench-qwen4.md 2> $OUT/llama-bench-qwen4.err; log "llama-bench rc=$?"; fi
fi
reset_new && { log "!! ccs reset(s) during window"; sudo -n dmesg | grep engine_class=ccs | tail -5 > $OUT/kernel-resets.txt; }
log DONE
