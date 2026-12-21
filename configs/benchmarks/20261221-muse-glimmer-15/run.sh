#!/usr/bin/env bash
# 2026-12-21: Muse Glimmer 1.5 30B (dense, muse-glimmer arch, llama.cpp #26841) on card 2, image e339c7d31-clean.
# meta-models/Muse-Glimmer-1.5-30B-GGUF: INT4-Q4_K (14.61 GiB) + DFlash-2 drafter Q4_K (1.75 GiB). Text only (no mmproj).
# Arms: solo, + draft-dflash2. llamacpp-nemotron was already exited (3 days) before this window: not stopped, not restored.
# Guards: card2-empty, split check, ccs/frozen watcher.
set -uo pipefail
OUT=/data/llm/benchmarks/muse-glimmer-15-20261221
IMG=llama.cpp:sycl-f16-e339c7d31-clean; FULL=$IMG-full
L=/data/llm/launch; BC=/data/llm/benchmarks/bench-candidate.py
DQ=/data/llm/benchmarks/bench-models/muse-glimmer-15; MQ=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf; DRQ=dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
DR=(docker run --rm --memory=40g --memory-swap=40g --device /dev/dri -e ZE_AFFINITY_MASK=1 -e ONEAPI_DEVICE_SELECTOR=level_zero:0 -v /data/llm:/data/llm -v /data/llm/cache/neo:/root/.cache/neo_compiler_cache)
log(){ echo "== $(date -u +%FT%TZ) $*"; }
until grep -q ALLDONE /data/llm/build/dl-muse-glimmer-15.log; do systemctl --user is-active -q dl-muse-glimmer-15 || { log "download died"; exit 1; }; sleep 30; done
cleanup(){ log "teardown"; [ -n "${WPID:-}" ] && kill $WPID 2>/dev/null; [ -n "${HPID:-}" ] && kill $HPID 2>/dev/null
  $L/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1; }
trap cleanup EXIT
RESETS0=$(sudo -n dmesg | grep -c 'engine_class=ccs')
reset_new(){ [ "$(sudo -n dmesg | grep -c 'engine_class=ccs')" -gt "$RESETS0" ]; }
DEV=$(xpu-smi discovery 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && /Device Name/ {id=$1} /PCI BDF Address: 0000:0b:00.0/{print id; exit}')
$L/card2-empty.sh 120 || exit 1

log "split check"
timeout 400 "${DR[@]}" -e GGML_SCHED_DEBUG=2 --entrypoint /app/llama-completion $FULL -m $DQ/$MQ -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 4096 -n 4 --temp 0 -no-cnv -lv 4 -p "Hello" > $OUT/split.out 2> $OUT/split.err
SP=$(grep -oE 'splits = [0-9]+' $OUT/split.err | head -1 | grep -oE '[0-9]+'); log "splits=${SP:-?}"
[ -n "$SP" ] && [ "$SP" -gt 150 ] && { log "SPLIT GATE: CPU fallback, skip harness"; exit 1; }

watch(){ local last=-1 since=$(date +%s)
  while sleep 5; do
    reset_new && { log "!! WATCHER: new ccs reset"; kill $HPID 2>/dev/null; return; }
    m=$(curl -s -m 4 localhost:8020/metrics); d=$(echo "$m" | awk '/^llamacpp:n_decode_total/{print $2}'); r=$(echo "$m" | awk '/^llamacpp:requests_processing/{print int($2)}')
    if [ "${r:-0}" -gt 0 ] && [ "$d" = "$last" ]; then [ $(( $(date +%s) - since )) -ge 60 ] && { log "!! WATCHER: n_decode_total frozen 60s"; kill $HPID 2>/dev/null; return; }; else last=$d; since=$(date +%s); fi
  done; }
arm(){ local N=$1 DRAFT=$2 SA=$3
  reset_new && { log "skip $N: ccs reset earlier"; return; }
  $L/card2-empty.sh 120 || return
  env MODEL_DIR=$DQ MODEL=$MQ DRAFT=$DRAFT SPEC_ARGS="$SA" EXTRA_ARGS="${XA:-}" MEM=40g IMAGE=$IMG NAME=llamacpp-bench CTX=${CTX_OVR:-131072} ALIAS=$N $L/bench-slot.sh
  local ok=0; for i in $(seq 1 90); do st=$(docker inspect -f '{{.State.Health.Status}}/{{.State.Running}}' llamacpp-bench 2>/dev/null || echo gone); case $st in healthy/*) ok=1; break;; */false|gone) break;; esac; sleep 10; done
  [ $ok = 1 ] || { log "$N failed to start"; docker logs llamacpp-bench > $OUT/$N.server.log 2>&1; $L/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1; return; }
  log "$N healthy"
  curl -s -m 120 localhost:8020/v1/chat/completions -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"Write a Python function that returns the n-th Fibonacci number iteratively."}],"max_tokens":300,"temperature":0}' > $OUT/$N.sample.json
  python3 $BC --port 8020 --name $N --card $DEV --out $OUT/$N.json > $OUT/$N.log 2>&1 & HPID=$!
  watch & WPID=$!; wait $HPID; log "$N harness rc=$?"; kill $WPID 2>/dev/null; WPID=
  docker logs llamacpp-bench > $OUT/$N.server.log 2>&1
  $L/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1; }

arm muse-glimmer-15-solo "" ""
arm muse-glimmer-15-dflash2 $DRQ "--spec-type draft-dflash2"
# ponytail: no ctx sweep; if 128K OOMs, rerun the failed arm with CTX_OVR=65536
reset_new && { log "!! ccs reset(s) during window"; sudo -n dmesg | grep engine_class=ccs | tail -5 > $OUT/kernel-resets.txt; }
log DONE
