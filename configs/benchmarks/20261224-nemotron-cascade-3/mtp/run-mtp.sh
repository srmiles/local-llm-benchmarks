#!/usr/bin/env bash
# 2026-12-24 follow-up 3: community distilled MTP head for Cascade 3 (converted by make-mtp-gguf.py) vs Lightning's head with
# Cascade's embeddings, vs solo. Code/prose probe on every arm; harness on the first distilled arm only.
set -uo pipefail
OUT=/data/llm/benchmarks/nemotron-cascade-3-20261224/mtp
MD3=mtp-cascade3-distilled-Q8_0.gguf; MG3=mtp-cascade3-graft-Q8_0.gguf
IMG=llama.cpp:sycl-f16-e339c7d31-clean; FULL=$IMG-full
L=/data/llm/launch; BC=/data/llm/benchmarks/bench-candidate.py
DC=/srv/fast/models/nemotron-cascade-3-30b-a3b; MC=Nemotron-Labs-Cascade-3-30B-A3B-Q4_0.gguf; DFC=Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-Q8_0.gguf
DN=/data/llm/nemotron-3.5-lightning-30b-a3b-GGUF; MN=NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf; MTP=mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf
DR=(docker run --rm --memory=40g --memory-swap=40g --device /dev/dri -e ZE_AFFINITY_MASK=1 -e ONEAPI_DEVICE_SELECTOR=level_zero:0 -v /data/llm:/data/llm -v /srv/fast/models:/srv/fast/models:ro -v /data/llm/cache/neo:/root/.cache/neo_compiler_cache)
log(){ echo "== $(date -u +%FT%TZ) $*"; }
until grep -q ALLDONE /data/llm/build/dl-cascade-3.log; do systemctl --user is-active -q dl-cascade-3 || { grep -q ALLDONE /data/llm/build/dl-cascade-3.log && break; log "download died"; exit 1; }; sleep 15; done
exec 9>>/srv/fast/gpu1.lock; flock -w 7200 9 || { log "gpu1.lock not acquired"; exit 1; }; log "holding gpu1.lock"
cleanup(){ log "teardown"; [ -n "${WPID:-}" ] && kill $WPID 2>/dev/null; [ -n "${HPID:-}" ] && kill $HPID 2>/dev/null
  $L/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1; }
trap cleanup EXIT
RESETS0=$(sudo -n dmesg | grep -c 'engine_class=ccs')
reset_new(){ [ "$(sudo -n dmesg | grep -c 'engine_class=ccs')" -gt "$RESETS0" ]; }
DEV=$(xpu-smi discovery 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && /Device Name/ {id=$1} /PCI BDF Address: 0000:0b:00.0/{print id; exit}')
# code/prose probe: the 2026-08-22 script pointed at the bench slot
sed -e 's#localhost:8011#localhost:8020#; s#"llamacpp-nemotron"#"llamacpp-bench"#g; s#/data/llm/benchmarks/20260822-codetune/{tag}.json#'$OUT'/{tag}.probe.json#' /data/llm/benchmarks/probe-codetune.py > $OUT/probe.py
$L/card2-empty.sh 120 || exit 1
watch(){ local last=-1 since=$(date +%s)
  while sleep 5; do
    reset_new && { log "!! WATCHER: new ccs reset"; kill $HPID 2>/dev/null; return; }
    m=$(curl -s -m 4 localhost:8020/metrics); d=$(echo "$m" | awk '/^llamacpp:n_decode_total/{print $2}'); r=$(echo "$m" | awk '/^llamacpp:requests_processing/{print int($2)}')
    if [ "${r:-0}" -gt 0 ] && [ "$d" = "$last" ]; then [ $(( $(date +%s) - since )) -ge 60 ] && { log "!! WATCHER: n_decode_total frozen 60s"; kill $HPID 2>/dev/null; return; }; else last=$d; since=$(date +%s); fi
  done; }
guarded(){ "$@" & HPID=$!; watch & WPID=$!; wait $HPID; local rc=$?; kill $WPID 2>/dev/null; WPID=; HPID=; return $rc; }
arm(){ local N=$1 MD=$2 M=$3 DRAFT=$4 SA=$5
  reset_new && { log "skip $N: ccs reset earlier"; return; }
  $L/card2-empty.sh 120 || return
  env MODEL_DIR=$MD MODEL=$M DRAFT=$DRAFT SPEC_ARGS="$SA" MEM=40g IMAGE=$IMG NAME=llamacpp-bench CTX=131072 ALIAS=$N $L/bench-slot.sh
  local ok=0; for i in $(seq 1 90); do st=$(docker inspect -f '{{.State.Health.Status}}/{{.State.Running}}' llamacpp-bench 2>/dev/null || echo gone); case $st in healthy/*) ok=1; break;; */false|gone) break;; esac; sleep 10; done
  if [ $ok = 1 ]; then log "$N healthy"
    curl -s -m 120 localhost:8020/v1/chat/completions -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"Write a Python function that returns the n-th Fibonacci number iteratively."}],"max_tokens":300,"temperature":0}' > $OUT/$N.sample.json
    [ -n "${HARNESS:-}" ] && { guarded python3 $BC --port 8020 --name $N --card $DEV --out $OUT/$N.json > $OUT/$N.log 2>&1; log "$N harness rc=$?"; }
    reset_new || { guarded python3 $OUT/probe.py $N > $OUT/$N.probe.log 2>&1; log "$N probe rc=$?"; }
  else log "$N failed to start"; fi
  docker logs llamacpp-bench > $OUT/$N.server.log 2>&1
  $L/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1; }

HARNESS=1
arm distilled-n3-p06 $DC $MC $MD3 "--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.6"
HARNESS=
arm distilled-n7-p06 $DC $MC $MD3 "--spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.6"
arm distilled-n3-p0 $DC $MC $MD3 "--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0"
arm distilled-n3-p08 $DC $MC $MD3 "--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.8"
arm graft-cascade-embd-n7-p06 $DC $MC $MG3 "--spec-type draft-mtp --spec-draft-n-max 7 --spec-draft-p-min 0.6"
arm solo-r3 $DC $MC "" ""
export EXTRA_ARGS="--reasoning on"  # the head was distilled on thinking + tool-call traces
arm distilled-n3-p06-think $DC $MC $MD3 "--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.6"
reset_new && log "!! ccs reset(s) during window"
log DONE
