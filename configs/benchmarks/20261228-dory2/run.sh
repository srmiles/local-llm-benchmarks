#!/usr/bin/env bash
# 2026-12-28: Nemotron-Labs Dory 2.0 4B at 1/2/4 loops, Q8_0 and Q4_K_M, PR #32766 + rectangular SYCL GDN. No drafter (self-speculation is vLLM only).
set -uo pipefail
R=/srv/fast/models/dory2-4b; OUT=/data/llm/benchmarks/dory2-20261228; IMG=llama.cpp:sycl-f16-pr32766-dory-rectgdn
L=/data/llm/launch; BC=/data/llm/benchmarks/bench-candidate.py
log(){ echo "== $(date -u +%FT%TZ) $*"; }
exec 9>>/srv/fast/gpu1.lock; flock -w 7200 9 || { log "gpu1.lock not acquired"; exit 1; }; log "holding gpu1.lock"
cleanup(){ log "teardown"; [ -n "${WPID:-}" ] && kill $WPID 2>/dev/null; [ -n "${HPID:-}" ] && kill $HPID 2>/dev/null; $L/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; }
trap cleanup EXIT
RESETS0=$(sudo -n dmesg | grep -c 'engine_class=ccs')
reset_new(){ [ "$(sudo -n dmesg | grep -c 'engine_class=ccs')" -gt "$RESETS0" ]; }
DEV=$(xpu-smi discovery 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && /Device Name/ {id=$1} /PCI BDF Address: 0000:0b:00.0/{print id; exit}')
sed -e 's#/data/llm/benchmarks/lightning-drafters-20261224/#'$OUT'/#' /data/llm/benchmarks/lightning-drafters-20261224/probe.py > $OUT/probe.py
watch(){ local last=-1 since=$(date +%s)
  while sleep 5; do
    reset_new && { log "!! WATCHER: new ccs reset"; kill $HPID 2>/dev/null; return; }
    m=$(curl -s -m 4 localhost:8020/metrics); d=$(echo "$m" | awk '/^llamacpp:n_decode_total/{print $2}'); r=$(echo "$m" | awk '/^llamacpp:requests_processing/{print int($2)}')
    if [ "${r:-0}" -gt 0 ] && [ "$d" = "$last" ]; then [ $(( $(date +%s) - since )) -ge 60 ] && { log "!! WATCHER: n_decode_total frozen 60s"; kill $HPID 2>/dev/null; return; }; else last=$d; since=$(date +%s); fi
  done; }
guarded(){ "$@" & HPID=$!; watch & WPID=$!; wait $HPID; local rc=$?; kill $WPID 2>/dev/null; WPID=; HPID=; return $rc; }
arm(){ local N=$1 M=$2 K=$3 WHAT=$4
  reset_new && { log "skip $N: ccs reset earlier"; return; }
  $L/card2-empty.sh 120 || return
  env MODEL_DIR=$R/models MODEL=$M MEM=16g IMAGE=$IMG CTX=131072 ALIAS=$N EXTRA_ARGS="--override-kv dory2.num_loops=int:$K,dory2.recurrent_kv_cache_mode=str:per_loop --reasoning auto --predict 6000" $L/bench-slot.sh
  local ok=0; for i in $(seq 1 60); do st=$(docker inspect -f '{{.State.Health.Status}}/{{.State.Running}}' llamacpp-bench 2>/dev/null || echo gone); case $st in healthy/*) ok=1; break;; */false|gone) break;; esac; sleep 3; done
  if [ $ok = 1 ]; then log "$N healthy"
    [[ $WHAT == *h* ]] && { guarded python3 $BC --port 8020 --name $N --card $DEV --out $OUT/$N.json > $OUT/$N.log 2>&1; log "$N harness rc=$?"; }
    [[ $WHAT == *p* ]] && ! reset_new && { guarded python3 $OUT/probe.py $N > $OUT/$N.probe.log 2>&1; log "$N probe rc=$?"; }
    [[ $WHAT == *r* ]] && ! reset_new && { guarded python3 $R/reason.py $OUT/$N.reason.json > $OUT/$N.reason.log 2>&1; log "$N reason rc=$? $(tail -1 $OUT/$N.reason.log)"; }
  else log "$N failed to start"; fi
  docker logs llamacpp-bench > $OUT/$N.server.log 2>&1; $L/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; }
Q8=Dory2.0-4B-Q8_0.gguf; Q4=Dory2.0-4B-Q4_K_M.gguf
arm q8-k2 $Q8 2 hpr
arm q8-k1 $Q8 1 hpr
arm q8-k4 $Q8 4 hpr
arm q4-k2 $Q4 2 hp
arm q4-k1 $Q4 1 h
arm q4-k4 $Q4 4 h
reset_new && log "!! ccs reset(s) during window"
log DONE
