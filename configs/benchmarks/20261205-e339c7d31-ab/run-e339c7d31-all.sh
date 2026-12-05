#!/usr/bin/env bash
# 2026-12-05: runbook step 5 A/B before promoting e339c7d31-clean beyond :8011. Card 2 :8020, 4 prod models, 2 rounds (r2 reverses order).
#   prod  = llama.cpp:sycl-f16-5851a8e50-patched-dc0403520 (5 slots)   clean = llama.cpp:sycl-f16-e339c7d31-clean (:8011 since 00:04Z)
# Takes :8011 down for the window; restores in trap. card2-empty before every run; stops on a new ccs reset.
set -uo pipefail
PROD=llama.cpp:sycl-f16-5851a8e50-patched-dc0403520; CLEAN=llama.cpp:sycl-f16-e339c7d31-clean
D=/data/llm/benchmarks/20261205-e339c7d31; L=/data/llm/repos/local-llm-benchmarks/configs/launchers
RESETS0=$(sudo -n dmesg | grep -c 'engine_class=ccs')
restore() { /data/llm/launch/gpu-teardown.sh llamacpp-bench 30 >/dev/null 2>&1; docker rm -f llamacpp-bench >/dev/null 2>&1; echo "== $(date -u +%FT%TZ) restoring llamacpp-nemotron =="; docker start llamacpp-nemotron
  for i in $(seq 1 40); do [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:8011/health)" = 200 ] && { echo "nemotron health 200"; return; }; sleep 5; done; echo "!! nemotron NOT healthy"; }
trap restore EXIT
echo "== $(date -u +%FT%TZ) stopping llamacpp-nemotron =="; docker stop -t 120 llamacpp-nemotron
one() { if [ "$(sudo -n dmesg | grep -c 'engine_class=ccs')" -gt "$RESETS0" ]; then echo "!! ccs reset seen, skipping $1 $3"; return; fi
  $L/card2-empty.sh 120 || { echo "!! card2 not empty"; return; }
  MODELS=$1 IMAGE=$2 LABEL=$3 OUT=$4 timeout -k 60 1200 /data/llm/benchmarks/run-e339c7d31-ab.sh
  local rc=$?; if [[ $rc -eq 124 || $rc -eq 137 ]]; then echo "!! TIMEOUT $1 $3"; /data/llm/launch/gpu-teardown.sh llamacpp-bench 30 || true; fi; }
for m in ornith e2b gemma26b nemotron; do one $m $PROD prod $D/r1; one $m $CLEAN clean $D/r1; done
for m in ornith e2b gemma26b nemotron; do one $m $CLEAN clean $D/r2; one $m $PROD prod $D/r2; done
echo "-- ccs resets this window: $(( $(sudo -n dmesg | grep -c 'engine_class=ccs') - RESETS0 ))"
echo "ALLDONE $(date -u +%FT%TZ)"
