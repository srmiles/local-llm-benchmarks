#!/usr/bin/env bash
cd /tmp/prodprobe
snap(){ echo "== $1 $(date -u +%T) cat=$(curl -s localhost:8009/metrics | awk '/^llamacpp:prompt_tokens_total/{p=$2} /^llamacpp:n_decode_total/{d=$2} END{print p"/"d}') emb=$(curl -s localhost:8004/metrics | awk '/^llamacpp:prompt_tokens_total/{print $2}') rr=$(curl -s localhost:8008/metrics | awk '/^te_request_count/{s+=$2} END{print s}')"; }
snap before-e2b
python3 /tmp/bench-candidate.py --port 8009 --name e2b-b580-llm2 --card 0 --out e2b-b580-llm2.json > e2b.log 2>&1; echo "e2b rc=$?"
snap after-e2b
python3 /tmp/probe.py embed --port 8004 | tee embed.json
snap after-embed
python3 /tmp/probe.py rerank --port 8008 | tee rerank.json
snap after-rerank
echo ALLDONE
