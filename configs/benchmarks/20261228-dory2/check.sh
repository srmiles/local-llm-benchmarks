#!/usr/bin/env bash
# Gate before benching: thin image, GDN op tests SYCL vs CPU, scheduler split count, one real answer. Card 2 under gpu1.lock.
set -uo pipefail
R=/srv/fast/models/dory2-4b; OUT=/data/llm/benchmarks/dory2-20261228; BASE=llama.cpp:sycl-f16-e339c7d31-clean; IMG=llama.cpp:sycl-f16-pr32766-dory-rectgdn; L=/data/llm/launch
mkdir -p $OUT $R/ctx; rm -rf $R/ctx/lib; mkdir $R/ctx/lib
find $R/src/build -name '*.so*' -exec cp -P {} $R/ctx/lib/ \; ; cp $R/src/build/bin/{llama-server,llama-bench,test-backend-ops} $R/ctx/lib/
printf 'FROM %s\nRUN rm -f /app/*.so* /app/llama /app/llama-server\nCOPY lib/ /app/\n' $BASE > $R/ctx/Dockerfile
du -sh $R/ctx/lib; docker build -q -t $IMG $R/ctx || exit 1
exec 9>>/srv/fast/gpu1.lock; flock -w 600 9 || { echo "lock busy"; exit 1; }
$L/card2-empty.sh 60 || exit 1
G="--device /dev/dri --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) -e ZE_AFFINITY_MASK=1 -e ONEAPI_DEVICE_SELECTOR=level_zero:0 -e GGML_SYCL_MMVQ_MAX_COLS=8 -e GGML_SYCL_ENABLE_XMX_ESIMD=1 -e NEO_CACHE_PERSISTENT=1 -v /data/llm/cache/neo:/root/.cache/neo_compiler_cache"
docker run --rm --name dory-ops --network none $G --entrypoint /app/test-backend-ops $IMG test -o GATED_DELTA_NET -b SYCL0 > $OUT/ops.log 2>&1; echo "ops rc=$?"
sed 's/\x1b\[[0-9;]*m//g' $OUT/ops.log | grep -E "key_size" ; sed 's/\x1b\[[0-9;]*m//g' $OUT/ops.log | grep -E "FAIL|tests passed|Backend SYCL|not supported" | sort | uniq -c | tail -20
for k in 1 2 4; do
  docker run --rm --name dory-split --network none $G -e GGML_SCHED_DEBUG=2 -v $R/models:/models:ro --entrypoint /app/llama-server $IMG -m /models/Dory2.0-4B-Q8_0.gguf -ngl 99 -c 8192 --parallel 1 -fa on -ctk q8_0 -ctv q8_0 \
    --override-kv "dory2.num_loops=int:$k,dory2.recurrent_kv_cache_mode=str:per_loop" --port 8000 -v > $OUT/split-k$k.log 2>&1 & P=$!
  for i in $(seq 40); do sleep 2; grep -qE "server is listening|error|exiting" $OUT/split-k$k.log && break; done; $L/gpu-teardown.sh dory-split 20; wait $P
  echo "k=$k: $(grep -oE 'graph (nodes|splits) *= *[0-9]+[^,]*' $OUT/split-k$k.log | sort -u | tr '\n' ' ') cpu-splits=$(grep -cE 'SPLIT #[0-9]+: CPU' $OUT/split-k$k.log) $(grep -oE 'SPLIT #[0-9]+: [A-Za-z0-9]+' $OUT/split-k$k.log | awk '{print $3}' | sort | uniq -c | tr '\n' ' ')"
done
echo CHECKDONE
