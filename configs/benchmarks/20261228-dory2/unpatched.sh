#!/usr/bin/env bash
# Control: same binaries, but ggml-backend.cpp as in the PR (SYCL not in the rectangular-GDN allowlist), so GDN falls back to the CPU.
set -uo pipefail
R=/srv/fast/models/dory2-4b; OUT=/data/llm/benchmarks/dory2-20261228
until grep -q " DONE" $R/logs/run.log; do sleep 5; done; sleep 5
rm -rf $R/ctx2; mkdir -p $R/ctx2/lib; git -C $R/src show HEAD:ggml/src/ggml-backend.cpp > $R/ctx2/ggml-backend.cpp
docker run --rm --name dory-build2 --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v $R/src:/src -v $R/ctx2/ggml-backend.cpp:/src/ggml/src/ggml-backend.cpp:ro -v $R/ctx2:/out --entrypoint bash llama.cpp:sycl-f16-e339c7d31-clean -c "cd /src && cmake --build build -j6 --target ggml-base && cp -P build/bin/libggml-base.so* /out/lib/" | tail -2
touch $R/src/ggml/src/ggml-backend.cpp
printf "FROM llama.cpp:sycl-f16-pr32766-dory-rectgdn\nCOPY lib/ /app/\n" > $R/ctx2/Dockerfile; docker build -q -t llama.cpp:sycl-f16-pr32766-dory-unpatched $R/ctx2 || exit 1
sed -e "s#^IMG=.*##; s#IMG=llama.cpp:sycl-f16-pr32766-dory-rectgdn#IMG=llama.cpp:sycl-f16-pr32766-dory-unpatched#" -e "/^arm /d" -e "s#^reset_new && log#arm q8-k2-unpatched \$Q8 2 h\nreset_new \&\& log#" run.sh > run2.sh
bash run2.sh; echo CONTROLEND
