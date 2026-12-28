#!/usr/bin/env bash
# Build PR #32766 head 957aeb2 + rectangular SYCL GDN on the fast disk, using the toolchain inside the bench image (root disk is 99 % full).
set -euo pipefail
R=/srv/fast/models/dory2-4b
docker run --rm --name dory-build --user "$(id -u):$(id -g)" -e HOME=/tmp -e SYCL_PROGRAM_COMPILE_OPTIONS=-cl-fp32-correctly-rounded-divide-sqrt \
  -v $R/src:/src --entrypoint bash llama.cpp:sycl-f16-e339c7d31-clean -c '
  set -e; cd /src; git config --global --add safe.directory /src
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
  cmake --build build --config Release -j6 --target ggml-sycl llama-server llama-bench test-backend-ops
  cmake --build build --config Release -j6 --target $(cmake --build build --target help | grep -oE "ggml-cpu-[a-z0-9_]+" | sort -u)'
echo BUILDDONE
