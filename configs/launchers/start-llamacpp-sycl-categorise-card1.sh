#!/usr/bin/env bash
# Gemma 4 E2B QAT Q4_0 + Google MTP — second categorise instance on card 1
# Paired with primary on card 2 :8009. Traefik round-robins across both.
# Same config shape as card 2; only device nodes + PORT differ.
# 2026-08-15: device-node isolated to card 1 (card1/renderD128) — selector stays
# level_zero:0 (only one device visible). Image aligned to b10256-safe like card 2.
set -euo pipefail
# 2026-08-16 01:45Z: --cache-ram 0 added — Gemma 4 SWA + in-RAM prompt cache causes
# accepts-then-hangs on second long generation (same bug fixed on chat container earlier;
# matches eval@brain wedge signature: long gen hangs, tiny requests fine, sticky till restart).

NAME=llamacpp-categorise-c1
# 2026-09-18: promoted to llama.cpp:sycl-f16-b11039-patched-d6faf8d83; rollback: IMAGE=llama.cpp:sycl-f16-b10809-patched-f937ca544 ./start-llamacpp-sycl-categorise-card1.sh
# 2026-09-18: promoted to llama.cpp:sycl-f16-08246a28f-patched-7cc837679; rollback: IMAGE=llama.cpp:sycl-f16-b11039-patched-d6faf8d83 ./start-llamacpp-sycl-categorise-card1.sh
# 2026-09-18: promoted to llama.cpp:sycl-f16-9d1878a43-patched-def76ec9a; rollback: IMAGE=llama.cpp:sycl-f16-08246a28f-patched-7cc837679 ./start-llamacpp-sycl-categorise-card1.sh
# 2026-11-05: promoted to llama.cpp:sycl-f16-5851a8e50-patched-dc0403520; rollback: IMAGE=llama.cpp:sycl-f16-9d1878a43-patched-def76ec9a ./start-llamacpp-sycl-categorise-card1.sh
# 2026-12-05: promoted to llama.cpp:sycl-f16-e339c7d31-clean; rollback: IMAGE=llama.cpp:sycl-f16-5851a8e50-patched-dc0403520 ./start-llamacpp-sycl-categorise-card1.sh
IMAGE=${IMAGE:-llama.cpp:sycl-f16-e339c7d31-clean}   # 2026-10-18: master 9d1878a43 (reports b11723-def76ec9a). Rollback: IMAGE=llama.cpp:sycl-f16-08246a28f-patched-7cc837679 ./this.sh
# 2026-08-27: concurrency build. Two SYCL fixes on top of all-fixes-v2 -
#   the fused gate+up+GLU GEMV beyond Q4_K, and should_reorder_tensor() gating on
#   mmvq_max_cols() instead of a hardcoded 8. The second is the load-bearing one:
#   it let the reorder survive a batch wider than 8, which is what --parallel needs.
# Rollback: IMAGE=llama.cpp:sycl-f16-next-4df29be4f ./this.sh
# 2026-08-16 21:3xZ: CANARY on b10454 (23 commits past b10433, ~200 past b10256) — A/B vs c2 on b10256-safe for wedge rate. Revert: set IMAGE back to llama.cpp:sycl-f16-b10256-safe.
MODEL_DIR=/data/llm/gemma-4-E2B-it-GGUF
DRAFT_DIR=/data/llm/gemma-4-E2B-it-assistant-GGUF
# 2026-08-27: speculative decoding is ON by default again - see the table below.
# To disable for an A/B:  DRAFT_ARGS="" ./this.sh
DRAFT_ARGS=${DRAFT_ARGS-"--model-draft /drafter/gemma-4-E2B-it-assistant-official.bf16.gguf --spec-type draft-mtp --spec-draft-n-max 3"}
PORT=8006

docker rm -f "$NAME" 2>/dev/null || true

docker run -d --name "$NAME" \
  --restart unless-stopped \
  --memory=10g --memory-swap=12g \
  `# 2026-08-28 RIDGE: was 'card1 + renderD128' - a MISMATCHED PAIR across two`\
  `# physical cards. Verified from sysfs: renderD128 and card0 are both`\
  `# 0000:03:00.0 (GPU 0); card1 is 0000:0b:00.0 (GPU 1). Compute ran correctly`\
  `# on GPU 0 via renderD128 + ZE_AFFINITY_MASK=0, but the container also held an`\
  `# open handle to GPU 1's control node. ZE_AFFINITY_MASK is an env var, not`\
  `# enforcement - anything enumerating devices directly (oneDNN, oneMKL, a driver`\
  `# path ignoring the mask) could touch the second card. Not proven to cause the`\
  `# wedges (the mis-pairing predates them and was unchanged when they stopped),`\
  `# but it removes a confound for free. Correct pair for GPU 0 is card0+renderD128.`\
  `# 2026-09-04: DRM nodes RENUMBERED (boot of 09-01 03:03) - card0 no longer exists and this`\
  `# launcher failed with "no such file or directory". GPU 0 (0000:03:00.0) is now card1+renderD128;`\
  `# GPU 1 (0000:0b:00.0) is card2+renderD129; card3 is the AMD iGPU. Re-derive from`\
  `# /sys/class/drm/card*/device before trusting any hardcoded node here.`\
  --device /dev/dri/card1 --device /dev/dri/renderD128 \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video  | cut -d: -f3)" \
  --health-cmd 'curl -fsS http://localhost:8000/health >/dev/null 2>&1 || exit 1' \
  --health-interval 30s --health-timeout 5s --health-start-period 120s --health-retries 3 \
  -v "$MODEL_DIR":/models:ro \
  -v "$DRAFT_DIR":/drafter:ro \
  -p "0.0.0.0:${PORT}:8000" \
  -v /data/llm/cache/neo:/root/.cache/neo_compiler_cache \
  -e NEO_CACHE_PERSISTENT=1 \
  -e GGML_SYCL_FA_ONEDNN_MAX_KV=24576 \
  -e GGML_SYCL_MMVQ_MAX_COLS="${MMVQCOLS:-64}" \
  -e ZE_AFFINITY_MASK=0 \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:0 \
  -e LLAMA_ARG_HOST=0.0.0.0 \
  "$IMAGE" \
  -m /models/gemma-4-E2B_q4_0-it.gguf \
  ${DRAFT_ARGS-} \
  `# Speculative decoding (MTP draft head) is ON. It was briefly turned OFF on`\
  `# 2026-08-27 on the strength of a 400-token free-form-prose benchmark; that`\
  `# benchmark did not match production, whose prompts are 4-5.4k tokens (server`\
  `# timing log). Re-measured on the real shape, 4k prompt / 300 gen, same build:`\
  `#   concurrent   no draft    draft ON   MTP accept`\
  `#   1             60.2        99.7       47.2%`\
  `#   4             80.4        87.8       36.0%`\
  `#   8             95.8       114.1       43.9%`\
  `#  16            130.4       150.4       40.7%`\
  `# Draft wins at EVERY concurrency, on aggregate AND per-stream. The earlier`\
  `# "draft loses under load" result only holds for short prompts, where the`\
  `# batch fills before the draft pass can pay for itself.`\
  `# Single-stream by context, same build: 1k 82.4 -> 102.0, 4k 60.6 -> 97.4,`\
  `# 9k 50.6 -> 76.6. The win GROWS with context, which is where production sits.`\
  `# To A/B without the head:  DRAFT_ARGS="" ./this.sh`\
  --alias gemma-4-E2B-it \
  -ngl 99 \
  -c 196608 --parallel "${PARALLEL:-12}" --cache-ram 0 \
  `# 2026-08-30: 12 slots -> 196608/12 = 16384 ctx each (SAME per-slot size, +50%`\
  `# concurrency; ~3.2G free on GPU0 after GPU1 cleared). Prev: 8 slots at 131072.`\
  `# Observed prompts: median 3276, p90 6660,`\
  `# max 12735, so 16384 covers the worst case plus generation. 12 slots would not.`\
  --host 0.0.0.0 --port 8000 \
  --metrics \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  -fa on -ub 2048 -b 2048 \
  `# WARNING - -ub is NOT just a prefill knob on this model. RIDGE/E8, 2026-08-28:`\
  `# llama-kv-cache-iswa.cpp:73 sizes the SWA cache as n_swa + n_ubatch, so the 28`\
  `# sliding-window layers scan 512 + 2048 = 2560 positions on EVERY DECODE STEP -`\
  `# even at batch 1. Decode pays for a span sized by a prefill parameter it never`\
  `# uses. Measured at npl=1, spec off: -ub 512 cuts SWA cost per call 2.5x`\
  `# (156.2 -> 61.6 us) for +19% decode / -33% prefill; -ub 1024 gives +14% / -13%.`\
  `# End-to-end on the production shape (4.5k prompt, 0.9-1.5k gen) that is 11-13%.`\
  `# NOT YET DEPLOYED: unvalidated at --parallel 8 with draft-mtp, which already cuts`\
  `# attention 39.7% -> 16.1% by batching query positions. The two levers overlap and`\
  `# will not add. Do not change -ub on this reasoning until RIDGE Q0 reports.`\
  `#`\
  `# WARNING - do NOT enable unified KV (kv_unified). Same line sizes SWA as`\
  `# n_swa * n_seq_max + n_ubatch = 512*8 + 2048 = 6144, which is 2.4x WORSE than the`\
  `# 2560 this config gets today. Deployed log confirms kv_unified = 'false'. Likewise`\
  `# do not set swa_full - it forces the SWA cache to full context.`\
  --jinja --reasoning off \
  --top-p 0.95 --top-k 20 --min-p 0.0

echo "llamacpp-categorise-c1 on host :${PORT} card 1 (level_zero:0)"
