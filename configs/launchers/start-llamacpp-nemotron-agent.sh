#!/usr/bin/env bash
# Nemotron 3.5 Lightning 30B-A3B + MTP — agent-testing slot, card 2 (level_zero:1).
#
# Card 2 was freed 2026-08-22: embed/rerank/categorise moved to llm2.local (B580)
# and the Ornith mirror :8010 was retired. This model needs the WHOLE card
# (~22 GiB) so nothing else may be scheduled on level_zero:1.
#
# Deliberately on :8011 with NO Traefik route — isolated from every LB pool so
# agent-test traffic can never land in a production route or vice versa.
#
# Bench basis: models/tested/nemotron-3.5-lightning-30b-a3b.md
#   91.91 tok/s decode @ n-max 7, 99.5% MTP acceptance, 1,760 prefill @ 12K.
#
# REASONING: off by default, switchable per request. The server runs
# --reasoning auto with a server-wide default of enable_thinking=false, so a
# plain request behaves like the old --reasoning off. A client turns thinking
# ON for one request with:
#     "chat_template_kwargs": {"enable_thinking": true}
# --reasoning-format deepseek puts the thought trace in
# message.reasoning_content, NOT in content, so agents that ignore that field
# are unaffected either way.
# CODE TUNING (2026-08-22) — MEASURED, see finding #34 and the model page.
# This slot serves coding agents. The original config came from a synthetic
# bench (91.91 tok/s @ 99.5% acceptance); under 40 min of real opencode/pi.dev
# traffic at 82K context it delivered 46.2% acceptance (8,066/17,469) and
# 23-58 tok/s. Two changes, both A/B'd on a 20K-token code-generation probe:
#
#   --spec-draft-p-min 0.6   THE big one, +26% decode. Was 0.00, meaning the
#       MTP head always ran the full n-max forward passes even with no
#       confidence. Swept 0.0/0.3/0.5/0.6/0.75/0.9 -> 41.2/41.7/46.9/52.0/
#       49.7/44.4 tok/s. Clean peak at 0.6. Acceptance rises monotonically
#       across the whole sweep (43.5% -> 85.3%) while decode peaks and falls,
#       so tuning on acceptance would have picked 0.9 and cost 15%. Finding
#       #32's rule holds again: tune on decode, read acceptance for shape.
#
#   --temp 0.2 --top-p 0.9   +7-9% decode. NVIDIA ships temp 1.0 as the CHAT
#       default and this launcher never overrode it. Smaller effect than
#       expected; the p-min miss was the real cost.
#
# Combined: 35.0 -> 50.7 tok/s on the code probe (+45%).
#
# n-max stays at 7. With p-min 0.6 the mean accepted chain is 4.19, so p-min
# truncates long before n-max binds; 7 costs nothing and finding #27's hard
# rule (never 8+ on this card) still applies.
#
# NMAX / PMIN are env-overridable for sweeps: sudo env PMIN=0.75 ./this.sh
# Rollback: start-llamacpp-nemotron-agent.sh.bak-*
set -euo pipefail

NAME=llamacpp-nemotron
# 2026-09-18: promoted to llama.cpp:sycl-f16-b11039-patched-d6faf8d83; rollback: IMAGE=llama.cpp:sycl-f16-b10809-patched-f937ca544 ./start-llamacpp-nemotron-agent.sh
# 2026-09-18: promoted to llama.cpp:sycl-f16-b11205-patched-569b0a794; rollback: IMAGE=llama.cpp:sycl-f16-b11039-patched-d6faf8d83 ./start-llamacpp-nemotron-agent.sh
# 2026-09-18: promoted to llama.cpp:sycl-f16-08246a28f-patched-7cc837679; rollback: IMAGE=llama.cpp:sycl-f16-b11205-patched-569b0a794 ./start-llamacpp-nemotron-agent.sh
# 2026-09-18: promoted to llama.cpp:sycl-f16-9d1878a43-patched-def76ec9a; rollback: IMAGE=llama.cpp:sycl-f16-08246a28f-patched-7cc837679 ./start-llamacpp-nemotron-agent.sh
# 2026-11-05: promoted to llama.cpp:sycl-f16-5851a8e50-patched-dc0403520; rollback: IMAGE=llama.cpp:sycl-f16-9d1878a43-patched-def76ec9a ./start-llamacpp-nemotron-agent.sh
# 2026-12-05: promoted to llama.cpp:sycl-f16-e339c7d31-clean; rollback: IMAGE=llama.cpp:sycl-f16-5851a8e50-patched-dc0403520 ./start-llamacpp-nemotron-agent.sh
IMAGE=${IMAGE:-llama.cpp:sycl-f16-e339c7d31-clean}   # 2026-12-05: clean master e339c7d31, UNPATCHED (reports b0-unknown). Nemotron+MTP 130.84 vs 98.92 on 5851a8e50-patched (finding #73). Rollback: line above
                                                              # local series. Benched 98.91 tok/s median here (prev
                                                              # best 91.91 on b10566+moereorder). Rollbacks on disk:
                                                              #   llama.cpp:sycl-f16-b10742-patched-a82c13531 (previous prod)
                                                              #   llama.cpp:sycl-f16-b10809-clean-85d5703a3   (stock upstream,
                                                              #     -6% decode but sd 0.77 vs 3.94; the arm that did NOT fault
                                                              #     in the 2026-09-04 engine-reset runs)
MODEL_DIR=/data/llm/nemotron-3.5-lightning-30b-a3b-GGUF
MODEL=NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf
DRAFT=mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf
PORT=${PORT:-8011}
NMAX=${NMAX:-7}      # spec draft depth cap
PMIN=${PMIN:-0.6}    # adaptive early-stop; 0.0 = always draft the full NMAX
MMVQCOLS=${MMVQCOLS:-8}  # GGML_SYCL_MMVQ_MAX_COLS. 8 == upstream MMVQ_MAX_BATCH_SIZE,
                     # i.e. unchanged behaviour. Raising it only does anything on an
                     # image carrying the MMVQ-chunk patch (allfixes and later); on
                     # older images the variable is ignored. Above 8 the dispatch stops
                     # falling through to dequant+GEMM, which is what made n-max 8+ a
                     # cliff (findings #27/#30/#37).
CTX=${CTX:-131072}   # 262144 was measured and REJECTED: idle 23.38 GiB, and a
                     # 105K-token request took the card to 24,450 of 24,576 MiB
                     # (126 MiB free) with decode collapsing to 20 tok/s.

docker rm -f "$NAME" 2>/dev/null || true

docker run -d --name "$NAME" \
  --restart unless-stopped \
  --memory=24g --memory-swap=24g \
  --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video  | cut -d: -f3)" \
  --health-cmd 'curl -fsS http://localhost:8000/health >/dev/null 2>&1 || exit 1' \
  --health-interval 30s --health-timeout 5s --health-start-period 180s --health-retries 3 \
  -v /data/llm/cache/neo:/root/.cache/neo_compiler_cache \
  -v "$MODEL_DIR":/models:ro \
  -p "0.0.0.0:${PORT}:8000" \
  -e GGML_SYCL_FA_ONEDNN_MAX_KV=24576 \
  -e GGML_SYCL_MMVQ_MAX_COLS="$MMVQCOLS" \
  -e ZE_AFFINITY_MASK=1 \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:0 \
  -e NEO_CACHE_PERSISTENT=1 \
  -e LLAMA_ARG_HOST=0.0.0.0 \
  "$IMAGE" \
  -m "/models/${MODEL}" \
  --model-draft "/models/${DRAFT}" \
  --spec-type draft-mtp --spec-draft-n-max "$NMAX" --spec-draft-p-min "$PMIN" \
  --alias nemotron-3.5-lightning-30b-a3b \
  -ngl 99 -ngld 99 \
  -c "$CTX" --parallel 1 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  -fa on -ub 2048 -b 2048 \
  --jinja \
  --reasoning auto --reasoning-format deepseek \
  --chat-template-kwargs '{"enable_thinking":false}' \
  --predict 2048 \
  --temp 0.2 --top-p 0.9 --top-k 20 --min-p 0.0 \
  --host 0.0.0.0 --port 8000 --metrics

echo "$NAME starting on :${PORT} (card 2, ctx ${CTX}, n-max ${NMAX}, p-min ${PMIN}, mmvq-cols ${MMVQCOLS}, image ${IMAGE})"
