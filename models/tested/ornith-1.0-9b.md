# Ornith 1.0 9B — Production chat

**Status:** Production chat + categorise + pi.dev agent (`:8002`, single-slot FIFO shared)
**HF:** [`deepreinforce-ai/Ornith-1.0-9B`](https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B) · GGUF from `unsloth/Ornith-1.0-9B-GGUF`
**MTP drafter:** [`protoLabsAI/Ornith-1.0-9B-MTP-GGUF`](https://huggingface.co/protoLabsAI/Ornith-1.0-9B-MTP-GGUF)
**Base:** Qwen 3.5 9B fine-tune
**Launcher:** [`configs/launchers/start-llamacpp-sycl-ornith.sh`](../../configs/launchers/start-llamacpp-sycl-ornith.sh)

## Specs

| | |
|---|---|
| Parameters | 9B dense |
| Quant | Q4_K_M (post-training) |
| File size | ~5 GB |
| Context (trained) | 262K |
| Context (deployed) | 131,072 |
| MTP drafter | Q8_0, 2.4 GB |

## Benchmarks

### On b10068 build (2026-07-19, isolated, single-user)

| Metric | Value | vs b9948 |
|---|---|---|
| **Cold 12K prefill** | **12.1 s @ 896 tok/s** | see revision below |
| **Decode (12K cold, MTP)** | **51.8 tok/s** | +4% |
| **5K prefill** | **1,213 tok/s** | see revision below |
| Warm follow-up (cache hit) | ~0.55 s | flat |
| VRAM (loaded @ 128K KV Q8) | 10.86 GiB (target + drafter + KV) | flat |
| Correctness (chat + tool call) | ✓ | identical |

The XMX+oneDNN FA path (llama.cpp #25222) and `fattn_vec_nthreads=256` Battlemage tuning (#25205) land squarely on Ornith's dense-9B GQA attention.

### Revised b10068 vs b9948 (2026-07-20, methodology-matched probe)

The initial "+42% throughput / -47% wall time" cold-prefill claim above was overstated — that number came from comparing a cold-start b9948 bench against a post-warm b10068 bench (not a true isolated A/B). Follow-up probe with identical prompts, `cache_prompt=false`, unique UUID prefix per sample, 3 samples per size, server-side `prompt_ms` as the load-bearing metric, run on both builds during an exclusive coordination window:

| Size | b10068 mean | b9948 mean | Δ |
|---|---|---|---|
| ~500 tok  | 927 tok/s  | 1027 tok/s (excl. cold sample) | flat |
| ~2K tok   | 1254 tok/s | 1249 tok/s | flat |
| ~8K tok   | 1106 tok/s | 1075 tok/s | **+3%** |
| ~12K tok  | 969 tok/s  | 938 tok/s  | **+3%** |

**Real uplift is ~3% at long context, flat at short.** Still a genuine improvement — the XMX+oneDNN FA path IS helping — but nowhere near the original claim. Kept on b10068 for the small uplift plus the Q4_K get_rows correctness fix.

### Live production observations (2026-07-19, ~30 min under real brain workload)

Sampled during heavy queue traffic (`processing=1 deferred=1`, sustained):

| Metric | Observed under load |
|---|---|
| Decode (with MTP) | **50.4–53.4 tok/s** (matches isolated bench) |
| Prefill on fresh prompts (3–4K tokens) | **1,113–1,119 tok/s** |
| Prefill on cache hits (4 tokens) | 22–46 tok/s (submission floor, tiny) |
| MTP draft acceptance | 68.9–76.1% |
| Mean accepted per draft | 3.07–3.28 tokens |
| GPU Compute Engine util | 99% (pegged) |

The b10068 isolated bench numbers hold up under real workload — no thermal throttle, no cache eviction penalty from single-slot FIFO. MTP acceptance 70–76% is the sustained range under real prompts (previous "78% average" estimate slightly optimistic; real is 70–76%).

### Historical baselines (kept for reference)

| Metric | Value |
|---|---|
| Decode (single-stream, b9948) | ~50 tok/s (base), 65–70 tok/s est. w/ MTP |
| Prefill @ 6.7K (b9948) | 1,310 tok/s |
| VRAM (loaded, older builds) | 4.1 GB (base) + ~2.5 GB drafter |
| KB dual-eval score | .80 (36/45) — best local |
| pi.dev win rate (finalized) | 66.7% |

## Config (`start-llamacpp-sycl-ornith.sh`)

```bash
docker run -d --name llamacpp-sycl \
  --restart unless-stopped \
  --memory=18g --memory-swap=18g \
  --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video  | cut -d: -f3)" \
  --health-cmd 'curl -fsS http://localhost:8000/health >/dev/null 2>&1 || exit 1' \
  --health-interval 30s --health-timeout 5s --health-start-period 120s \
  -v /data/llm/Ornith-1.0-9B-GGUF:/models:ro \
  -p 0.0.0.0:8002:8000 \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:0 \
  llama.cpp:sycl-f16 \
  -m /models/ornith-1.0-9b-Q4_K_M.gguf \
  -ngl 99 \
  -c 131072 \
  --cache-ram 8192 \
  --parallel 1 \
  --host 0.0.0.0 --port 8000 \
  --metrics \
  --cache-type-k q8_0 --cache-type-v q8_0 -fa on -ub 2048 -b 2048 \
  --jinja \
  --model-draft /models/mtp-Ornith-1.0-9B-head-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --predict 2048 \
  --repeat-penalty 1.05 --repeat-last-n 256 \
  --min-p 0.0 \
  --reasoning off
```

## Notes

- Won both eval lanes (KB dual-eval + pi.dev bake-off) against Gemma 4 26B-A4B in July 2026 despite being 3× smaller
- MTP drafter is a purpose-built KL-distilled head published by protoLabsAI after Ornith release; requires llama.cpp ≥ b9616
- `--reasoning off` avoids PEG parser edge cases; Ornith uses inline reasoning tags via Qwen 3.5 template
- Dual-role: serves both categorise and agent chat; FIFO queue (`--parallel 1`) means brain ingest can briefly stall pi.dev on cold prefill
- `--cache-ram 8192` enables in-RAM prefix cache (was 0 during early SWA hang bug, now safe on Ornith)
- **b10068 upgrade (2026-07-19)** — silent Q4_K get_rows correctness fix (#25656) is in this build, closing a subtle bug in Q4_K row gather that affected Ornith decodes in earlier builds. No perceptible quality change post-swap, but it's closed regardless.
- **b10068 MTP acceptance investigation resolved (2026-07-20)** — brain-eval flagged an acceptance drop on b10068 (46% vs 64% baseline) via a 5-sample temp=0/cache_prompt=false bench. Full A/B investigation with methodology-matched probes:
  - **Determinism probe:** Both b9948 and b10068 produce 10 unique hashes across 10 identical greedy runs (temp=0, seed=42, cache off, same prompt). Non-determinism is pre-existing from SYCL non-associative FP reductions, not b10068-introduced.
  - **Prefill probe:** Server-side prompt_ms across 4 sizes × 3 samples on both builds. b10068 shows ~3% uplift at 8K/12K, flat at smaller sizes — no regression.
  - **Conclusion:** b10068 is not broken. The "46% acceptance" was small-N greedy variance on a non-deterministic path, not a build issue. Prod acceptance range under real workload (68-76%) is the ground truth. See brain handoff 12eb5d317b9 / reply 89b93f252af / probe results 73c09662d14.
- **Version stamping bug documented** — `build_info` reports `579 (074944998)` on b9948 and `699 (571d0d540)` on b10068. Commit hashes are correct; version integers are bogus (llama.cpp's fallback numbering fired because our build didn't pass `-DLLAMA_BUILD_NUMBER=<tag>` at cmake time). Fix on next build.

## Status notes (moved from the README, 2026-12-05)

- **Ornith 1.0-9B + MTP (b10433)** (Q4_K_M + Q8_0 head): superseded 2026-08-21
