# Gemma 4 E2B QAT Q4_0 + MTP — Production categorise slot, card 2

**Status:** **PRODUCTION on card 2 (`level_zero:1`) port `:8009` as of 2026-08-15.** Serves the 99% of workload that is brain categorisation. Physically isolated from Ornith on card 1 — zero SYCL context contention. Container name `llamacpp-categorise` (reuses the retired `:8006` slot name; no port conflict).

**HF:** [`google/gemma-4-E2B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) · **MTP drafter:** [`srmiles/gemma-4-E2B-it-assistant-GGUF`](https://huggingface.co/srmiles/gemma-4-E2B-it-assistant-GGUF) (BF16, converted from Google's official assistant HF)
**Base:** Gemma 4 E2B (2B effective, ~5B total), Google-official QAT (Quantization-Aware Training) Q4_0
**Launcher:** [`configs/launchers/start-llamacpp-sycl-categorise-card2.sh`](../../configs/launchers/start-llamacpp-sycl-categorise-card2.sh)

## Cutover result (2026-08-15, head-to-head vs Ornith on 1.5K token categorise prompt)

Both endpoints uncontended at bench time; delta grows once chat/pi.dev load hits Ornith.

| Metric | E2B card 2 :8009 (new) | Ornith card 1 :8002 (previous) | Δ |
|---|---|---|---|
| **Wall clock** | **1.00 s** | 4.69 s | **4.7× faster** |
| Prefill | **3,040 tps** | 427 tps | **7.1×** |
| Decode | 71.5 tps | 45.7 tps | 1.56× |
| MTP acceptance | 25.0% | 56.9% | Ornith wins per-token, loses on totals |
| VRAM | 3.4 GiB (card 2) | 12.9 GiB (card 1) | -73% |
| Compute engine util during bench | 99% (card 2) | ~80% (card 1, shared) | isolation win |
| Response | correct clean JSON | correct clean JSON | ✓ |

**Why the prefill delta is so large:** E2B is 4× smaller than Ornith AND has fewer attention layers, so prefill scales super-linearly with size. 3,040 tps @ 1.5K prompt is close to E2B's ceiling on the B60 (previously benched at 3,681 tps @ 2K).

**Post-cutover VRAM headroom:**
- Card 1: 12.9 GiB used (Ornith + embed + TEI) / 24 GiB = **~11 GiB free**
- Card 2: 3.4 GiB used (E2B alone) / 24 GiB = **~20 GiB free** — room to co-load Ornith once RAM upgrade lands 2026-08-22

## Current production config (`start-llamacpp-sycl-categorise-card2.sh`)

```bash
NAME=llamacpp-categorise
IMAGE=llama.cpp:sycl-f16   # b10433
MODEL_DIR=/data/llm/gemma-4-E2B-it-GGUF
DRAFT_DIR=/data/llm/gemma-4-E2B-it-assistant-GGUF
PORT=8009   # card 2 categorise; :8010 reserved for future card-2 Ornith replica

docker run -d --name "$NAME" \
  --restart unless-stopped \
  --memory=10g --memory-swap=12g \
  --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video  | cut -d: -f3)" \
  --health-cmd 'curl -fsS http://localhost:8000/health >/dev/null 2>&1 || exit 1' \
  --health-interval 30s --health-timeout 5s --health-start-period 120s \
  -v "$MODEL_DIR":/models:ro \
  -v "$DRAFT_DIR":/drafter:ro \
  -p "0.0.0.0:${PORT}:8000" \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:1 \
  -e LLAMA_ARG_HOST=0.0.0.0 \
  "$IMAGE" \
  -m /models/gemma-4-E2B_q4_0-it.gguf \
  --model-draft /drafter/gemma-4-E2B-it-assistant-official.bf16.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -ngl 99 -ngld 99 \
  -c 131072 --parallel 2 \
  --host 0.0.0.0 --port 8000 --metrics \
  --cache-type-k q8_0 --cache-type-v q8_0 -fa on -ub 2048 -b 2048 \
  --jinja --reasoning off \
  --top-p 0.95 --top-k 20 --min-p 0.0
```

## Brain integration (route change 2026-08-15)

Update brain env:
```bash
CATEGORISE_URL=http://192.168.1.253:8009/v1/chat/completions
# or Tailscale:
CATEGORISE_URL=http://100.70.193.48:8009/v1/chat/completions
```

Fallback: :8002 (Ornith) remains healthy and can serve categorise if :8009 goes down.

## Next: dual-load post-RAM-upgrade (Sat 2026-08-22)

64 GiB RAM upgrade unlocks co-loading Ornith + E2B on **both** cards with an nginx/haproxy in front for round-robin. Doubles ceiling on both chat and categorise workloads. Design decision (same-model per card vs cross-model split) deferred to that day; probably same-model per card for simplicity.

---

## Historical: pre-cutover status

## Specs

| | |
|---|---|
| Parameters | 2B effective / ~5B total |
| Architecture | Gemma 4 (dense) |
| Quant | Q4_0 (Google QAT — quality-aware training, not post-hoc) |
| File size | 3.35 GB |
| Context | 8,192 (deployed; native supports 128K+) |
| VRAM (loaded, KV Q8) | ~2 GiB |
| License | Apache-2.0 (Gemma terms) |

## Deployed benchmarks (2026-07-22)

Isolated bench on `:8009` before promotion — 10-task categorise workload (short-context, JSON structured output, taxonomy classification):

| Metric | Value | vs Ornith 9B (prod baseline) | vs Qwen3-4B-2507 (retired) |
|---|---|---|---|
| Decode | **88 tok/s** | +54% (57) | +11% (79) |
| Wall median | **689 ms** | -42% (1193) | +19% (581) |
| JSON parseable | 10/10 | tie | tie |
| Schema-valid | 10/10 | tie | tie |
| Categories used | 4/5 (business, other, personal, technical) | tie | +1 (retired only used 3/5) |
| Match to Ornith on same 10 tasks | 9/10 | — | Qwen was 8/10 |

Sample outputs match Ornith's categorisations except for one defensible edge case (bare sourdough recipe → `other` here, `personal` on Ornith).

## Config (`start-llamacpp-categorise-e2b.sh`)

```bash
docker run -d --name llamacpp-categorise \
  --restart unless-stopped \
  --memory=6g --memory-swap=6g \
  --device /dev/dri \
  --group-add "$(getent group render|cut -d: -f3)" \
  --group-add "$(getent group video |cut -d: -f3)" \
  --health-cmd 'curl -fsS http://localhost:8000/health >/dev/null 2>&1 || exit 1' \
  --health-interval 30s --health-timeout 5s --health-start-period 60s \
  -v /data/llm/gemma-4-E2B-it-GGUF:/models:ro \
  -p 0.0.0.0:8006:8000 \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:0 \
  llama.cpp:sycl-f16 \
  -m /models/gemma-4-E2B_q4_0-it.gguf \
  -ngl 99 -c 8192 --parallel 2 \
  --host 0.0.0.0 --port 8000 --metrics \
  --cache-type-k q8_0 --cache-type-v q8_0 -fa on -ub 2048 -b 2048 \
  --jinja \
  --reasoning off \
  --temp 0.0 --top-p 0.95 --min-p 0.0
```

**`--reasoning off` is mandatory** — Gemma 4 routes thinking tokens to OpenAI `reasoning_content` by default, leaving `content` empty. Without this flag, all JSON parsing fails.

**`--parallel 2`** — categorise workload can burst from brain-ingest; 2 slots absorb the burst without meaningful VRAM cost (~500 MiB extra KV).

## Endpoints

- Local: `http://127.0.0.1:8006/v1/chat/completions`
- LAN: `http://192.168.1.253:8006/v1/chat/completions`
- Tailscale: `http://100.70.193.48:8006/v1/chat/completions`

## Brain integration

Point brain's categorise env at `:8006` instead of `:8002`. Depending on brain config layout:

```bash
# in brain env / compose file
CATEGORISE_URL=http://192.168.1.253:8006/v1/chat/completions
# or via Tailscale
CATEGORISE_URL=http://100.70.193.48:8006/v1/chat/completions
```

Restart brain-categorise consumer after the change.

## Timeline

- **2026-07-22 21:31 local:** Deployed on single B60 as dedicated categorise slot.
- **2026-07-22 21:56:** First HTTP 400s from brain summarise (5215-token prompts exceeded 4K/slot when `--parallel 2` split 8K context). Restarted with `-c 32768`.
- **2026-07-22 22:00:** Timeouts under mixed load. Diagnostic confirmed cross-process SYCL contention: Ornith dropped from 52 → 16 tps and categorise dropped from 88 → 12 tps when both processes were active on the shared B60. Verified by stopping categorise container mid-session → Ornith immediately jumped from 17 to 55 tps.
- **2026-07-22 22:10:** Reverted. brain `CATEGORISE_URL` back to `:8002`; container stopped; VRAM freed to 11.4 GiB.

## Findings from the split experiment

**Cross-process SYCL contention on single B60 is severe.** Two `llama-server` processes both driving the B60 through the Level Zero driver:
- Each process drops to ~30% of isolated throughput
- Combined output (Ornith 16 + categorise 12 = 28 tps) is *worse* than a single process at 52 tps
- The bottleneck we were trying to relieve (queue wait) turns into a throughput bottleneck (per-token slowdown) that's larger than the wait savings
- Root cause is likely Level Zero context switching and shared kernel dispatch queue between the two processes; not a software fix that llama.cpp itself can address

**Split-slot architecture only works when each slot has its own GPU.**

## When to re-deploy

- **Second B60 added to llm.local:** relaunch with `ONEAPI_DEVICE_SELECTOR=level_zero:1` to bind to the second card; Ornith stays on `:0`. No cross-process contention because different physical GPUs = different SYCL contexts.
- Bench config already validated (see [candidate hunt](../tested/categorise-candidates.md)). Model + quant + reasoning-off flag ready to go.

## Google MTP drafter now available (2026-07-31)

Google released official MTP drafters for Gemma 4 E2B/E4B on 2026-05-05. We built `llama.cpp:sycl-f16-next-eb41d503b` (b10215) which supports the `gemma4-assistant` architecture, then converted Google's HF safetensors directly with the new build's `convert_hf_to_gguf.py`:

- Source: [`google/gemma-4-E2B-it-assistant`](https://huggingface.co/google/gemma-4-E2B-it-assistant) (BF16 safetensors, 158 MB)
- Converted GGUF: `/data/llm/gemma-4-E2B-it-assistant-GGUF/gemma-4-E2B-it-assistant-official.bf16.gguf` (170 MB)
- Community GGUFs (AtomicChat etc.) use the wrong `gemma4_assistant` underscore arch name — incompatible with upstream. **Only Google-official-converted GGUF works.**

### Bench on b10215 (single B60, isolated, categorise + prefill probe)

Extended 2026-07-31 bench to all three Google MTP-drafter combos:

| Model + drafter | Params | Decode | MTP acc | Wall/task | Prefill 500t | Prefill 2Kt | VRAM |
|---|---|---|---|---|---|---|---|
| **Gemma 4 E2B + Google MTP** | 2B eff | **138.8 tps** | 67.8% | 0.72s | 1,862 tps | **3,681 tps** | ~4.5 GiB |
| **Gemma 4 E4B + Google MTP** | 4B eff | 114.1 tps | 66.7% | **0.69s** | 1,396 tps | 2,319 tps | ~7 GiB |
| **Gemma 4 12B + Google MTP** | 12B dense | 70.4 tps | 69.7% | 2.18s | 428 tps | 1,053 tps | ~8 GiB |
| Gemma 4 E2B alone (no MTP) | 2B eff | 88 tps | — | ~1.15s | — | — | ~4.5 GiB |
| Ornith 9B + MTP (current prod) | 9B dense | 56 tps | 76.3% | 1.25s | ~1,600 tps* | — | ~10.9 GiB |

*Ornith prefill from live-brain observation, not measured in this session

**Observations:**
- MTP acceptance stays flat at 67-70% across all three sizes — Google's drafters are well-calibrated per size, no quality degradation as target scales
- **12B + MTP hits 70 tps decode** — matches Ornith 9B decode at similar VRAM class. Was previously written off as too slow; MTP resurrected it as a viable Ornith competitor.
- **E2B is the prefill king** — 3,681 tps @ 2K is ~50% of theoretical B60 FP16 memory-bandwidth ceiling for a 3.35 GB model
- Per-workload winners by output length:
  - Short JSON output (~200 tok): E4B narrowly beats E2B (0.69s vs 0.72s wall)
  - Medium generations (200-500 tok): E2B best (decode dominates)
  - Long chat/agent (800+ tok): Ornith 9B still best (higher MTP acceptance, better on high-entropy long output)
  - Reasoning-heavy needing 12B+ params: 12B + MTP now viable at ~2s per task

### Track 2 quality bake-off with brain-eval (2026-08-01)

Formal 4-arm ingest quality run + Ornith-vs-E2B repeat phase (3 agent runs per model against one ingest each). Same b10215 build, sampler pinned server-side across all arms (`top-p 0.95 top-k 20 min-p 0.0`), 131K context, JSON-schema grammar constraint enforced client-side, Tier A corpus (19 task-source docs).

**Final result — quality is indistinguishable between Ornith 9B and Gemma 4 E2B on this corpus:**

| Metric | Ornith 9B | Gemma 4 E2B + Google MTP |
|---|---|---|
| Pass rate (repeat mean of 3 runs) | 0.556 (range 0.533-0.600) | 0.422 (range 0.400-0.467) |
| Mean score | 0.784 | 0.787 |
| Classify median | 19,403 ms | **6,286 ms** |
| VRAM | 10.9 GiB | **5.8 GiB** |
| Ingest phase wall-clock | 2,370s | **1,145s** |

**The apparent Ornith pass-rate lead in the repeat phase is misleading.** Individual ingests (before averaging):
- Ornith swung 0.400 (arm 1) → 0.556 (repeats) = 0.156 spread
- E2B swung 0.600 (arm 2) → 0.422 (repeats) = 0.178 spread
- Each model's swing between ingests (~0.15) is LARGER than the 0.133 gap between models
- Across all four ingests the pass rates interleave: 0.400, 0.422, 0.556, 0.600 — alternating models

**Correct framing: "neither model was shown better than the other on quality."** Don't cite as "E2B matches Ornith" either — the finding is symmetric.

**Decision rests on cleanly-measured axes** where E2B wins decisively:
- **3.1× lower classify latency** (6.3s vs 19.4s per document)
- **~2× smaller VRAM footprint** (5.8 vs 10.9 GiB)
- **2.1× faster ingest wall-clock** (1,145s vs 2,370s for Tier A)

**Non-differentiators (don't cite as evidence):**
- JSON validity: 0 classify failures on all four arms with `json_schema` grammar on. Grammar bar became a filter, not a metric.
- Extraction quality flat: atoms/doc 4.18-4.27, junk entity ratio 0.068-0.069 across all four arms. No model produces meaningfully better structure.
- Historical Ornith 76.7% baseline: measured ungrammared (brain-eval harness bug caught 2026-08-01), not comparable to any current result.

**Caveats to carry into deploy:**
1. **Tier A only.** Runbook wants Tier C (full corpus) as final confirmation for a leading candidate; skipped for budget. Given quality is a wash, risk is low, but E2B has not been shown on the corpus long tail.
2. **Stale snapshot** (2026-07-14, pre-cleanup). Constant across arms so comparisons hold; absolute numbers won't survive a re-export.
3. **Latency not strictly like-for-like.** E2B latency was measured single-loaded; Ornith latency was measured with E2B co-resident (Mode B co-load, card down-clocked to 2100 MHz idle). Ornith flattered slightly by no active contention. **The 3× gap is far larger than the uncertainty**, so the finding stands.
4. **Doc `034a66b7d0c730ba`** (14,084 chars — second largest in Tier A) recurring soft spot: brushes `CLASSIFY_TIMEOUT_MS` at 60s in both Ornith and E2B lanes. Recovers on retry. Watch it if E2B goes to full corpus.
5. **Track 1 (chat/agent quality) never ran.** Original trigger bar was 12B-vs-Ornith before E2B/Ornith comparison redirected the question. If we want chat/agent eval on E2B before it takes any non-categorise workload, that's a fresh scope.

**Cross-family Track 2 data (single-run only, treat as unreliable per repeat findings):**

| Arm | Model | Pass rate | Mean score | Classify median |
|---|---|---|---|---|
| 4 | Gemma 4 12B + Google MTP | 0.467 | 0.789 | 28.9s |
| 3 | Gemma 4 E4B + Google MTP | 0.400 | 0.788 | 10.2s |

12B is 4.8× slower per doc than E2B for a lower quality single-run number, and given repeat variance we saw on E2B/Ornith, its 0.467 is likely inside the noise band around ~0.42. 12B and E4B not candidates.

### Redeployment plan when 2nd B60 arrives

```bash
docker run -d --name llamacpp-categorise \
  --restart unless-stopped --memory=6g \
  --device /dev/dri \
  --group-add "$(getent group render|cut -d: -f3)" \
  --group-add "$(getent group video |cut -d: -f3)" \
  -v /data/llm/gemma-4-E2B-it-GGUF:/models:ro \
  -v /data/llm/gemma-4-E2B-it-assistant-GGUF:/drafter:ro \
  -p 0.0.0.0:8006:8000 \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:1 \
  llama.cpp:sycl-f16 \
  -m /models/gemma-4-E2B_q4_0-it.gguf \
  --model-draft /drafter/gemma-4-E2B-it-assistant-official.bf16.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -ngl 99 -c 32768 --parallel 2 \
  --host 0.0.0.0 --port 8000 --metrics \
  --cache-type-k q8_0 --cache-type-v q8_0 -fa on -ub 2048 -b 2048 \
  --jinja --reasoning off --temp 0.0
```

Then brain env `CATEGORISE_URL=http://192.168.1.253:8006/v1/chat/completions`.

## Prefill/decode asymmetry finding (2026-07-22, under real brain load)

The split-slot experiment surfaced a subtle-but-important observation about model-choice trade-offs:

| Slot / model | Prefill tps | Decode tps | Notes |
|---|---|---|---|
| :8006 Gemma 4 E2B QAT Q4_0 | **1,600** | 30 | fast prefill, no MTP drafter |
| :8002 Ornith 9B + MTP Q4_K_M | 1,000 | **50** | MTP boost + K-quant decode-friendly layout |

**Why Ornith wins decode:** MTP drafter (~2× speculative acceleration at 70%+ acceptance) + Q4_K_M super-block dequant path favors single-token latency.

**Total-task-time math** shows Gemma only wins for very short outputs:

| Workload | Prompt | Gen | Gemma | Ornith | Winner |
|---|---|---|---|---|---|
| Categorise (JSON) | 5K | 200 | 9.8s | 9.0s | ~tie |
| Summarise | 5K | 500 | 19.8s | 15.0s | Ornith |
| Chat/agent | 3K | 800 | 28.6s | 19.0s | Ornith |

**Implication for the 2nd-B60 re-deployment plan:**

Splitting on "small model for cheap tasks" intuition is wrong when brain routes both categorise AND summarise to the categorise endpoint. Better options once card 1 exists:

1. **Two identical Ornith slots** (same model on both cards, brain routes by queue depth) — same VRAM cost, wins every workload shape, no per-workload routing logic needed.
2. **Wait for Gemma 4 E2B MTP drafter** — if a community drafter lands (unsloth/protoLabsAI/SC117/huihui-ai all publish MTP heads for popular models), Gemma decode jumps 60-90 tps and the model-mix argument becomes real.
3. **Route by workload shape** in brain — categorise → Gemma card, summarise/chat → Ornith card. Requires brain to split its CATEGORISE_MODEL_CHEAP (short, Gemma) from CATEGORISE_MODEL_STRONG (long, Ornith) into different URLs, which the env vars already support.

Recommended: Option 1 unless Gemma MTP drafter appears. Option 3 if you want to preserve model diversity for capability reasons.

## Original bench numbers (kept for reference)

| Metric | Value |
|---|---|
| Params | 2B effective / ~5B total |
| Architecture | Gemma 4 (dense) |
| Quant | Q4_0 (Google QAT) |
| File size | 3.35 GB |
| Context deployed | 32,768 (`--parallel 2` = 16K/slot) |
| VRAM loaded | ~2 GiB |
| **Isolated decode** | **88 tps** (bench :8009, single-tenant B60) |
| **Under contention decode** | 12 tps (with Ornith active on same B60) |
| Categorise quality vs Ornith 9B on 10-task bench | matches 9/10 tasks |
| JSON validity | 10/10 |

## Status notes (moved from the README, 2026-12-05)

- **Gemma 4 E2B + Google MTP ⭐** (QAT Q4_0 + BF16 drafter): **production categorise slot** on card 2 `:8009`; 4.7× wall-clock vs Ornith on categorise
