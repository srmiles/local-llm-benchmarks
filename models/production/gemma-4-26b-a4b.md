# Gemma 4 26B-A4B (it) — Reasoning fallback / historical prod

**Status:** Reserved for reasoning-heavy queries; launcher `start-llamacpp-sycl-gemma4-mtp.sh` on disk. **⚠ Pending config change: add `--spec-draft-n-max 5` to the launcher** — worth ~+10% decode, confirmed at two sampling configs 2026-08-21 (see n-max sweep below); it currently runs the default 3. **QAT Q4_0 + MTP on b10215 is the new best config** (see 2026-08-01 bench below) — 54.2 tps decode / 1,164 tps prefill / **17.5 GiB VRAM** (2.2 GiB less than Q4_K_M). Launcher still points at Q4_K_M for historical continuity; swap to QAT for reasoning-fallback deployment if VRAM headroom matters.
**HF (base):** [`lmstudio-community/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-GGUF) (Q4_K_M) · [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) → QAT Q4_0 on disk at `/data/llm/Gemma-4-QAT/gemma-4-26B-A4B-it-QAT-Q4_0.gguf`
**HF (drafter):** Google's official 26B-A4B assistant, community-packaged by Janvitos as MTP Q8_0. **This community drafter uses the correct `gemma4-assistant` arch string** (verified via `strings` on GGUF metadata) — unlike the E2B/E4B/12B community versions which had the underscore bug. So no re-conversion needed for this size.
**Chat template:** Google's updated official Jinja (strip_thinking macro, OpenAI tool response handling)
**Launcher:** [`configs/launchers/start-llamacpp-sycl-gemma4-mtp.sh`](../../configs/launchers/start-llamacpp-sycl-gemma4-mtp.sh)

## Specs

| | |
|---|---|
| Parameters | 26B total / **4B active** (MoE) |
| Quant options | Q4_K_M (post-training) · **QAT Q4_0 (recommended on b10215+MTP)** |
| File size | 15 GB (Q4_K_M) · ~13 GB (QAT Q4_0) |
| Context (trained) | 256K |
| Context (deployed) | 131,072 |
| MTP drafter | Google official assistant, Q8_0, 441 MiB (community-packaged, correct arch) |

## Benchmarks

### `--spec-draft-n-max` sweep (2026-08-21, b10566, isolated card 2, 20 runs × 300 tok)

**Result: run this model at `--spec-draft-n-max 5`, worth ~+10%.** The launcher currently passes `--spec-type draft-mtp` with no n-max, so it is on the default 3.

Swept twice — once at the cross-model harness sampling and once at this model's own production sampling — because acceptance is sampling-dependent (finding #32) and the flag is a production setting:

| n-max | harness (temp 0.6 / top-p 0.95 / top-k 20) | acc | production (temp 1.0 / top-k 64) | acc | verify batch |
|---|---|---|---|---|---|
| 3 | 59.46 | 88.7% | 58.77 | 77.8% | 4 |
| **5** ⭐ | **65.34 (+9.9%)** | 81.6% | **64.75 (+10.2%)** | 83.7% | 6 |
| 7 | 61.88 (+4.1%) | 75.7% | 60.88 (+3.6%) | 65.0% | 8 |
| 8 | 44.10 (−25.8%) | 83.8% | — | — | 9 |

VRAM held at 17.85 GiB for n-max 3–7 and stepped to 18.95 at 8. Prefill was flat at ~1,633 @ 12K across the whole sweep.

**Why 5 and not 7.** Acceptance *decays* along the chain here — 88.7% → 81.6% → 75.7% — so marginal drafted tokens stop covering their cost. Nemotron 3.5 Lightning, whose acceptance is flat at 99.5–100%, peaks at 7 instead. Step-cost growth per drafted token is nearly identical for the two models (+0.161 vs +0.174 of a baseline step), so **chain decay is the entire difference** (finding #30).

**Why never 8.** Crossing verify batch 9 costs **+71.3%** in step time — and Nemotron shows +70.6% at exactly the same boundary with the same VRAM signature. That agreement across two unrelated architectures is what makes `n_max ≤ 7` a hard rule for this card rather than a per-model observation.

**Three acceptance figures now exist for this same model + drafter:** 97.2% (the greedy `/completion` bench below), 88.7% (harness sampling), 77.8% (production sampling). They are not comparable, and quoting the 97.2% into a throughput model is what produced a wrong "+14% at n-max 7" prediction. **Tune on decode tok/s; read acceptance only to see whether the chain holds or decays.**

### On b10433 build (2026-08-21, isolated `/completion`, cold card, warm NEO cache, `cache_prompt=false`, greedy)

Re-bench after ~1 week to check whether the QAT decode "regression" flagged 2026-08-14 was persistent. Same b10433 build, same launcher, this time on card 2 (level_zero:1) with all card-2 services evacuated. **Regression appears fixed — QAT decode 62.8 tps vs 50.5 the prior week.**

| Metric | This bench | Prior b10433 (2026-08-14) | Δ |
|---|---|---|---|
| Prefill @ ~500 tok | 651 tok/s | — | — |
| Prefill @ ~2K tok | 1,264 tok/s | — | — |
| Prefill @ ~4K tok | **1,592 tok/s** | 1,377 (@ 5K) | +16% |
| Decode + MTP (512 tok, greedy) | **62.84 tok/s** | 50.5 ⚠ | **+24%** |
| MTP acceptance rate | **97.2%** (380/391) | 94.8% | +2.4pp |
| Mean accepted per draft | 2.90 (of 4 max) | — | — |
| VRAM (loaded, 131K KV Q8) | 19.9 GiB | 17.5 (@ 8K ctx) | not like-for-like |
| Load time cold | 23 s | — | — |
| Engine resets during bench | 0 | 0 | ✅ |

Comparison to same-build (b10433) benches for other models this session:

| Metric | Gemma 4 26B-A4B QAT | Ornith 1.5-9B | Ornith 1.5-35B-A3B (best variant) |
|---|---|---|---|
| Prefill @ 4K | 1,592 tok/s | 2,040 | 1,360 |
| Decode + MTP | **62.84 tok/s** | 65.44 | 32.6 |
| MTP acceptance | **97.2%** | 82.7% | 32.5% |
| VRAM | 19.9 GiB | 20.7 | 22.5 |

Gemma 4 26B-A4B basically matches Ornith 1.5-9B decode while carrying 3× the parameters (26B vs 9B, both with similar activation footprint — Gemma's ~4B active, Ornith is 9B dense). MTP acceptance of 97.2% is the highest we've measured on the stack — because Google publishes a purpose-trained MTP drafter matched to the QAT-quantized base, so target/drafter distribution alignment is perfect. This is the deployment pattern that Ornith 35B-A3B lacks and hurt in our #145/#146 benches.

**Why the "regression" appears fixed:**
- Possibility 1: b10433 image was rebuilt or upstream landed a fix under the same tag between 2026-08-14 and 2026-08-21
- Possibility 2: NEO compiler cache was cold on 2026-08-14 test, warm now (this session has been JIT-compiling SYCL kernels via other benches, so the cache directory is warmer)
- Possibility 3: 128K context allocation (vs 8K on prior bench) uses a different FA code path that happens to be faster on the same-length prompts

Any of these is plausible; hasn't been root-caused. **Practical takeaway: QAT Q4_0 + MTP is again the recommended config, matching the b10256 finding.** No "K-quant only" workaround needed on b10433 as of 2026-08-21.

### On b10433 build (2026-08-14, isolated `/completion`, warmup preflight, `cache_prompt: false`, real-workload prompts)

| Metric | **QAT Q4_0 + MTP** | **Q4_K_M + MTP** ⭐ (recommended) |
|---|---|---|
| Prefill @ 5K real prompt | 1,377 tps | **1,473 tps** |
| Decode (5K + 100 gen) | 50.5 tps ⚠ | 47.7 tps |
| MTP acceptance (5K bench) | 94.8% ⚠ | 96.1% |
| VRAM (loaded, 8K ctx KV Q8) | 17.5 GiB | 19.7 GiB |

**b10256 → b10433 delta:** K-quant path (Q4_K_M) is at parity — no change. **QAT Q4_0 regressed: decode -6% (53.5 → 50.5), MTP acceptance -5pp (100% → 94.8%).** The regression is localized to Q4_0 dequant/matmul kernel in b10433. If you need Q4_0 specifically, use rollback image `llama.cpp:sycl-f16-b10256-safe`. Otherwise Q4_K_M is the recommended path on b10433 and finding #2 ("K-quant wins at ≥26B") is fully restored.

### On b10256 build (2026-08-04, isolated `/completion`, warmup preflight, `cache_prompt: false`, real-workload prompts)

| Metric | **QAT Q4_0 + MTP** | **Q4_K_M + MTP** ⭐ |
|---|---|---|
| Prefill @ 5K real prompt | 1,335 tps | **1,475 tps** |
| Decode (5K + 100 gen) | 53.5 tps | 47.9 tps |
| MTP acceptance (5K bench) | 100% (74/74) | 96% (73/76) |
| VRAM (loaded, 8K ctx KV Q8) | 17.6 GiB | 19.9 GiB |
| Power draw under load | 115 W | 57 W |

**b10215 → b10256 delta:** QAT prefill +15% (1,164 → 1,335), Q4_K_M prefill +25% (1,180 → 1,475), decode ~parity for both. **On b10256, Q4_K_M pulls ahead of QAT on prefill by +10%** (1,475 vs 1,335), reverting the b10215-only finding that QAT wins on 26B-A4B. QAT still wins on VRAM (-2.3 GiB), decode is at parity. **New picture: choose based on VRAM headroom, not prefill.** Finding #2's "K-quant beats QAT at ≥26B" is restored on b10256; the b10215 exception was build-specific.

### On b10215 build (2026-08-01, isolated, real-workload prompts, `--cache-type-k/v q8_0`, `-c 8192`)

| Metric | **QAT Q4_0 + MTP** ⭐ | Q4_K_M + MTP |
|---|---|---|
| Prefill @ 5K real prompt | **1,164 tok/s** | 1,180 tok/s (~parity) |
| Prefill @ 1.3K real prompt | 987 tok/s | 1,099 tok/s |
| Decode (5K + 100 gen) | **54.2 tok/s** | 49.0 tok/s |
| Decode (1.3K + 150 gen) | 53.8 tok/s | 45.2 tok/s |
| MTP acceptance (5K bench) | **100%** (74/74) | 96.1% (73/76) |
| MTP acceptance (1.3K bench) | 84.9% (107/126) | 70.6% (101/143) |
| VRAM (loaded, 8K ctx KV Q8) | **17.5 GiB** | 19.7 GiB |
| Power draw under load | 42 W (of 220 W TDP) | 45 W |
| Correctness (chat + tool call) | ✓ (inherits Q4_K_M behaviour) | ✓ |

**QAT Q4_0 vs Q4_K_M on b10215+MTP:** QAT wins decode by +10.6% (54.2 vs 49.0), essentially ties on prefill, and saves **2.2 GiB VRAM**. This is a genuine surprise — historical finding #2 said "K-quant beats QAT Q4_0 at ≥26B" but that was measured on b10068 without MTP. Under b10215+MTP the ordering reverses at this size, most likely because Q4_0's simpler layout matches the new SYCL oneMKL XMX GEMM path (PR#25025) better than K-quant's super-block structure.

### On b10068 build (2026-07-19, isolated)

| Metric | Q4_K_M + MTP (Config C) |
|---|---|
| Cold 12K prefill | **20.0 s @ 650 tok/s** (was 21.5s @ 655 on b9948) |
| 5K prefill | **971 tok/s** (was ~830 on b9948, +17%) |
| Decode (peak, MTP-accepted) | **53.0 tok/s** (was ~50 on b9948, +6%) |
| MTP draft acceptance | 37–89% (highly prompt-dependent) |
| VRAM (loaded, 128K KV Q8 + drafter) | 22.9 GiB |
| Correctness (chat + tool call) | ✓ |

### b10068 → b10215 delta (Q4_K_M + MTP, like-for-like)

| Metric | b10068 | b10215 | Δ |
|---|---|---|---|
| 5K prefill | 971 tok/s | 1,180 tok/s | **+21.5%** (XMX FA PR#25025) |
| Decode | 53.0 tok/s peak | 49.0 tok/s | ~parity within noise |
| VRAM | 22.9 GiB (128K ctx) | 19.7 GiB (8K ctx) | not like-for-like (context differs) |

Prefill uplift on 26B-A4B (+21.5%) is smaller than seen on Ornith 9B (+87%) or Gemma 4 E2B (~2×) because MoE-26B is more compute-heavy per token — proportionally less benefit from the XMX GEMM FA optimization than a smaller/denser model gets. Still meaningful.

### Historical baselines (kept for reference)

| Metric | Q4_K_M base | + MTP (Config C) |
|---|---|---|
| Decode (steady-state) | 44.1 tok/s | 50.0 tok/s (+15.6%) |
| Cold 12K prefill | 22.8s @ 632 tok/s | ~21.5s @ 655 tok/s |
| Warm follow-up | 0.55s | 0.55s |
| Concurrent 2×4K | 13.9s | ~13.9s |
| VRAM (loaded) | 20.9 GB | 22.8 GB |
| MTP acceptance | — | 78%, 3.30 mean accepted tok/draft |
| KB dual-eval (OpenRouter fp8) | .76 | — |
| KB dual-eval (local Q4_K_M) | .73–.76 | — |
| pi.dev win rate | 63.3% | 63.3% |

## Config (`start-llamacpp-sycl-gemma4-mtp.sh`)

```bash
docker run -d --name llamacpp-sycl \
  --restart unless-stopped \
  --memory=20g --memory-swap=20g \
  --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video  | cut -d: -f3)" \
  --health-cmd 'curl -fsS http://localhost:8000/health >/dev/null 2>&1 || exit 1' \
  --health-interval 30s --health-timeout 5s --health-start-period 180s \
  -v /data/llm/lmstudio-community/gemma-4-26B-A4B-it-GGUF:/models:ro \
  -v /data/llm/Gemma-4-Assistant:/draft:ro \
  -v /data/llm/templates:/templates:ro \
  -p 0.0.0.0:8002:8000 \
  -e ONEAPI_DEVICE_SELECTOR=level_zero:0 \
  llama.cpp:sycl-f16 \
  -m /models/gemma-4-26B-A4B-it-Q4_K_M.gguf \
  --model-draft /draft/gemma-4-26B-A4B-it-qat-assistant-MTP-Q8_0.gguf \
  --spec-type draft-mtp \
  -ngl 99 -ngld 99 \
  -c 131072 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --cache-ram 3072 \
  --parallel 1 \
  --host 0.0.0.0 --port 8000 \
  --metrics \
  -fa on -ub 2048 -b 2048 \
  --predict 2048 \
  --min-p 0.0 \
  --temp 1.0 --top-k 64 \
  --chat-template-file /templates/gemma-4-official-current.jinja \
  --jinja \
  --reasoning off
```

## Notes

- Was locked production for months; superseded by Ornith 9B after July 2026 dual-eval bake-off
- **Historical Finding #2 no longer holds at 26B on b10215+MTP:** Q4_K_M beat QAT Q4_0 by +10% decode on b10068 without MTP. On b10215 with MTP, QAT wins decode by +10.6% AND saves 2.2 GiB VRAM. Q4_0's simpler layout matches SYCL oneMKL XMX GEMM (PR#25025) better than K-quant super-blocks. Finding #2 in main README still holds at other sizes and non-MTP configs, but has this 26B+MTP+b10215 caveat.
- **Community MTP drafter for 26B is correctly built** (uses `gemma4-assistant` hyphen arch string) — unlike the E2B/E4B/12B community versions which had `gemma4_assistant` underscore bug and had to be re-converted. So no fresh HF upload needed for the 26B drafter; the existing Janvitos Q8_0 packaging works with upstream llama.cpp b10215+.
- `--jinja` **mandatory** for tool calls; without it the built-in template drops Gemma 4's `<|tool>`/`<tool|>` delimiters and the agent loops
- Config C = vLLM-fixed → then Google-official template. Fixes tool-loop drift Config B had at long context
- `--reasoning off` currently used because PEG parser 500s; Google official template makes `--reasoning on` viable but hasn't been re-locked
- MTP drafter absolutely worth it: +15.6% decode on b10068, and on b10215 the MTP acceptance rate hits 96-100% on real prompts vs 37-89% previously — the newer build's kernel path apparently interacts better with the draft/target coherence
- 256K context loads but leaves zero margin; 128K–192K is the safe range
- **`--spec-draft-n-max` is a free +10%** and is not set in the launcher. See the sweep at the top of Benchmarks; the ceiling on this card is 7 for *any* drafted model (finding #30), and this model's own optimum inside that is 5.
- **VRAM co-residence:** QAT Q4_0 + MTP at 17.5 GiB fits alongside current prod stack (embed 2.65 + TEI 0.9 = 3.55 GiB non-chat) with 3 GiB headroom. Q4_K_M at 19.7 GiB is also workable with 0.8 GiB headroom. Both are much more co-res friendly than the historical 22.9 GiB Q4_K_M b10068 configuration.

## Status notes (moved from the README, 2026-12-05)

- **Gemma 4 26B-A4B QAT + MTP ⭐ (b10433 re-bench 2026-08-21)** (QAT Q4_0 + Google MTP Q8_0): **reasoning fallback** — QAT regression cleared; 2.90 accepted/draft. **n-max swept 2026-08-21 at both harness and production sampling: peak is `--spec-draft-n-max 5`, +9.9% / +10.2%** (findings #30, #32); 8 falls off the same cliff Nemotron does
- **Gemma 4 26B-A4B Q4_K_M + MTP (b10433)** (Q4_K_M + Google MTP Q8_0): prior bench; QAT now preferred after 2026-08-21
- **Gemma 4 26B-A4B (it) baseline** (Q4_K_M): original locked prod (pre-MTP)
