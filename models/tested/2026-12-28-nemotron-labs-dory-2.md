# Nemotron-Labs Dory 2.0 4B: tested 2026-12-28

**Status: works on the B60 with a small SYCL patch, but it is slow for a 4B.** At NVIDIA's recommended 2 loops it decodes at **57.4 tok/s (Q4_K_M)** or **46.0 (Q8_0)** in 7–8.3 GiB at 128K. Spark-X2.6-4B does 92.3 at Q4_K_M. Extra loops cut the tokens per answer here, but not by enough to pay for the slower decode. The only reason to run it is answer quality, which was not evaluated.

Runners, patch and raw results: [`configs/benchmarks/20261228-dory2/`](../../configs/benchmarks/20261228-dory2/).

## Model

- [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF), released 2026-12-22, OpenMDW-1.1, reasoning model, 256K context.
- **Architecture (`dory2`):** 52 layers: 23 gated-delta, 23 MLP, 6 attention. The middle 24 run 1–4 times per token. The loop count is fixed at load in llama.cpp (per request in vLLM only).
- **Quants:** [ai-laboratories](https://huggingface.co/ai-laboratories/Dory2.0-4B-GGUF) Q8_0 (4.39 GB) and Q4_K_M (2.69 GB), no imatrix. SHA-256 checked.
- **No drafter tested.** Self-speculation (draft at 1 loop, verify at more) is only in NVIDIA's vLLM branch.
- **NVIDIA's own scores (not reproduced here), 1 / 2 / 4 loops:** SWE-bench Verified 47.1 / 61.5 / 65.5, AIME26 72.8 / 89.6 / 93.4, Terminal-Bench 2.1 14.5 / 25.8 / 30.1. Gemma 4 26B-A4B in the same table: 57.5, 87.0, 35.1.

## Build

- Needs draft PR [ggml-org/llama.cpp#32766](https://github.com/ggml-org/llama.cpp/pull/32766) (head `957aeb2e5`), which includes #32765.
- **That PR sends Dory's gated-delta op to the CPU on SYCL.** Dory's keys are 64 wide and its values 32. The PR allows that shape on CPU, CUDA and Metal only, and the SYCL kernel assumed equal widths.
- **[Our patch](../../configs/benchmarks/20261228-dory2/0001-sycl-rectangular-gated-delta-net-64x32.patch)** separates the two widths in the SYCL kernel, following the PR's CUDA change, and lifts the block for 64/32. `test-backend-ops -o GATED_DELTA_NET`: 103/103 supported cases pass against the CPU, including Dory's exact shape (96 heads, 3 updates).
- Each graph has 2 splits at 1, 2 and 4 loops; only the token embedding lookup is on the CPU.
- Built inside the existing bench image onto `/srv/fast`, because the root disk is 99 % full. Image: `llama.cpp:sycl-f16-pr32766-dory-rectgdn`. Bench only, not a production candidate.

## Results

Card 2, `:8020`, `-c 131072`, q8_0 KV, `-fa on`, `-ub 2048`, per-loop KV cache. Harness decode is 20 × 300 tokens. "Real" is the code/prose probe on 25K-token prompts, where the four cells agree within 0.3 tok/s.

| | Decode median (σ) | Decode, real 25K | Prefill 2K / 12K | Peak VRAM |
|---|---|---|---|---|
| Q4_K_M, 1 loop | 83.9 (0.63) | – | 2,528 / 2,536 | 6.32 GiB |
| **Q4_K_M, 2 loops** | **57.4** (0.65) | 46.4 | 1,755 / 1,752 | 6.95 GiB |
| Q4_K_M, 4 loops | 35.1 (0.03) | – | 1,063 / 1,056 | 8.79 GiB |
| Q8_0, 1 loop | 66.2 (0.06) | 55.9 | 2,569 / 2,560 | 7.57 GiB |
| **Q8_0, 2 loops** | **46.0** (0.05) | 38.6 | 1,736 / 1,749 | 8.34 GiB |
| Q8_0, 4 loops | 28.5 (0.01) | 23.9 | 1,054 / 1,059 | 9.85 GiB |
| Q8_0, 2 loops, **without our patch** | 26.0 (0.19) | – | 345 / 346 | 8.38 GiB |

- **The patch is worth +77 % decode and about 5× prefill** at 2 loops.
- **Decode drops 16–19 % at 25K context** compared with the short harness prompts.
- For scale, on other builds and dates: Spark-X2.6-4B Q4_K_M 92.3, and Lightning 30B-A3B solo about 70 on real prompts.

## Do more loops pay for themselves?

Ten short maths questions, thinking on, temp 1.0 / top-p 0.95, Q8_0, one run each:

| Loops | Correct | Tokens | Time |
|---|---|---|---|
| 1 | 9/10 (the miss hit the 6,000-token cap) | 25,769 | **404 s** |
| 2 | 10/10 | 22,538 (−13 %) | 503 s |
| 4 | 10/10 | 20,443 (−21 %) | 731 s |

- **Not in time, on this set.** NVIDIA reports 34 % and 44 % fewer tokens at 2 and 4 loops, averaged over its benchmarks. Decode costs 31 % and 57 % here, so even NVIDIA's savings would only about break even at 2 loops and lose at 4.
- Ten easy questions say nothing about accuracy, and token counts from one run are noisy.
- The 2-loop time leaves out a 41 s stall on the first question's 40-token prompt (544 s raw). New GPU kernels landed in the compile cache at that time and no later arm stalled, so it looks like a one-off compile.

## Not verified

- Answer quality, tool calling, `last_loop` KV mode, and context beyond 25K tokens.
- **Chat template:** a commenter on #32766 reports that the shipped template writes `True` / `None` instead of `true` / `null` when it replays tool arguments. Check this before any agent use.
