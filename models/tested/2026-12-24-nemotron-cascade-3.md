# Nemotron-Labs Cascade 3 30B-A3B (Q4_0): tested 2026-12-24

**Status: speed-equal to Nemotron 3.5 Lightning undrafted, and it has no drafter worth running.** Solo it decodes at **74.8 tok/s** on the harness and a flat **~70 tok/s** on 20K-token code and prose prompts, in 18.88 GiB at 128K. A community DFlash-2 drafter doubles the harness number (150 tok/s) but is *slower than solo* on every real prompt, at every setting tried. Lightning + MTP keeps about a 10 % lead on temp-0.2 code only. Quality was not evaluated, and it is the only thing that could justify a swap.

Raw results, runners and server logs: [`configs/benchmarks/20261224-nemotron-cascade-3/`](../../configs/benchmarks/20261224-nemotron-cascade-3/).

## Model

- [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B), created on HF 2026-12-18, OpenMDW-1.1. Post-trained from Nemotron-3-Nano-30B-A3B-Base for agentic coding.
- **Architecture:** `nemotron_h_moe`: 52 layers (23 Mamba, 23 MoE, 6 attention), 128 experts / 6 active, 1M configured context. Same shape as Lightning, so the stock image runs it.
- **No MTP head:** `config.json` has no `num_nextn_predict_layers` and the weight index has no MTP tensors.
- **Quant:** [bartowski](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) Q4_0, 17.01 GiB.
- **Drafter:** [LeVraiCNL](https://huggingface.co/LeVraiCNL/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-GGUF) Q8_0 GGUF of [leventct's DFlash-2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2). Both are community work, not NVIDIA's.
- **NVIDIA's own scores (not reproduced here):** SWE-bench Verified 75.7, Terminal-Bench 2.1 85.3, DeepSWE v1.1 55.4. The card does not compare against Lightning.

## Method

- Image `llama.cpp:sycl-f16-e339c7d31-clean` (same as `:8011`), card 2, `:8020`, `-c 131072`, q8_0 KV, `-fa on`, `-ub 2048`, `--reasoning off` (honoured).
- **Two workloads.** `bench-candidate.py` (20 × 300 tokens on repeated filler text), and the 2026-08-22 code/prose probe (about 72K characters of real source as context, up to 800 output tokens, one run per cell).
- Card 2 is shared with the vision jobs, so the runners hold `flock /srv/fast/gpu1.lock`. `llamacpp-nemotron` had been stopped since 2026-12-17; it was neither stopped nor restored.
- 2 graph splits (fully on the GPU). No new CCS resets.

## Results: harness

| | Decode median | σ | Acceptance (per draft) | Prefill 2K / 12K | Peak VRAM |
|---|---|---|---|---|---|
| **Cascade 3 solo** | **74.81** | 0.30 | – | 1,901 / 2,113 | **18.88 GiB** |
| + DFlash-2, n-max 7, p-min 0 | 149.87 | 26.7 | 82.1 % (5.65) | 1,870 / 2,056 | 21.17 GiB |
| + DFlash-2, n-max 7, p-min 0.35 | 150.44 | 9.7 | 96.9 % (6.63) | 1,846 / 2,061 | 21.17 GiB |
| + Lightning's MTP head, n-max 7, p-min 0.6 | 79.63 | 5.3 | 97.0 % (1.76) | 1,808 / 1,982 | 21.72 GiB |
| Lightning + MTP (control) | 131.30 | 1.5 | 99.7 % (6.86) | 1,872 / 2,049 | 22.46 GiB |

`llama-bench`, undrafted, Cascade 3 vs Lightning: tg128 76.40 vs 76.66, pp512 1,129 vs 1,085, pp4096 1,921 vs 1,883.

## Results: code/prose probe (decode tok/s, acceptance in brackets)

| | Code, temp 1.0 | Code, temp 0.2 | Prose, temp 1.0 | Prose, temp 0.2 |
|---|---|---|---|---|
| **Cascade 3 solo** (r1 / r2) | 69.8 / 69.8 | 69.7 / 69.9 | 70.0 / 69.8 | 69.6 / 69.8 |
| + DFlash-2 n7, p-min 0 | 32.6 (13 %) | 42.1 (22 %) | 27.9 (9 %) | 31.3 (12 %) |
| + DFlash-2 n7, p-min 0.35 | 48.0 (32 %) | 57.9 (44 %) | 43.1 (25 %) | 44.2 (27 %) |
| + DFlash-2 n7, p-min 0.6 | 55.6 (59 %) | 66.4 (69 %) | 53.1 (73 %) | 51.9 (63 %) |
| + DFlash-2 n7, p-min 0.8 | 60.0 (85 %) | 60.7 (80 %) | 51.4 (79 %) | 51.8 (82 %) |
| + DFlash-2 n3, p-min 0.6 | 60.8 (71 %) | 61.9 (74 %) | 53.7 (66 %) | 54.5 (68 %) |
| + DFlash-2 n7, p-min 0.6, thinking on | 62.5 (68 %) | 67.5 (74 %) | 53.7 (65 %) | 56.4 (75 %) |
| + Lightning's MTP head | 54.3 (51 %) | 57.5 (63 %) | 53.0 (47 %) | 50.7 (41 %) |
| **Lightning solo** | 69.8 | 69.9 | 69.8 | 69.9 |
| **Lightning + MTP** (r1 / r2) | 56.9 / 75.2 | **77.4 / 76.6** | 57.0 / 55.4 | 56.4 / 58.3 |

- **Drafting costs more than it returns here unless chains are long.** Lightning + MTP wins only where it accepts 3.1 or more tokens per draft. Every cell at about 2.2 or fewer lost to solo. (The probe's `mean_len` counts one extra token: accepted per draft is `mean_len` − 1.)
- **Lightning + MTP on prose is 16–21 % slower than Lightning alone.** On temp-0.2 code, the `:8011` server default, MTP is worth +10 %.
- **Solo speed is content-independent** (69.6–70.0 across 12 cells). Drafted cells are single runs and vary: Lightning + MTP on temp-1.0 code gave 56.9, then 75.2.

## Follow-up: a Cascade-specific MTP head (same day)

**It does not help either.** [MrKingLollipop's oQ4e-MTP](https://huggingface.co/MrKingLollipop/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e-MTP) is Lightning's MTP head distilled on Cascade 3's own output, published for MLX only. [`make-mtp-gguf.py`](../../configs/benchmarks/20261224-nemotron-cascade-3/mtp/make-mtp-gguf.py) dequantizes it (4-bit to Q8_0) into Lightning's MTP GGUF layout. Every tensor still correlates 0.93–1.00 with Lightning's head, so the layout is right.

| Decode tok/s (acceptance) | Code, temp 1.0 | Code, temp 0.2 | Prose, temp 1.0 | Prose, temp 0.2 |
|---|---|---|---|---|
| **Solo (r3)** | **69.8** | **69.7** | **69.8** | **69.7** |
| Distilled, n3, p-min 0 | 40.9 (24 %) | 50.7 (40 %) | 38.8 (22 %) | 35.4 (17 %) |
| Distilled, n3, p-min 0.6 | 54.8 (55 %) | 61.2 (72 %) | 51.4 (44 %) | 54.1 (52 %) |
| Distilled, n3, p-min 0.8 | 59.2 (78 %) | 61.5 (86 %) | 57.1 (68 %) | 56.3 (62 %) |
| Distilled, n7, p-min 0.6 | 55.0 (54 %) | 58.8 (64 %) | 52.2 (46 %) | 51.2 (43 %) |
| Distilled, n3, p-min 0.6, thinking on | 53.5 (53 %) | 56.9 (61 %) | 55.5 (58 %) | 53.5 (51 %) |
| Lightning's head, Cascade's embeddings, n7, p-min 0.6 | 46.9 (27 %) | 47.1 (28 %) | 49.0 (38 %) | 47.8 (37 %) |

- **Harness:** distilled n3 / p-min 0.6 reaches 90.7 tok/s (σ 7.5, 93.6 %, 21.54 GiB), again only on filler text.
- **Acceptance is too low to pay.** At p-min 0 it accepts 0.5–1.2 tokens per draft here; its author reports about 1.4 on agentic traces.
- **Embeddings:** llama.cpp's MTP graph uses the draft file's own `token_embd` and `output`. Giving Lightning's head Cascade's copies made it slower than the stock file (47–49 vs 51–57), so the first graft arm was not held back by them.

## Not done

- **Quality evals**, including any head-to-head with Lightning on agentic coding.
- [latencylabs' DFlash-2](https://huggingface.co/latencylabs/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2), a second independent drafter; no GGUF of it was found.
- Context above 128K. Solo leaves about 5 GiB free, so it should have more room than Lightning + MTP, but this was not measured.
