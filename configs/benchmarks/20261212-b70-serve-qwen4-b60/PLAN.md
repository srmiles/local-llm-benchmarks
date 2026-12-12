# Trial plan: urakozz `b70-serve` 1.8.0 + Qwen4-35B-A3B on one B60 (card 2)

**Status:** steps 0-4 done 2026-12-11 23:31-23:43Z UTC. All clean: no ccs resets, no GuC job timeouts, `:8011` restored
and generating. Quality and agent evals not run.

## Steps 2-4 result ([`bench.sh`](bench.sh), [`bench.log`](bench.log), `b70-*.json` / `.log` / `.server.log.gz`)

One B60 (card 2), `--parallel 1 --kv-cache int8 --prefix-cache-gb 0 --max-len 65536`. Harness `bench-candidate.py --api openai`,
same prompts and sampling as the 12-05 llama.cpp run (decode: 20 × 300 at temp 0.6 / top-p 0.95 / top-k 20). Medians.

| Arm | Decode t/s (σ) | Code sample, greedy | Prefill 500 / 2K / 5K / 12K | Engine plan | xpu-smi peak |
|---|---|---|---|---|---|
| `b70-solo` (`--spec off`) | **113.3** (0.16) | 116.3 | 3,353 / 4,994 / 5,242 / 5,430 | 22.81 GB | 22,590 MiB |
| `b70-mtp` | 382.4 (**50.6**) | 200.7 | 3,287 / 4,837 / 5,109 / 5,304 | 22.21 GB | 22,031 MiB |
| `b70-dflash` (`--spec auto`) | **421.5** (4.45) | **321.5** | 3,330 / 4,938 / 5,178 / 5,378 | 22.17 GB (drafter 0.64) | 22,019 MiB |
| `b70-dflash-int8pf` | 422.6 (2.8) | 320.9 | 3,332 / 5,176 / 5,355 / **5,637** | 22.20 GB | 22,047 MiB |
| `b70-dflash-128k` (load + sample only) | – | 321.7 | – | 22.17 GB (KV 1.38) | 21,817 MiB |
| llama.cpp solo (12-05, 128K) | 54.6 (0.18) | 50.7 | 1,254 / 1,606 / 1,612 / 1,555 | – | 21.57 GiB |
| llama.cpp + MTP (12-05, 64K) | 69.9 (3.52) | 22.1 | 1,174 / 1,581 / 1,565 / 1,517 | – | 22.93 GiB |

Readings:
- **Undrafted decode 2.07× llama.cpp** (113.3 vs 54.6), same card, same harness. This is the cleanest number: no drafter, σ 0.16.
- **Prefill 3.3-3.5×** at 2K-12K. `l0-int8` adds 3-5 % at 2K+ on the B60 (upstream reports more on the B70).
- **Drafted decode is flattered by the harness.** The decode prompt is repeated filler text, which a drafter predicts
  easily, so 382-422 t/s overstates real use. The greedy code sample is the fairer drafted figure: **DFlash 2 321 t/s,
  MTP 201, solo 116**. Upstream sees the same effect (its DFlash gain is ×1.7-2 on code, ~×1.0-1.2 on prose and tool calls).
- **128k fits with DFlash** (22.17 GB plan; prefill scratch shrinks from 1.8 to 1.07 GB to make room). llama.cpp + MTP did not fit at 128k.
  Not loaded past 128k.
- **Headroom is thin.** `b70-solo` peaked at 22,590 MiB, 450 MiB under the 22.5 GiB abort cap. Its prefill scratch is
  3.15 GB, the largest of the arms. The engine plans to 22.2-22.8 of 24.39 GB plus its own 1.5 GB reserve.
- Acceptance rates not measured (no `/metrics`).
- First prompt at each new length is ~3× slower (e.g. 2K: 1,299 ms then 361 ms); medians drop it. Looks like a per-shape
  warm-up; not investigated.

## Step 1 result (smoke, [`smoke.sh`](smoke.sh), [`smoke.log`](smoke.log), [`smoke.server.log.gz`](smoke.server.log.gz))

- Loaded in 21.7 s, healthy after ~35 s; B60 detected as `0xE211, 20 Xe-cores, 24.4 GB`, experimental warning printed.
- All 10,240 routed experts in VRAM. Plan at 16k: model 18.88 + KV 0.34 + prefill scratch 2.95 = **22.25 GB of 24.39**, + 1.5 GB reserve.
  xpu-smi peak **21,864 MiB** (cap 23,040). No ccs resets or GuC job timeouts.
- Greedy Fibonacci sample correct, cut by `max_tokens` 300. **116.9 t/s decode, spec off** (llama.cpp tg128 on the same card: 55.3).
  One 300-token request at a 37-token context, so the number is a hint, not a benchmark.
- First token took 4.0 s for 37 prompt ids, all of it in prefill (`server.log` request breakdown). Probably first-call
  warm-up; step 2's warmup request will tell.
- `:8011` restored and generated `OK`.
- Headroom note: 2.95 GB of the plan is prefill scratch (4096-row chunk). The DFlash 2 drafter is 0.38 GB on disk.
  At 64k + int8 KV the plan should still fit; the startup plan line is the check.
**Question:** does a hand-written Level Zero engine beat llama.cpp SYCL for Qwen4 on our hardware? Baseline is
[2026-12-05](../../../models/tested/2026-12-05-qwen4-35b-a3b.md): 69.9 t/s with MTP / 55.3 tg128 solo,
pp4096 1,548, 64K max with MTP.
**Upstream:** [urakozz/intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server) @ `4d8fb4e` (1.8.0), AGPL-3.0.

## Host facts (checked 2026-12-12 on llm.local)

| | Needed by b70-serve | llm.local | OK? |
|---|---|---|---|
| Card | B70 `0xE223`; B60 only with `ALLOW_B60_EXPERIMENT=1` (`src/cli/hardware_check.h:29`) | 2× B60 `8086:e211` | experimental |
| Driver | `xe` | `xe`, kernel `7.0.0-29-generic` | ✓ |
| GuC | 70.83.0+ only for two cards; "one card runs on any version" (`docs/guc-firmware.md`) | 70.72.1 on both cards | ✓ for 1 card |
| Disk | ~41 GB model + drafter, in the HF cache | `/` 93 GB free; HF cache `/home/srmiles/.cache/huggingface` | ✓ (~45 GB left after) |
| RAM | prefix cache `auto` = up to 29 GiB **pinned** | 61 GiB total, 37 available | **cap it**, see below |
| memlock | pinned cache wants `ulimit -l` | 8192 KiB | `--ulimit memlock=-1` on the container |

## Risks and guards

1. **VRAM ceiling.** Their one-card Qwen4 holds 28.3 of 32.5 GB at 262k (model 19.5 GB). `--max-len auto` would size to
   our full 24 GB, and 23.9 GiB on card 2 has already caused `DEVICE_LOST` + a host reboot (brain `30dccc64a0ac66e6`).
   → pass an explicit `--max-len 65536 --kv-cache int8` (explicit lengths that do not fit are refused at startup), abort
   if the startup plan or xpu-smi peak goes over **22.5 GiB**.
2. **Two tenants on card 2.** Same guards as the 12-05 run: stop `llamacpp-nemotron`, `card2-empty.sh`, EXIT trap
   restores `:8011` and checks health. No chained scripts (Oct-24 incident).
3. **Host RAM.** `--prefix-cache-gb 0` for the bench arms (also keeps runs cold); container `--memory=40g`.
4. **Third-party image** `urakozz/intel-arc-inference-server:1.8.0` from Docker Hub. Pull it, check `docker inspect`
   entrypoint is `/opt/b70/build/src/cli/b70-serve`, no `--privileged`, only `/dev/dri` passed.
5. **Card hang watch.** Keep the ccs-reset watcher (`dmesg | grep engine_class=ccs`) and add their failure line
   `Check job timeout ... not started` / `ZE_RESULT_ERROR_DEVICE_LOST`.

## Harness change (bench-candidate.py)

b70-serve has no `/completion` and no `/metrics`; its routes are `/v1/completions`, `/v1/chat/completions`, `/health`.
It returns llama.cpp-style `timings` (`prompt_n`, `prompt_ms`, `predicted_per_second`; `src/server/server.cc:1040`), so the
prefill/decode maths stays the same. Add `--api openai`:
- POST `/v1/completions` with `max_tokens` instead of `n_predict`; drop `cache_prompt` and `min_p`.
- Acceptance stays `null` (no metrics). Their startup line names the drafter; take accepted/draft from `--log-requests`
  only if needed.
The UUID at the start of every prompt already defeats the prefix cache.

## Steps

0. **Download (no card time):**
   `hf download urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ` and `...-DFlash2-W4A16-g64-AutoRound`; `docker pull`.
1. **Smoke (≤10 min, card 2):** `--spec off`, `--max-len 16384`. Pass = loads, `/health` 200, Fibonacci sample correct
   at temp 0, peak VRAM recorded. Fail = note the error and stop; the remaining arms depend on this one.
2. **Arms** (one server each, `--parallel 1 --max-len 65536 --kv-cache int8 --prefix-cache-gb 0`):

   | Arm | Extra flags | Compare with |
   |---|---|---|
   | `b70-solo` | `--spec off` | llama.cpp solo 54.6 / tg128 55.3 |
   | `b70-mtp` | `--spec mtp` | llama.cpp MTP 69.9 |
   | `b70-dflash` | `--spec auto` (picks DFlash 2 when cached) | – (no llama.cpp equivalent) |
   | `b70-dflash-int8pf` | `--spec auto --prefill-backend l0-int8` | prefill 1,548 @ 4K |

   Each arm: bench-candidate (prefill 3× {500, 2K, 5K, 12K}, decode 20 × 300 at temp 0.6 / top-p 0.95 / top-k 20) +
   one greedy code sample.
3. **Context probe (only if 2 is clean):** `b70-dflash` at `--max-len 131072`. Recorded as fits/refused, with VRAM.
4. **Restore** `:8011`, then do one real Nemotron generation (EXIT trap does both).

## Decision rule

- **≥1.5× llama.cpp MTP decode (≥105 t/s) and 128k fits** → write it up as a finding. A swap for `:8011` still needs
  the quality and agent evals that Qwen4 has never had here.
- **Faster but unstable** (any ccs reset, DEVICE_LOST) → record and drop; B60 support is upstream-labelled experimental.
- **Slower or refuses to load** → record the reason, close.

Not in scope: Ornith / Qwen3.8-9B-Distill. b70-serve compiles kernels per model shape (`gemv_bf16_M1_K5120_…`) and
has no 9B (hidden 4096) engine.
