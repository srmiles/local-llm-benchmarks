# b70-serve 1.8.0: Qwen3.8-27B and Inkling 2 Mini on one B60 (card 2), 2026-12-12 00:26-00:40Z UTC

Follow-on to [the Qwen4 trial](../20261212-b70-serve-qwen4-b60/PLAN.md); same guards, same harness
(`bench-candidate.py --api openai`, decode 20 × 300 at temp 0.6 / top-p 0.95 / top-k 20, filler prompt).
`--parallel 1 --kv-cache int8 --prefix-cache-gb 0 --max-len 65536`. No ccs resets or GuC job timeouts; `:8011` restored
and generating. Scripts: [`download.sh`](download.sh), [`bench.sh`](bench.sh); log [`bench.log`](bench.log).

| Arm | Decode t/s (σ) | Prefill 500 / 2K / 5K / 12K | Engine plan | xpu-smi peak |
|---|---|---|---|---|
| `q27-solo` (`--spec off`) | 27.0 (1.5) | 753 / 990 / 1,170 / 1,200 | 22.86 GB | 22,630 MiB |
| `q27-mtp` | **89.9** (24.5) | 739 / 981 / 1,053 / 1,026 | 22.72 GB | 22,546 MiB |
| `q27-dflash`, `q27-dflash-int8pf` | **refused at 64k** | – | 24.79 / 24.87 GB incl. reserve | – |
| `ink-solo` (`--spec off`) | **70.8** (0.12) | 1,760 / 2,856 / 3,023 / 3,026 | – | 21,617 MiB |
| `ink-dflash` (`--spec auto`) | 215.4 (59.5) | 1,581 / 2,804 / 2,998 / 2,986 | – | 22,337 MiB |

llama.cpp on the same card, for scale:
- **Qwen3.8-27B:** 18.9 t/s decode with MTP and 711 t/s prefill @ 12K (UD-Q4_K_XL), [08-27](../../../models/tested/2026-08-27-unsloth-dynamic-3-vs-2.md).
- **Inkling 2 Mini:** 14.4 t/s tg128; pp4096 crashes. [11-22](../../../models/tested/2026-11-22-inkling-2-mini.md).

Readings:
- **Qwen3.8-27B:**
  - Undrafted decode is 1.4× our llama.cpp *drafted* best, and prefill at 12K is 1.7× llama.cpp's.
  - MTP decode on the filler prompt is 4.75×. The greedy code sample came in at 64.3 t/s with MTP and 27.1 without.
- **DFlash 2 does not fit Qwen3.8-27B at 64k on 24 GB.** The server log says:
  `--max-len 65536 does not fit … total 23.288 GB of 24.386 GB; + reserve 1.500 GB = 24.788 GB`.
  The drafter takes 1.67 GB and its verify slots 1.06 GB. A shorter `--max-len` (32k) was not tried.
- **Inkling 2 Mini:**
  - Works on the B60 under this engine: 70.8 t/s undrafted with σ 0.12 (llama.cpp: 14.4), and 12K prompts read at 3,026 t/s.
  - With DFlash 2 the filler-prompt decode is 215 t/s, but σ 59 says it varies widely.
- **Unexplained:** Inkling's greedy code sample, the first request after load, decoded at only 21.4 t/s solo and 9.1 t/s
  with DFlash 2 (`request:` lines in the server logs). That is well under the warm bench numbers. Qwen4's first request did
  not show this (116 vs 113). Not investigated; a warm repeat of the sample would tell.
- Disk on llm.local: 12 GB free after these downloads.
