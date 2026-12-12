# Community benchmark: AMD Radeon RX 6800 16 GB (gfx1030), Qwen4-35B-A3B (Heretic v3 IQ3_XXS) on the unixyo qwen4-rdna2 patch stack

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges), plus a 32 K prompt (`--long`). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 6800 16 GiB (Navi 21, gfx1030, wave32, no matrix cores), single card (`HIP_VISIBLE_DEVICES=0`)
- CPU: AMD Ryzen 5 5600G with Radeon Graphics (6 cores, 12 threads)
- RAM: 48.0 GiB cgroup limit (the engine runs in an LXC; the host is 64 GiB DDR4-3200 dual-channel)
- Storage: KINGSTON SNV3S1000G NVMe (Gen4), model + expert files on a 147 GiB thin volume
- OS: Linux 7.0.14-33-pve; ROCm/HIP 7.2.4 in `/opt/rocm-7.2.4`
- Strata: engine `0.1.73`, the unixyo qwen4-rdna2 patch stack applied on top (a superset of the seven `patches/qwen4/0001..0007` recipe patches — see the environment block below)
- Background workloads: the serve process is the resident brain; nothing else used the GPU during the run

## Model and configuration

- Model and quantization: Qwen4-35B-A3B **Uncensored Heretic v3** (GSQ RCO), **IQ3_XXS** — a third-party uncensored quant, *not* the stock Unsloth UD-IQ4_XS used in the 2026-12-06 report. Trunk ~15.0 GB, `--compat-bf16` pack, BF16 engram sidecar, MTP drafter `mtp-rt-xxs`.
- Context: 65,536 tokens; parallel slots: 1
- Engine arguments: `--kv int8`, `--kv-resident 20480`, `--resident-experts`, `--expert-cache auto`, `--vram-reserve-mib 512`, `--prefill auto`, `--spec 4` with the MTP drafter, `--adapt-every 2 --adapt-decay 0.97 --adapt-swaps 48`
- Engine environment (the unixyo RDNA2 kernel switches, a superset of the 12-kernel recipe set): `STRATA_HIP_ADAPT_KERNEL_COPY=1`, `STRATA_GR_RDNA=1`, `STRATA_HC_Q8=1`, `STRATA_GR_RDNA_Q8_MODE=3`, `STRATA_MMVQ_RDNA2_IL=1`, `STRATA_MMVQ_IL_WIDE=1`, `STRATA_RDNA2_HEAD=1`, `STRATA_ROUTE_WIN=1`, `STRATA_LFUSE=1`, `STRATA_MMVF_ROWS=1`, `STRATA_SMALL_UNR=2`, `STRATA_IDX_FP16=1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_ADAPT_FETCH=2`, plus the opt-in W8A8 prompt GEMMs `STRATA_DENSE_I8=1` (+ `ROT`, `QV2`, `ROT64`, `F32O`, `UPMIX`, `XREUSE`), `STRATA_ADAPT_SEED=1`, `STRATA_ADAPT_ACROSS=1`, `STRATA_ADAPT_SATBOOST=1`, `STRATA_ROW_PF=8192`, `STRATA_SIDE_MIXER=2`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_ROPE_TABLE_LAZY=1`, `GPU_PINNED_MIN_XFER_SIZE=1000000`. Thinking off, temperature 0.

## Method

Run by `python tools/strata_bench.py --url http://127.0.0.1:8082 --runs 3 --long` against the HTTP API of the already-running Strata server (model loading not timed). One warm-up chat and a 1K prompt are discarded first. Every fresh prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K / 32K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers, 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT s median (range) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 87.7 (82.9-125.9) | 0.37 (0.33-0.40) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1386.1 (1342.8-1397.6) | not measured | 2.92 (2.90-3.01) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1658.3 (1656.3-1672.6) | not measured | 9.71 (9.62-9.72) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1647.1 (1644.4-1655.7) | not measured | 19.49 (19.39-19.52) |
| agent session, follow-up turns | 9041 (9039-9044) at the last turn | see below | up to 64 | 3 | see results.json | 149.7 (87.9-160.6) | 1.95 (1.69-1.98) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.9 %; earlier-turn tokens read again per session: 5 (the ~8.2 K new tokens of the files are read once). First turn (nothing cached) first token: 1.52 s.

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 363.9 | 1.517 | 94.6 |
| 1 | 2228 | 588 | 1640 | 978.6 | 1.693 | 87.9 |
| 2 | 3932 | 2291 | 1641 | 875.4 | 1.893 | 149.7 |
| 3 | 5636 | 3995 | 1641 | 855.2 | 1.937 | 160.1 |
| 4 | 7340 | 5699 | 1641 | 846.7 | 1.957 | 159.1 |
| 5 | 9044 | 7403 | 1641 | 841.0 | 1.970 | 158.8 |

Per-request data: `results.json`.

## Against the 2026-12-06 RX 6800 report

The [2026-12-06 community report](../2026-12-06-community-rx6800-qwen4-35b-a3b-qwen4rdna2/README.md) (5700X, 47 GiB RAM, SATA SSD, UD-IQ4_XS) is the closest published neighbour on the same card and the same unixyo patch stack. Two of its settings differ from this run and are called out here:

- **Prefill** is the clean head-to-head — it is unaffected by the drafter or the W8A8 switch set, and the quant delta is small on the prompt path:

| Prompt | 2026-12-06 (5700X/SSD) | this run (5600G/NVMe) |
| --- | ---: | ---: |
| 4K | 983.6 | 1386.1 |
| 16K | 1027.4 | 1658.3 |
| 32K | not run | 1647.1 |

  The prefill lead tracks the storage and memory axis (Gen4 NVMe + DDR4-3200 vs SATA SSD + DDR4) and the W8A8 prompt GEMMs; it is not attributable to the cards (identical Navi 21 silicon).

- **Decode** is not directly comparable to that report's suite row, because this run uses `--spec 4` with an MTP drafter while the 12-06 suite used `--spec 2` (lookup drafting, no drafter). On the drafter axis the 12-06 report measured its own `--spec 4` MTP run separately at 66.4 tok/s (39.4 % acceptance); this run's chat decode under the same `--spec 4` + drafter configuration is 87.7 tok/s and the agent-session decode 149.7 tok/s. Both decode rows therefore sit above the 12-06 drafter number, but the acceptance rate is not reported here and the model quant differs, so treat the decode comparison as indicative.

## What this run does not cover

- No correctness / recall test — speed suite only.
- No concurrency test.
- The model quant (Heretic v3 IQ3_XXS) and the draft configuration (`--spec 4` + drafter, W8A8 on) differ from the 2026-12-06 UD-IQ4_XS reference, so this is a new data point on the same card, not a reproduction of that report.
- The engine is not a git checkout (copied tree), so the exact base commit is not recorded here; the patch stack is identified by the environment switches above.
- Total suite time: 158 s.
