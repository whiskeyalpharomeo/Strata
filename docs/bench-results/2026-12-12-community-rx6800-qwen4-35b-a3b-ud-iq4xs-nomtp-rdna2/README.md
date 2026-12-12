# Community benchmark: AMD Radeon RX 6800 16 GB (gfx1030), Qwen4-35B-A3B UD-IQ4_XS, no-MTP ablation on the unixyo qwen4-rdna2 patch stack

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges), plus a 32 K prompt (`--long`). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run. This is the drafter-off half of an ablation pair: the sibling report [ud-iq4xs-rdna2](../2026-12-12-community-rx6800-qwen4-35b-a3b-ud-iq4xs-rdna2/README.md) ran the identical model, pack, machine and environment with the MTP drafter enabled (`--spec 4`). The only difference between the two runs is the drafter.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 6800 16 GiB (Navi 21, gfx1030, wave32, no matrix cores), single card (`HIP_VISIBLE_DEVICES=0`)
- CPU: AMD Ryzen 5 5600G with Radeon Graphics (6 cores, 12 threads)
- RAM: 48.0 GiB cgroup limit (the engine runs in an LXC; the host is 64 GiB DDR4-3200 dual-channel)
- Storage: KINGSTON SNV3S1000G NVMe (Gen4), model + expert files on a 147 GiB thin volume
- OS: Linux 7.0.14-33-pve; ROCm/HIP 7.2.4 in `/opt/rocm-7.2.4`
- Strata: engine `0.1.73`, the unixyo qwen4-rdna2 patch stack applied on top (a superset of the seven `patches/qwen4/0001..0007` recipe patches — see the environment block below)
- Background workloads: nothing else used the GPU during the run

## Model and configuration

- Model and quantization: Qwen4-35B-A3B **UD-IQ4_XS**, the exact revision of the 2026-12-06 report: `unsloth/Qwen4-35B-A3B-GGUF` commit `93903a4ac761af2b3f55e5f42e42a5264031f542`, files `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (20,516,282,464 B) and `-00002-of-00002.gguf` (11,520,258,240 B). Prepared identically to that report: trunk view via `tools/qwen4_split_gguf.py`, `--compat-bf16` pack via `tools/iq_pack.py`, uniform expert profile (`tools/make_profile.py --no-base --n-expert 256 --n-layer 40`). BF16 engram sidecar. **No MTP drafter** (no `--mtp`; `--spec 4` has no drafter to run, so the run is the plain non-speculative decode).
- Context: 65,536 tokens; parallel slots: 1
- Engine arguments: `--kv int8`, `--kv-resident 20480`, `--resident-experts`, `--expert-cache auto`, `--vram-reserve-mib 512`, `--prefill auto`, `--spec 4` **without `--mtp`**, `--adapt-every 2 --adapt-decay 0.97 --adapt-swaps 48`
- Engine environment: identical to the sibling ud-iq4xs run — the unixyo RDNA2 kernel switches, a superset of the 12-kernel recipe set, including the opt-in W8A8 prompt GEMMs (`STRATA_DENSE_I8=1` + `ROT`, `QV2`, `ROT64`, `F32O`, `UPMIX`, `XREUSE`). Full list: `STRATA_HIP_ADAPT_KERNEL_COPY=1`, `STRATA_GR_RDNA=1`, `STRATA_HC_Q8=1`, `STRATA_GR_RDNA_Q8_MODE=3`, `STRATA_MMVQ_RDNA2_IL=1`, `STRATA_MMVQ_IL_WIDE=1`, `STRATA_RDNA2_HEAD=1`, `STRATA_ROUTE_WIN=1`, `STRATA_LFUSE=1`, `STRATA_MMVF_ROWS=1`, `STRATA_SMALL_UNR=2`, `STRATA_IDX_FP16=1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_ADAPT_FETCH=2`, `STRATA_DENSE_I8=1` (+ `ROT`, `QV2`, `ROT64`, `F32O`, `UPMIX`, `XREUSE`), `STRATA_ADAPT_SEED=1`, `STRATA_ADAPT_ACROSS=1`, `STRATA_ADAPT_SATBOOST=1`, `STRATA_ROW_PF=8192`, `STRATA_SIDE_MIXER=2`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_ROPE_TABLE_LAZY=1`, `GPU_PINNED_MIN_XFER_SIZE=1000000`. Thinking off, temperature 0.

## Method

Run by `python tools/strata_bench.py --url http://127.0.0.1:8082 --runs 3 --long` against the HTTP API of an already-running Strata server (model loading not timed); the server was started with this exact pack and no `--mtp`, so the run is self-contained. One warm-up chat and a 1K prompt are discarded first. Every fresh prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K / 32K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers, 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT s median (range) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 70.3 (63.6-72.2) | 0.35 (0.34-0.37) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1353.7 (1301.4-1358.8) | not measured | 2.99 (2.98-3.11) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1647.1 (1644.0-1651.4) | not measured | 9.78 (9.75-9.80) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1628.8 (1626.3-1635.6) | not measured | 19.72 (19.63-19.74) |
| agent session, follow-up turns | 9015 (9013-9059) at the last turn | see below | up to 64 | 3 | see results.json | 187.6 (67.5-211.5) | 2.02 (1.74-2.05) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-71.0); earlier-turn tokens read again per session: 5 (the 8,199 new tokens of the files are read once). First turn (nothing cached) first token: 1.49 s.

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 383.3 | 1.444 | 64.5 |
| 1 | 2197 | 557 | 1640 | 948.3 | 1.750 | 67.5 |
| 2 | 3901 | 2260 | 1641 | 844.9 | 1.965 | 80.4 |
| 3 | 5605 | 3964 | 1641 | 821.7 | 2.020 | 122.0 |
| 4 | 7309 | 5668 | 1641 | 818.2 | 2.029 | 131.9 |
| 5 | 9013 | 7372 | 1641 | 812.7 | 2.043 | 167.9 |

Per-request data: `results.json`.

## MTP drafter ablation (against the sibling run)

Identical model, pack, machine and environment; the only difference is `--mtp mtp-rt-xxs` + `--spec 4` (on in the sibling, off here):

| Metric | this run (no MTP) | sibling (MTP, `--spec 4`) | delta |
| --- | ---: | ---: | --- |
| 4K prefill | 1353.7 tok/s | 1347.7 tok/s | within noise |
| 16K prefill | 1647.1 tok/s | 1637.9 tok/s | within noise |
| 32K prefill | 1628.8 tok/s | 1620.8 tok/s | within noise |
| chat decode | 70.3 tok/s | 85.8 tok/s | **+22 % with the drafter** |
| agent decode | 187.6 tok/s | 159.2 tok/s | **−15 % with the drafter** |
| agent cache hit | 70.7 % | 70.8 % | unchanged |

Reading:

- Prefill is untouched, as expected — speculative decoding only changes the decode path.
- On free-form chat the drafter is a clear net win (+22 %): accepted drafts turn verify-window work into nearly free tokens.
- On the cache-heavy agent session the drafter is a net loss (−15 %): the session is dominated by prefix re-reads, where the verify-window machinery (extra staged rows per round, draft-layer traffic) runs on every step while the drafts it produces are short-lived. The no-drafter decode wins there.
- One config therefore cannot serve both workload classes optimally; a per-workload drafter toggle is the practical fix.

Caveat: the no-MTP agent median (187.6) has a wide run-to-run spread (67.5-211.5) driven by cache-hit variance in the early turns (the turn-1 decode dips to 67.5 in run 1); the later, fully-warmed turns settle at 122-168 tok/s. The directional result (drafter hurts the cache-heavy loop) is consistent with the mechanism, not an outlier.

## Against the 2026-12-06 report

This run is the closest apples-to-apples decode comparison against the [2026-12-06 report](../2026-12-06-community-rx6800-qwen4-35b-a3b-qwen4rdna2/README.md): same model revision, same card, and both effectively non-speculative (that report's suite used `--spec 2` lookup drafting, no MTP drafter). Remaining deltas: machine (5600G/64 GiB DDR4-3200/Gen4 NVMe vs 5700X/47 GiB/SATA SSD), W8A8 prompt GEMMs (on here, off there), and context (65,536 here vs 131,072 there). Chat decode 70.3 vs 58.6 tok/s; agent decode 187.6 vs 58.8 tok/s (indicative, see the caveat above and the 131 K context difference).

## What this run does not cover

- No correctness / recall test — speed suite only.
- No concurrency test.
- Acceptance rate of the sibling's drafter is not measured here (the suite does not report it); the 2026-12-06 report measured 39.4 % for the same drafter on the same card.
- The engine is not a git checkout (copied tree), so the exact base commit is not recorded here; the patch stack is identified by the environment switches above.
- Total suite time: 164 s.
