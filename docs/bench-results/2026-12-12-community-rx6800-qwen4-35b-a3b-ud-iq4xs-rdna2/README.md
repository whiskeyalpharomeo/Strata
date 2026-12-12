# Community benchmark: AMD Radeon RX 6800 16 GB (gfx1030), Qwen4-35B-A3B UD-IQ4_XS on the unixyo qwen4-rdna2 patch stack

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges), plus a 32 K prompt (`--long`). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run. Same model and quantization as the [2026-12-06 report](../2026-12-06-community-rx6800-qwen4-35b-a3b-qwen4rdna2/README.md), on a different machine and an extended patch stack. The no-MTP ablation for this exact model is [ud-iq4xs-nomtp-rdna2](../2026-12-12-community-rx6800-qwen4-35b-a3b-ud-iq4xs-nomtp-rdna2/README.md).

## Hardware and software

- GPU and VRAM: AMD Radeon RX 6800 16 GiB (Navi 21, gfx1030, wave32, no matrix cores), single card (`HIP_VISIBLE_DEVICES=0`)
- CPU: AMD Ryzen 5 5600G with Radeon Graphics (6 cores, 12 threads)
- RAM: 48.0 GiB cgroup limit (the engine runs in an LXC; the host is 64 GiB DDR4-3200 dual-channel)
- Storage: KINGSTON SNV3S1000G NVMe (Gen4), model + expert files on a 147 GiB thin volume
- OS: Linux 7.0.14-33-pve; ROCm/HIP 7.2.4 in `/opt/rocm-7.2.4`
- Strata: engine `0.1.73`, the unixyo qwen4-rdna2 patch stack applied on top (a superset of the seven `patches/qwen4/0001..0007` recipe patches — see the environment block below)
- Background workloads: nothing else used the GPU during the run

## Model and configuration

- Model and quantization: Qwen4-35B-A3B **UD-IQ4_XS**, the exact revision of the 2026-12-06 report: `unsloth/Qwen4-35B-A3B-GGUF` commit `93903a4ac761af2b3f55e5f42e42a5264031f542`, files `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (20,516,282,464 B) and `-00002-of-00002.gguf` (11,520,258,240 B). Prepared identically to that report: trunk view via `tools/qwen4_split_gguf.py`, `--compat-bf16` pack via `tools/iq_pack.py`, uniform expert profile (`tools/make_profile.py --no-base --n-expert 256 --n-layer 40`). BF16 engram sidecar, MTP drafter `mtp-rt-xxs`.
- Context: 65,536 tokens (the 12-06 report ran 131,072); parallel slots: 1
- Engine arguments: `--kv int8`, `--kv-resident 20480`, `--resident-experts`, `--expert-cache auto`, `--vram-reserve-mib 512`, `--prefill auto`, `--spec 4` with the MTP drafter, `--adapt-every 2 --adapt-decay 0.97 --adapt-swaps 48`
- Engine environment (the unixyo RDNA2 kernel switches, a superset of the 12-kernel set used on 12-06): `STRATA_HIP_ADAPT_KERNEL_COPY=1`, `STRATA_GR_RDNA=1`, `STRATA_HC_Q8=1`, `STRATA_GR_RDNA_Q8_MODE=3`, `STRATA_MMVQ_RDNA2_IL=1`, `STRATA_MMVQ_IL_WIDE=1`, `STRATA_RDNA2_HEAD=1`, `STRATA_ROUTE_WIN=1`, `STRATA_LFUSE=1`, `STRATA_MMVF_ROWS=1`, `STRATA_SMALL_UNR=2`, `STRATA_IDX_FP16=1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_ADAPT_FETCH=2`, **plus the opt-in W8A8 prompt GEMMs that 12-06 left off** (`STRATA_DENSE_I8=1` + `ROT`, `QV2`, `ROT64`, `F32O`, `UPMIX`, `XREUSE`), `STRATA_ADAPT_SEED=1`, `STRATA_ADAPT_ACROSS=1`, `STRATA_ADAPT_SATBOOST=1`, `STRATA_ROW_PF=8192`, `STRATA_SIDE_MIXER=2`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_ROPE_TABLE_LAZY=1`, `GPU_PINNED_MIN_XFER_SIZE=1000000`. Thinking off, temperature 0.

## Method

Run by `python tools/strata_bench.py --url http://127.0.0.1:8082 --runs 3 --long` against the HTTP API of an already-running Strata server (model loading not timed); the server was started with this exact pack, so the run is self-contained. One warm-up chat and a 1K prompt are discarded first. Every fresh prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K / 32K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers, 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT s median (range) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 85.8 (75.9-135.4) | 0.36 (0.35-0.38) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1347.7 (1277.2-1349.4) | not measured | 3.00 (3.00-3.17) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1637.9 (1630.5-1642.0) | not measured | 9.83 (9.81-9.88) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1620.8 (1617.2-1624.4) | not measured | 19.81 (19.76-19.86) |
| agent session, follow-up turns | 9031 (9013-9042) at the last turn | see below | up to 64 | 3 | see results.json | 159.2 (81.8-162.5) | 2.03 (1.76-2.06) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.8 % (70.7-70.9); earlier-turn tokens read again per session: 5 (the 8,199 new tokens of the files are read once). First turn (nothing cached) first token: 1.50 s.

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 374.2 | 1.479 | 90.3 |
| 1 | 2197 | 557 | 1640 | 936.5 | 1.772 | 108.2 |
| 2 | 3901 | 2260 | 1641 | 841.5 | 1.972 | 158.1 |
| 3 | 5605 | 3964 | 1641 | 805.2 | 2.059 | 158.4 |
| 4 | 7309 | 5668 | 1641 | 810.5 | 2.048 | 158.5 |
| 5 | 9013 | 7372 | 1641 | 808.1 | 2.053 | 159.2 |

Per-request data: `results.json`.

## Against the 2026-12-06 report (same model, same card)

Same UD-IQ4_XS revision, same RX 6800, same unixyo RDNA2 base. The machine and two settings differ:

- **Machine:** 5600G (6C/12T) + 64 GiB DDR4-3200 + Gen4 NVMe vs 5700X (8C/16T) + 47 GiB + SATA SSD.
- **Drafting:** this run `--spec 4` + MTP drafter (the 12-06 *suite* used `--spec 2` lookup drafting, no drafter; 12-06 measured its own `--spec 4` MTP sidecar separately at 66.4 tok/s, 39.4 % acceptance).
- **W8A8 prompt GEMMs:** on here, off on 12-06 (the "not exact" paths, left off in that report).
- **Context:** 65,536 here vs 131,072 there (the prompt lengths tested are identical).

| Metric | 2026-12-06 | this run (`--spec 4` + drafter) | this run, no-MTP sibling |
| --- | ---: | ---: | ---: |
| chat decode (suite) | 58.6 tok/s | 85.8 tok/s | 70.3 tok/s |
| MTP sidecar decode | 66.4 tok/s (`--spec 4`) | — (the suite itself is the drafter config) | — |
| agent decode (suite) | 58.8 tok/s | 159.2 tok/s | 187.6 tok/s |
| 4K prefill | 983.6 tok/s | 1347.7 tok/s | 1353.7 tok/s |
| 16K prefill | 1027.4 tok/s | 1637.9 tok/s | 1647.1 tok/s |
| 32K prefill | not run | 1620.8 tok/s | 1628.8 tok/s |

The cleanest decode comparison is the no-MTP sibling against the 12-06 suite row (both effectively non-speculative, same W8A8-on caveat on the prompt side only): chat 70.3 vs 58.6 tok/s, agent 187.6 vs 58.8 tok/s. The agent gap is large enough that the machine axis (NVMe + faster DDR) and the W8A8 switch set cannot alone be blamed; the 12-06 agent session also ran at 131 K context with a different `--kv-resident`, so treat the agent delta as indicative rather than a measured single variable.

## What this run does not cover

- No correctness / recall test — speed suite only.
- No concurrency test.
- The W8A8 prompt GEMM switch set is on, as it was not in the 12-06 report, so the prefill rows are not a strict reproduction of that report's prefill.
- The engine is not a git checkout (copied tree), so the exact base commit is not recorded here; the patch stack is identified by the environment switches above.
- Total suite time: 160 s.
