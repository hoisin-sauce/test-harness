# KVC kernel version ledger (features and measured performance)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


Date: 2026-12-22
Scope: standalone KVC prototype variants (`buildchain/kvc_*`) and the
server-integrated / llama.cpp builds tested alongside them.

All timings below are RX 9060 XT 16 GB (16 SMs, 4 MiB L2, 265 GB/s measured
copy bandwidth, 40 TFLOPS FP16). Unless stated otherwise, attention values are
medians in microseconds at `n_ids = 512 / 2048 / 8192`, `rotate = 0`.

**Important measurement caveat:** several directories contain early raw
`bench_*.json` files with ~0.8 us values caused by the missing stream sync /
flush defects documented in `docs/plans/KVC_PROTO_REPORT.md` section 3. Those are invalid
and ignored here. Corrected sweeps are the `corr_*.json` files,
`kvc_proto/bench.json`, `kvc_final/bench.json`, and the floor/MQ/radix probes.
Several source-only iterations (`opt3..7`, `opt9..11`) have only a copied legacy
`bench.json`; no valid per-variant JSON was saved for them.

## 1. Invariant features shared by every standalone KVC decode variant

- **KVC1** per-(KV head, channel) reciprocal K/Q scaling (`k_inv` on K,
  `q_scale` on Q).
- **Orthonormal FWHT-256** rotation on K/V at append and Q/output at decode
  (optional; self-inverse).
- **Asymmetric K8V5 storage:** K = ggml Q8_0 (`8 x 34 B = 272 B/row`),
  V = ggml Q5_1 (`8 x 24 B = 192 B/row`). Per `(cell, KV head)` = 464 B vs
  1024 B FP16 = 2.207x smaller; 59,392 B per 64-cell page for 2 KV heads/layer.
- Fused byte-exact append (`kv_append_fused_kernel`) and CPU-reference
  `--verify`: 0 K/V byte mismatches in every verified variant.
- Sparse decode over selected KV cell `ids[]` (QSA-like top-k selection is
  outside the standalone attention kernel).

## 2. Standalone kernel version/feature matrix

### 2.1 Baseline and early optimization passes (source iterations)

| Directory | Main feature changes | Valid measured attention (512/2048/8192 us) |
|---|---|---|
| `kvc_merge` / mode 0 legacy | original single-query sparse kernel, one block per head, per-dim PV | **286.46 / 1060.80 / 4106.97** (RMW; range 275-286 / 1017-1061 / 3946-4107) |
| `kvc_merge` / mode 1 v1 | warp-parallel single-head, registers + block reduction, same harness | **182.75 / 644.08 / 2469.79** (RMW) |
| `kvc_opt` / `opt3` | early GQA-style cooperative 16B uint4 staging, warp-per-cell QK, block softmax, per-dim PV; `tile=32`, `max_splits=16` | no valid new-kernel capture (bench.json is legacy baseline copy) |
| `opt4` | `__launch_bounds__(256,1)`, register prefetch of all 3 K + 2 V uint4 chunks, `__expf` | no valid capture |
| `opt5` | pipelined next-tile prefetch helper overlapping DRAM latency with current tile compute | no valid capture |
| `opt6` | tile 16; separate raw + decoded float LDS tiles; one-time per-tile decode (256 threads = 1 dim/cell); vectorized uint4 staging | no valid capture |
| `opt7` | adds memory-only floor kernel (`kvc_mem_floor_kernel`) for lower-bound measurement | no valid capture |

### 2.2 GQA-fused FP16 mixed-dot generation (corrected data)

| Directory | Features | Measured attention (512/2048/8192 us) |
|---|---|---|
| `kvc_merge` mode 2 (GQA f32, tile16, splits16) | GQA-fused split-KV: 1 CTA per `(kv_head, split)`, 8 warps = 8 query heads sharing decoded K/V in LDS; online softmax + LSE merge | **35.46 / 76.75 / 201.62** (RMW) |
| `kvc_merge` mode 2 (tile8, splits32) / `kvc_f32t8` | GQA f32 tile8 | **49.08 / 75.03 / 163.39** (RMW; s16 43.01/78.11/210.69; s8 47.71/97.43/320.94) |
| `kvc_f16` | FP16 mixed-dot mode 3: half K/V tiles, `amd_mixed_dot` (`v_dot2_f32_f16`) QK and pair-PV; tile16 | **45.74 / 66.53 / 131.15** (RMW; s16 41.67/68.88/170.8, s8 45.79/96.64/289.39) |
| `kvc_f16t8` | tile 8, separate `s_qbuf`, FP16 mixed-dot | **32.45 / 51.36 / 117.85** (RMW; s16 34.3/63.23/172.48, s8 45.49/98.79/304.27) |
| `kvc_f16t8b` | aliases decoded K/V/qbuf over one `s_dec` LDS allocation | **45.87 / 64.09 / 130.20** (RMW; slower 10-40%) |
| `kvc_f16t8b_s64` | same as `f16t8b`, splits 64 | **59.16 / 75.83 / 128.99** (RMW; s32 45.66/63.95/130.31) |
| `kvc_opt8` | mode3 FP16 mixed-dot addition; legacy/v1 retained for A/B; tile8, max_splits32; aliased decoded LDS | **46.24 / 65.49 / 131.03** (RMW) |
| `kvc_opt8n` | non-aliased `s_kh`, `s_vph`, `s_qbuf` shared arrays | **31.86 / 62.39 / 118.53** (RMW) |
| `kvc_opt9` | removed legacy/v1 kernels; max_splits 16; source-only | no valid capture |
| `kvc_opt10` | tile 16, max_splits 32; source-only | no valid capture |
| `kvc_opt11` | tile 16, max_splits 16; adds explicit RMW flush kernel + persistent floor; source-only | no valid capture |
| `kvc_opt12` | tile 12, aliased `s_dec`, max_splits 32 | **44.68 / 64.29 / 129.01** (RMW) |
| `kvc_opt12n` | tile 12, non-aliased `s_kh`/`s_vph`/`s_qbuf` | **45.09 / 63.31 / 124.67** (RMW) |
| `kvc_pipe8` | pipeline reorder: prefetch next raw tile, compute, store raw after compute; tile 8 | **44.96 / 62.02 / 128.14** (RMW) |
| `kvc_pipe12` | same pipeline schedule, tile 12 | **44.80 / 64.42 / 128.63** (RMW) |
| `kvc_ro8` | pipeline/tile8 variant with read-only XOR 64 MiB flush | **30.65 / 58.66 / 108.54** (RO) |
| `kvc_roopt8n` | non-aliased tile8 + read-only flush | **44.80 / 59.88 / 122.20** (RO) |

### 2.3 Vector-decode, diagnostics, and final canonical

| Directory | Features | Measured attention (512/2048/8192 us) | Memory floor (same harness) |
|---|---|---|---|
| `kvc_vdec8n` | **vectorized full-tile decode**: one warp decodes one cell-pair; lane owns 8 dims, aligned 16 B K / two 16 B V-pair stores; tile 8; best observed reps15 | **30.13 / 46.62 / 104.77** (RO; best observed run) | 13.02 / 22.53 / 55.81 |
| `kvc_vdec8nlr` | low-register variant: scalarized pair decode, `unroll 1`, fewer live regs | **37.14 / 55.37 / 122.89** (RO) | 19.81 / 29.31 / 61.94 |
| `kvc_vdec_ro8` | vector decode + read-only XOR flush | **30.10 / 47.23 / 105.87** (RO) | 13.00 / 22.73 / 55.85 |
| `kvc_vregs64` | compiler VGPR cap 64 | **32.34 / 56.43 / 140.34** (RO) | 12.76 / 28.51 / 55.34 |
| `kvc_vregs80` | compiler VGPR cap 80 | **36.63 / 51.88 / 124.96** (RO) | 13.90 / 22.87 / 55.95 |
| `kvc_vregs80_ro8` | VGPR cap 80 + RO flush/tile8 | **33.13 / 59.47 / 137.30** (RO) | 16.25 / 23.96 / 55.67 |
| `kvc_vdec8nu1` | `u1`: 72 VGPR / 0 spills (reduces 97 -> 72), vector decode, tile8 | **31.10 / 48.23 / 110.74** (RO) | 14.11 / 23.38 / 60.99 |
| `kvc_sorted` | sorted selected cell ids (locality diagnostic, ascending cells) | **34.12 / 45.34 / 102.32** (RO) | **13.13 / 17.12 / 44.22** |
| `kvc_vdec8nu1_sorted` | u1 + sorted ids | **30.53 / 46.97 / 110.23** (RO) | 11.59 / 17.97 / 36.61 |
| **`kvc_proto` / `kvc_final`** | **canonical**: mode 3 FP16 mixed-dot GQA split-KV (32 splits) + vectorized full-tile decode + non-aliased LDS + read-only flush; modes 0/1/2 retained for A/B | **34.65 / 51.06 / 107.16** (RO, reps30; rotated 32.08 / 54.24 / 108.19; best observed run 30.13 / 46.62 / 104.77) | 19.37 / 23.99 / 59.81 (improved floor; older floor 14.30 / 30.13 / 59.81) |

Canonical append: 4096 tokens x 2 KV heads (20.58 MB R+W) = 106.82 us
unrotated / 118.05 us rotated = **174.3 GB/s (65.8% of 265 GB/s)**, byte-exact.

### 2.4 Floor/launch/alternative layout probes

| Directory | Purpose / features | Result (512/2048/8192 us) |
|---|---|---|
| `kvc_floor`, `kvc_floor2`, `kvc_floor2ro` | early memory-only floor kernels; `floor2ro` = improved persistent kernel + RO flush | floor 16.04/28.41/81.40; 16.30/29.22/84.88; **14.30/30.13/59.81** |
| `kvc_floor3` | 4x-independent-load MLP floor variant | floor 14.01 / 23.59 / 65.13 (no win) |
| `kvc_launch` | empty-kernel launch/event overhead probe | **11.84 / 10.81 / 11.51** per kernel launch |
| `kvc_h5floor` | H5 hypothetical 3-bit 480 B/cell row layout floor (not exact K8V5; breaks byte contract) | floor **11.73 / 16.57 / 30.25**; attention header 30.60/47.25/106.24; excluded from exact proof |
| `kvc_interleave` | interleaved `[cell][kv_head][K272][V192]` cell layout; verified 0 byte mismatches | **39.91 / 54.14 / 110.65** (RO; slower, rejected; append 109.88/126.52 us) |
| `kvc_serverlayout` | exact llama.cpp server layout: separate K/V `[cell][kv_head][row]`, K cell 544 B / V cell 384 B; verified 0 byte mismatches | **30.44 / 58.35 / 118.73** (RO; wins only n=512, slower at 2048/8192; integration reference) |
| `kvc_mq` | **H8 multi-query** kernel: NQ=2/4 queries share one decoded K/V tile; 97/110/138 VGPR, 0 spills, 0 byte mismatches, 0 max_abs_err | NQ=2 **1.42-1.54x** vs NQ sequential launches; NQ=4 **1.79-2.23x** (mq/seq e.g. n8192 r0 211.02/387.6 = 1.84x); does not change single-token decode |
| `kvc_multistream` | 1/2/4/6/8 HIP streams with separate output/scratch, aggregate wall = max stream time | 8 streams aggregate scaling **1.67x / 1.85x / 1.78x**; walls 165.3 / 252.7 / 493.6 us (sublinear; not kernel win for single stream) |
| `kvc_radix` | page-table/COW probe: 10 logical pages -> 6 physical before COW -> 7 after; 4 pages (237,568 B) saved/layer before COW, 3 (178,176 B) after; rotated+unrotated 0 failures | pre-mapped decode 21.23 us; GPU gather alone 2.39 us; gather+decode 22.21 us (+0.99 us/+4.65%); one 59,392 B COW page copy 7.27 us; 4-page clone 12.66 us |

## 3. Feature -> observed effect (what actually paid)

- **GQA fusion + split-KV + FP16 mixed dot (mode 3):** mode 0 286/1061/4107
  -> mode 3 tile8 f16 32.45/51.36/117.85 = **8.8x / 20.7x / 34.8x** (RMW
  same-harness comparison).
- **FP16 mixed-dot vs f32 GQA (tile8, s32):** 49.08/75.03/163.39 ->
  32.45/51.36/117.85 (~1.5x at 512, ~1.4x at 8192).
- **Tile 16 -> tile 8 (f16):** 45.74/66.53/131.15 -> 32.45/51.36/117.85
  (~1.3x at 512).
- **Aliased vs separate decoded LDS:** aliasing (`f16t8b`, `opt8`, `opt12`)
  costs ~10-40%; non-aliased (`opt8n`, `f16t8`, canonical) wins.
- **Splits 32 is the sweet spot** for tile8 f16: s8 45.49/98.79/304.27, s16
  34.3/63.23/172.48, s32 32.45/51.36/117.85, s64 59.16/75.83/128.99.
- **Vectorized full-tile decode:** f16t8 32.45/51.36/117.85 -> vdec8n
  30.13/46.62/104.77 (~5-10%).
- **Pipeline/prefetch reordering:** pipe8/12 and opt4-7 stay in the
  44-45/62-65/128-129 us RMW band; no large win beyond predecode/vector decode.
- **VGPR `u1` cap:** 34.65/51.06/107.16 -> 31.10/48.23/110.74: modest small-n
  gain, slight large-n regression; 0 spills.
- **Read-only flush:** corrects methodology (removes dirty-L2 write-back
  charged to kernel); not a kernel speedup, changes RMW 32.45/51.36/117.85 to
  RO 30.65/58.66/108.54 (run noise at 2048).
- **Sorted ids:** limited benefit (floor 59.81 -> 44.22 us at n8192; attention
  102.32 vs 107.16), and sorting is not free in production.
- **4x-MLP floor3:** no win (65.13 vs 59.81 floor at n8192): memory path already
  MLP/bandwidth limited.
- **H8 multi-query:** only real ~2x improvement (NQ=4 1.79-2.23x) for
  multi-token/MTP-verify batches; preserves K8V5 bytes.
- **H5 3-bit:** only floor below exact 2x target, but non-exact format, ~50x
  synthetic MSE, no Qwen4 quality evidence; excluded.
- **Interleaved/server layouts:** no improvement over canonical; server layout
  used only as integration reference.

## 4. Server-integrated builds and kernel features

These are the llama.cpp-side builds used to test the kernels in a real server
(`-fa on -ctk q8_0 -ctv q5_1`, Qwen4-35B-A3B IQ2_XXS).

| Build / artifact | Kernel / features | Measured performance |
|---|---|---|
| `tools/llama-b13077-rocm` | prebuilt upstream b13077 (`9b2d8001a`), clang 22.1.8, full ROCm/Tensile runtime | parity probe (2969-token prompt, 128 out, q8 KV, MTP3): prefill **306.5 tok/s**, decode **74.0 tok/s**; stock/pre-agent build also shows contrived-prompt suffix echo |
| `build-hip-stock` (`llama.cpp-latest` `a48159c`) | self-built clang 24/ROCm 10.2; local compile fixes + OP timing diagnostics; no KVC/QSA custom sparse patch | prefill **220.3 tok/s**, decode **68.6 tok/s** (same MTP3 probe); echo present on contrived beta |
| `build-hip-9b2` / `9b2-bundle` (`9b2d8001a`) | self-built upstream 9b2 with clang 24; bundle runtime pairing | prefill **189.4 tok/s**, decode **72.1 tok/s**; echo present |
| `build-hip-9b2-bundle-mmq` | our ggml + b13077 ROCm runtime + `GGML_CUDA_FORCE_MMQ=ON` | prefill **387.4 tok/s**, decode **90.9 tok/s** (2969 prompt, MTP3) |
| `build-hip-qsa-bundle` | QSA sparse decode + radix/context/checkpoint work (Dec 12 tree; predates later sparse patch in part) | harness-context sweep (7K prompt, 512-token gen, q8 KV, 2 reps): no MTP **58.7 tok/s**; MTP-3 **117.2** (no kv-unified) / **119.3** (`--kv-unified`); MTP-5 **128.0**; prefill 1052-1105 tok/s |
| `build-hip-moefuse-bundle` | QSA + MoE decode kernel tuning (rows_per_block, MMQ/MMVQ), deeper MTP; the ~130 tok/s build | depth 5: 128.4 tok/s (sd 0.4); **depth 8: 133.7 tok/s** (sd 0.5, +4.1%); `rpb` 2/4/8 neutral; `p_min` gating loses (130.5 -> 125.9/120.8); expert `k=4` +10% (139.5 at MTP5). 16-token check still shows suffix echo. |
| `build-hip-kvc-q51` | intermediate build with `GGML_CUDA_FA_QUANTS=...;q8_0-q5_1;...` so q5_1 V stays native (removes full-tensor f16 conversion warning) | enables native q8_0/q5_1 vector path; fork determinism fixed; used for q51 probe |
| `build-hip-kvc-opt` (current) | isolated `llama.cpp-kvc`: gated `GGML_KVC_ATTN=1` server-layout KVC decode kernel (`kvc_attn_server.cuh`: mode-3 FP16 mixed-dot GQA split-KV, 32 splits, 2-launch merge, server K/V strides 544/384 B, QSA mask compaction hook) + native q8_0/q5_1 FA quants + byte-load q5_1 dequant fix + `qwen4exp.cpp` local-idxs/can_reuse patch | server check 10.1K prompt, 16-token gen, single runs: off→on **56.67→58.81 tok/s** (v2 run 56.09→58.47); long answer exact `Record 0003: asset tag ALPHA-0003`; short continuation differs after correct first sentence (arithmetic order). Gate dispatches dense short `n_ids=256 mask=1` and sparse long `n_ids=2051 mask=0`. Not a controlled 512-token benchmark. Standalone server-layout kernel: 30.44/58.35/118.73 us. |
| `build-hip-radix-bundle` | old radix/context server bundle (mixed 12/12 ggml-hip) | radix/COW probe: c0/fork equal, COW pages normal (20 pages lp_src 0..19 -> lp_dst 60..79; or 12..19 -> 72..79); contrived-prompt copy/echo present |
| `kvc_reuse_probe2b` / `kvc_state_compare4` (current `build-hip-kvc-opt`, `--kv-unified --ctx-checkpoints 0`) | validates generic path and aligned prefix reuse | aligned reuse state byte-identical to full eval (81,056,048 B q8_0/q5_1; 83,033,648 B q8_0/q8_0; 83,635,176 B retrieval); unaligned cut differs 53,371,775 B; aligned output equals full eval; retrieval answers ALPHA-0003 |

## 5. Bottom line

- The standalone KVC decode line converged from ~286/1061/4107 us (legacy) to
  canonical **34.65 / 51.06 / 107.16 us** (best observed 30.13/46.62/104.77),
  with the big wins from GQA fusion + FP16 mixed dot + non-aliased tile8 +
  read-only flush, and smaller gains from vectorized full-tile decode.
- No single-token exact-K8V5 variant reached 2x beyond canonical; the memory
  scatter floor (59.81 us at n8192) and sorted floor (44.22 us) plus two-kernel
  launch cost bound the remaining gap.
- The only verified further ~2x win is **H8 multi-query** for NQ=4 (1.79-2.23x,
  MTP/multi-token verification), which preserves K8V5 bytes and is not a
  single-token speedup.
- In the server, **MTP speculative decoding/deeper draft** is the dominant
  end-to-end lever (58.7 -> ~128-134 tok/s), not the KVC attention kernel
  (~2-4% single-run effect at 10K context); MoE row-block tuning is neutral and
  expert top-k=4 is a quality trade.
- The previously investigated q5_1 radix/suffix-echo behavior is a greedy
  prompt-copy loop present across stock, old, moefuse, generic and KVC builds;
  aligned q5_1 reuse is byte-identical to full evaluation.

## 6. Unified best kernel (2026-12-22)

`llama.cpp-kvc/ggml/src/ggml-cuda/kvc_attn_server.cuh` now merges the best
features into one server kernel for `build-hip-kvc-opt`, with minimal radix
indirection and exact branch checkpoints. Full detail and evidence:
`docs/plans/KVC_UNIFIED_BEST.md`.

- Kernel: canonical mode-3 FP16 mixed-dot GQA split-KV (32 splits, tile 8,
  non-aliased LDS, vectorized decode) + H8 multi-query NQ=2/3/4 chunking
  (MTP verify, Q5_1 V) + per-chunk exact QSA compaction with device counts
  (no host sync, padded ids cost no work) + pre-mapped cell-id only radix path
  + Q8_0 V single-token compatibility; larger prefill batches stay on generic
  tile kernels (`nq > 16` rejected).
- Server: radix tail checkpoints at 64-token block boundaries (when the radix
  API is used or min-step <= 1024; `LLAMA_RADIX_TAIL_CKPT=0` to disable) and a
  fork-boundary checkpoint for replay forks, so radix branches evaluate only
  novel suffix tokens (`prompt_n=136` vs `1224`, shared prefix 1088).
- Final validation (jobs `ddf8d1f2`, `3d18b285`, `aa214a54`, `6004be35`):
  - MTP K8V5 9.6K prompt/128 out: **106.23 vs 100.45 tok/s (+5.75%)**,
    output identical, dispatch `nq=9` multi-query;
  - single-token K8V5 10.1K prompt: **58.66 vs 56.77 tok/s (+3.3%)**, both
    answer `ALPHA-0003` (wording flip is greedy near-tie);
  - block-table radix 10.1K prompt: K8V5 58.15 vs 56.27 (+3.3%),
    q8_0/q8_0 57.75 vs 56.53 (+2.2%), identical `ALPHA-0003`;
  - radix fork 1088/1224: tail-on first fork `checkpoint=1088`, `prompt_n=136`
    (tail-off first fork `checkpoint=964`, `prompt_n=260`; second fork gets
    exact 1088 checkpoint via fork-boundary logic), 0 fork failures, same for
    block-table path.

## 7. Aggregate multi-agent maxima by context boundary (2026-12-22)

Full methodology and evidence: `docs/plans/AGENTS_AGGREGATE_MAX.md`; machine summary
`buildchain/agents_aggregate_probe/summary.json`; probe
`tools/_agents_aggregate_probe.py`.

Using the unified kernel (K8V5, `GGML_KVC_ATTN=1`), request queue ON, block
table OFF, MTP draft 6-7, K=8-9 concurrent forks, the maximum aggregate decode
throughput observed per configured context boundary is:

| ctx cap | prompt_n | best config | aggregate decode tok/s | aggregate wall tok/s |
|---:|---:|---|---:|---:|
| 4,096 | 2,307 | K9 draft6 | **475.67** | 431.98 |
| 8,192 | 4,744 | K8 draft6 | **476.95** | 460.53 |
| 16,384 | 13,131 | K9 draft7 | **412.77** | 397.85 |
| 32,768 | 29,181 | K9 draft6 | **322.46** | 320.08 |
| 65,536 | 60,691 | K9 draft6 | **250.53** | 241.49 |
| 131,072 | 126,288 | K8 draft7 | **125.14** | 124.62 |
| 262,144 | 257,041 | K8 draft7 | **26.88** | 24.53 |

Overall maximum ~477 aggregate decode tok/s (461 wall) at 8K, essentially tied
with 4K (476 decode).  Queue batching was the largest lever (K7/draft8 8K
queue off 262.78 -> on 422.95, 1.61x); KVC ON beat off (350.72 ->
476.95 max), Q8_0/Q8_0 lost to Q5_1 (297.96 vs 476.95), and block table ON lost
to OFF (361.50 vs 476.95).  Context scaling drops sharply at >=80K (QSA auto
local window + wider selection/mask work).

**Output caveat:** `tools/_agents_aggregate_output_check.py` verified the
synthetic benchmark outputs are prompt-copy/repetition (7/8 rows echo prompt;
identical with KVC off), so the 477 tok/s maxima are degenerate copy-mode
throughput, not functional harness throughput.  Retrieval checks with clean
prompts are functional and KVC on/off match: 8K all 8 rows return `ALPHA-0003`
with 0 prompt echo; 32K short-answer all 8 rows contain `ALPHA-0003` with 0
echo/repetition.  Harness guidance and details are in `docs/plans/AGENTS_AGGREGATE_MAX.md`;
keep KVC ON/K8V5, queue ON, draft6, K7-8 on np10, block table off, and use the
smallest context cap that fits actual prompts.
