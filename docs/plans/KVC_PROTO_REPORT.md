# KVC prototype: rotated asymmetric KV + KVC1 scaling + optimized sparse decode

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
Status: optimized, correctness-verified kernel; exact KVC1+FWHT+K8V5 fastest-possible
bound finalized (canonical low-latency FP16 mixed-dot GQA split-KV path in
`buildchain/kvc_proto/`). Gated llama-server integration is tracked separately in
`docs/plans/KVC_SERVER_INTEGRATION.md`; its q5_1 radix-prompt diagnostics are resolved
(aligned prefix reuse is byte-identical; the observed repeats are greedy prompt
copy loops sensitive to batch-split numerics) and do not change the standalone
exact-K8V5 bound.
Source/decode artifacts: `buildchain/kvc_proto/kvc_attn.hip`, `build.json`/`bench.json`,
`kvc_proto/README.md`, `kvc_merge/` sweeps, `kvc_final/`, `kvc_radix/`.
Background: ideas adapted from Hadrian Labs' Aether kernels (`docs/plans/HADRIAN_KERNELS_REVIEW.md`)
plus public Flash-Decoding / FlashDecoding++ / AMD Gluon/LDS/GQA material.

## 0. Fastest-possible verdict (standalone decode kernel)

- Canonical mode-3 attention (medians, rotate=0, read-only cold flush) is
  **34.65 / 51.06 / 107.16 us** at n_ids 512/2048/8192 (best observed
  30.13/46.62/104.77), **8.3-9.5x / 20.8-22.8x / 38.3-39.2x** faster than the
  legacy baseline (286.46/1060.80/4106.97 us), with 0 K/V byte mismatches.
- Roofline: unique KV traffic is `928*n` bytes, mandatory traffic `932*n+34,816`,
  FLOPs `16,384*n`; arithmetic intensity **16.4-17.5 FLOPs/byte** vs the
  40 TFLOPS / 265 GB/s ridge of **151 FLOPs/byte** (~8.6x below ridge). Hard
  streaming floor is **1.93 / 7.33 / 28.94 us**; compute floor at 40 TFLOPS is
  **0.21 / 0.84 / 3.36 us**.
- Under the same cold scatter harness a zero-arithmetic memory-only kernel
  reading exactly the same bytes measures **~13-14 / 23-30 / 56-60 us**
  (random ids) and **13.13 / 17.12 / 44.22 us** (sorted ids); the empty-launch
  floor is **11.84 / 10.81 / 11.51 us per kernel**. Attention+merge pays two
  launches (~22 us fixed).
- A 2x improvement would require **17.32 / 25.53 / 53.58 us**. These targets
  are at or below the measured launch/scatter lower bounds: random scatter at
  n=8192 is already 55.8-59.8 us without any math; at n=2048 the two-launch +
  sorted-floor bound is ~28 us; at n=512 the two-launch floor alone is ~23.6 us.
- Every tested exact variant stayed at/above the canonical point or traded
  small-size gains for large-size regressions: u1 VGPR cap
  (31.10/48.23/110.74), sorted ids (34.12/45.34/102.32), u1+sorted
  (30.53/46.97/110.23), 4x-MLP floor (no floor win), interleaved 928 B layout
  (39.91/54.14/110.65, slower), and multi-stream (8 streams aggregate scaling
  1.67x/1.85x/1.78x, sublinear). No exact K8V5-preserving variant reaches 2x.
- The remaining gap to the ideal 28.94 us streaming bound is random scatter/line
  over-fetch (1.379x at 128 B lines), Q8_0/Q5_1 decode + LDS traffic, and the
  second merge launch. The only paths to a further 2x require changing the
  memory/access contract: lower-bit KV (H5; 3-bit synthetic proxy ~2.07x fewer
  bytes but ~50x baseline MSE, not quality-validated) or non-scattered layout
  (sorted/contiguous cells; attention only ~4.5% faster due to compute/LDS).
  Server integration is gated and tracked separately in
  `docs/plans/KVC_SERVER_INTEGRATION.md`; it does not change the standalone kernel bound.
- **Final exact-K8V5 verdict:** the standalone exact KVC1+FWHT+K8V5 bound is
  closed on the tested hardware. It is supported by the completed
  canonical/sweep/u1/sorted/floor3/launch/interleave/multi-stream measurements:
  no variant reaches the 2x targets, and those targets sit at or below measured
  launch/scatter floors. The out-of-scope follow-ups below are either non-exact
  alternatives or server-integration diagnostics; none tests a KVC1+FWHT+K8V5
  exact decode variant that could exceed the bound.
  - **H8 multi-query (verified alternative win, preserves K8V5 bytes):**
    `kvc_mq` reports `max_abs_err=0` vs sequential single-query and **1.79-2.23x**
    at NQ=4 (1.42-1.54x at NQ=2) for multi-query/MTP-verify batches; it does not
    change single-token decode.
  - **H6/server layout (verified, not selected):** `kvc_serverlayout` has 0
    mismatches but is slower than canonical at n=2048/8192 (wins n=512), so it
    is the integration reference only; interleaved 928 B layout is slower at all
    sizes.
  - **H5 lower-bit KV (only route below exact 2x floor, excluded from exact
    proof):** hypothetical 3-bit 480 B/cell halves the empirical scatter floor
    (11.73/16.57/30.25 us vs 59.8 us K8V5 at n=8192), but breaks the K8V5 byte
    contract and has ~50x baseline synthetic MSE with no Qwen4 KL/NIAH/recall
    evidence. It cannot be claimed as a proven improvement preserving all memory
    improvements.
  - **Server integration (gated `GGML_KVC_ATTN=1`):** `kvc_attn_server_check`
    v2 (and its rebuilt-binary rerun `job-3846f308` after the `qwen4exp.cpp`
    patch) dispatched dense short attention (`n_ids=256 mask=1`) and compacted
    QSA-sparse long attention (`n_ids=2051 mask=0`), produced coherent off/on
    answers and exact-equal long record extraction (`Record 0003: asset tag
    ALPHA-0003`); short continuation differs after the correct first sentence
    due to arithmetic ordering.
    `kvc_radix_kvcopt_probe` confirms dispatch on the QSA-compacted radix path
    (`n_kv_max=1283`, `n_ids=1283 mask=0`) with c0/fork equal and normal COW logs.
    The fixed generic radix probe (`job-e05a2612`) also has c0/fork equal and
    normal COW logs. The apparent q5_1 radix-prompt suffix echo is resolved
    (`kvc_state_compare4.json`, `kvc_reuse_probe2.json`, `kvc_fork_probe3.json`):
    with `--kv-unified --ctx-checkpoints 0`, aligned prefix reuse produces
    byte-identical KV/recurrent/indexer state to full evaluation (0 differing
    bytes out of 81,056,048 for `q8_0/q5_1`, 83,033,648 for `q8_0/q8_0`, and
    83,635,176 for the retrieval prompt), while unaligned cuts differ in
    53,371,775 bytes due to changed prefill ubatch boundaries. The repeated text
    is a greedy copy loop of the prompt suffix/line (the same contrived prompt
    also flips among copy outputs for `q8_0/q8_0`), not q5_1 storage corruption
    or decode-kernel dispatch. Details in `docs/plans/KVC_SERVER_INTEGRATION.md` section 5.

## 1. What the kernel must preserve (memory improvements)

All of the original KVC features are unchanged in the append path and are checked
byte-for-byte by `--verify`:

- **KVC1**: per-(KV head, channel) reciprocal Q/K scaling (`k_inv` applied to K,
  `q_scale` applied to Q).
- **Orthonormal FWHT-256** rotation of K/V at append and Q/output at decode.
- **Rotated asymmetric K8V5 layout**:
  - K = ggml `Q8_0` blocks: 8 x (fp16 scale + 32 int8) = **272 B/row**.
  - V = ggml `Q5_1` blocks: 8 x (fp16 d + fp16 m + 4 B qh + 16 B nibbles) = **192 B/row**.
  - Per `(cell, KV head)` pair = **464 B** vs **1,024 B** for FP16 K/V:
    **2.207x smaller / 54.7% reduction**.
  - 64-cell radix page = 64 x 464 = **29,696 B per KV head per layer**, or
    **59,392 B for 2 KV heads**.
- Pools are `[kv_head][cell]`; append `kv_append_fused_kernel` writes exact blocks.
  `--verify` reports **0 K byte mismatches and 0 V byte mismatches** in both rotated
  and unrotated modes.

## 2. Optimized decode design

`kvc_decode_attention_gqa_f16_kernel` (mode 3) + `kvc_decode_attention_merge_kernel`:

1. **GQA-fused split-KV**: grid = `n_kv_heads * splits` = 2*32 = 64 CTAs on 16 SMs
   (4 CTAs/SM); one CTA owns `(kv_head, split)`. Its 8 warps own the 8 query heads
   in that KV head's GQA group, so every selected K/V row is loaded/decoded once and
   shared through LDS by all 8 heads (the legacy kernel repeatedly decoded the same
   row per head).
2. **Tile predecode + prefetch**: tile 8 cells; compact Q8_0/Q5_1 blocks are loaded
   into shared memory as 16-byte vectorized chunks, decoded once into half tiles
   (paired-cell Q5_1 V for PV), then consumed with `amd_mixed_dot` (`v_dot2_f32_f16`)
   using FP16 operands and FP32 accumulators. Raw loads for the next tile overlap
   decode/compute. `__expf` is used for bounded softmax exponentials.
3. **Online softmax + LSE merge**: each split keeps `(m, l, acc)`; a 16-block merge
   kernel combines split partials with the log-sum-exp identity and applies the
   optional inverse FWHT to the output.
4. **Vectorized full-tile decode** (best variant): for full 8-cell tiles, one warp
   decodes one cell pair (each lane owns 8 consecutive dims, reads 16/32-bit LDS
   slices of its Q8_0/Q5_1 block, and writes aligned 16-byte K / two 16-byte V-pair
   vectors), replacing the per-dim scalar decode loop. Partial final tiles use the
   generic scalar path.
5. **Canonical modes** kept for A/B: mode 0 legacy baseline, mode 1 warp-parallel
   single-head, mode 2 GQA float32, mode 3 GQA FP16 mixed-dot (default in the final
   canonical source). Sweeps also tested tile 8/12/16, splits 8/16/32/64, aliased
   vs non-aliased LDS buffers, pipeline reordering, skip-rescale softmax branch and
   compiler VGPR caps.

## 3. Corrected benchmark methodology

Run through the local `gpuq` scheduler with exclusive GPU access; RX 9060 XT 16 GB,
16 SMs, 4 MiB reported L2, `sharedMemPerSM=131072`, `maxThreadsPerSM=2048`.
Peak used for roofline: **265 GB/s** (locally measured copy bandwidth in `docs/plans/MODELS.md`;
Windows ROCm device props report an unusable 40.288 GB/s from bus/clock fields) and
**40 TFLOPS** (measured FP16 GEMM).

Two measurement hazards were found and corrected:

1. `hipMemsetAsync` could bypass/under-evict caches; the flush is a 64 MiB kernel.
2. Recording `hipEventRecord(ev0)` directly behind a queued flush on this Windows
   ROCm stack produced bogus ~1 us event times for short kernels. The stream is
   synchronized after the flush and before `ev0`.
3. A read-modify-write 64 MiB flush leaves ~4 MiB of dirty L2 lines whose write-back
   is charged to the next timed kernel. The final harness uses a **read-only**
   64 MiB flush (XOR accumulator written to a sink) so timed kernels see a cold,
   clean cache; RMW numbers are kept alongside for comparison.

Timing is `hipEventElapsedTime` around the kernel(s) (attention + merge), with a
flush before every timed iteration. Sweep runs: warmup 3, reps 15, median. Final
canonical run: warmup 5, reps 30, median.

## 4. Verification

`--verify` compared GPU results against independent CPU references on the same
quantized pools, for both unrotated and rotated paths (plus a `--splits 1` full-tile
run to exercise the vectorized decode path; the standard verify uses splits 32):

| path | K byte mismatches | V byte mismatches | attention max abs err | result |
|---|---:|---:|---:|---|
| legacy/f32 GQA (unrotated) | 0 | 0 | 4.47e-08 | ok |
| legacy/f32 GQA (rotated) | 0 | 0 | 3.73e-08 | ok |
| FP16 mixed-dot (unrotated) | 0 | 0 | 4.14e-05 | ok |
| FP16 mixed-dot (rotated) | 0 | 0 | 3.89e-05 | ok |
| vector-decode FP16 (unrotated/rotated, splits 1 and 32) | 0 | 0 | <=4.76e-05 | ok |

Append packing (KVC1 + FWHT + Q8_0/Q5_1) is **byte-for-byte identical** to the CPU
reference. Attention differences are only FP32 summation/FP16 operand ordering.

## 5. Results (median us; rotate=0 unless noted; n_ids 512 / 2048 / 8192)

Full corrected sweep data are in `buildchain/*/corr_*.json` and
`buildchain/kvc_merge/analyze_all.py`; `report_addendum_draft.md` has the detailed
compatibility tables.

| variant | flush | n=512 | n=2048 | n=8192 |
|---|---|---:|---:|---:|
| legacy baseline (mode 0) | RMW | 275-286 | 1017-1061 | 3946-4107 |
| warp-parallel single-head (mode 1) | RMW | 175-183 | 619-644 | 2378-2470 |
| GQA f32 tile16 s16 (mode 2) | RMW | 35.46 | 76.75 | 201.62 |
| GQA f32 tile8 s32 (mode 2) | RMW | 49.08 | 75.03 | 163.39 |
| GQA FP16 tile16 s32 (mode 3) | RMW | 45.74 | 66.53 | 131.15 |
| GQA FP16 tile8 non-alias s32 | RMW | 32.45 | 51.36 | 117.85 |
| GQA FP16 tile8 alias s32 | RMW | 45.87 | 64.09 | 130.20 |
| GQA FP16 tile8 s64 | RMW | 59.16 | 75.83 | 128.99 |
| FP16 tile8 non-alias + read-only flush | RO | 30.65 | 58.66 | 108.54 |
| **FP16 tile8 + vector decode + RO flush** (canonical reps30) | RO | 34.65 | 51.06 | 107.16 |
| best observed run of same kernel (reps15, `kvc_vdec8n`) | RO | 30.13 | 46.62 | 104.77 |
| u1 variant (72 VGPR, 0 spills; verify 0 mismatches) | RO | 31.10 | 48.23 | 110.74 |
| sorted ids diagnostic (ascending cells; locality test) | RO | 34.12 | 45.34 | 102.32 |
| u1 + sorted ids | RO | 30.53 | 46.97 | 110.23 |
| memory-only floor (improved persistent kernel) | RO | 14.30 | 30.13 | 59.81 |
| memory-only floor (older floor kernel) | RO | 13.02 | 22.53 | 55.81 |
| memory-only floor (sorted ids; locality upper bound) | RO | 13.13 | 17.12 | 44.22 |
| memory-only floor3 (4x-independent-load MLP) | RO | 14.01 | 23.59 | 65.13 |
| empty-launch / event probe | RO | 11.84 | 10.81 | 11.51 |
| interleaved `[cell][kv_head][K272][V192]` layout | RO | 39.91 | 54.14 | 110.65 |
| llama.cpp server layout (separate K/V, `[cell][kv_head]`) | RO | 30.44 | 58.35 | 118.73 |

The interleaved layout (`kvc_interleave`, gpuq `job-a67ecc7b`) passes verify with
0 K/V byte mismatches and FP16 attention error <= 4.14e-5, but is slower than
canonical at all three sizes (39.9/54.1/110.7 us rot0) and its append is
109.9/126.5 us unrotated/rotated vs canonical 106.8/118.1 us. It is not selected.

Multi-stream scaling (`kvc_multistream`, gpuq `job-6018e419`, streams 1/2/4/6/8,
separate output/scratch buffers, wall = max per-stream HIP-event elapsed) shows
sublinear aggregate scaling, not linear N-stream scaling:

| n_ids | single (run median) | 4 streams wall / aggregate scale | 6 streams | 8 streams |
|---:|---:|---:|---:|---:|
| 512 | 34.4 us (rot0) | 105.7 us / 1.30x | 127.0 us / 1.63x | 165.3 us / 1.67x |
| 2048 | 58.5 us (rot0) | 176.3 us / 1.33x | 204.8 us / 1.71x | 252.7 us / 1.85x |
| 8192 | 109.6 us (rot0) | 358.2 us / 1.22x | 378.4 us / 1.74x | 493.6 us / 1.78x |

(`aggregate scale = N * single_wall / N_stream_wall`; rotated run gives 1.55-2.32x
at 8 streams, within run noise. The raw `speedup_vs_single` field in the JSON is
single_wall/N_stream_wall, not aggregate scaling.) Aggregate attention capacity
at 8 streams is ~48k/32k/16k token-layers/s at n=512/2048/8192, still far above
what an end-to-end 200-token/s model needs even with ~10 attention layers; this
confirms multi-stream end-to-end is not attention-kernel-bound at short/medium
context.

The server-layout kernel (`kvc_serverlayout`, gpuq `job-4d61bfce`, exact
llama.cpp 544 B K / 384 B V cells) verifies 0 K/V byte mismatches and FP16
error <=4.14e-5; it wins at n=512 (30.44 us) but is slower at n=2048/8192
(58.35/118.73 us) than the canonical pooled layout, so it is an integration
reference rather than a replacement canonical layout.

The H5 lower-bit floor probe (`kvc_h5floor`, gpuq `job-88c793ec`) reads a
hypothetical 3-bit 480 B/cell layout (30 uint4 chunks/cell) with the same
cold random scatter; its memory-only floor is **11.73 / 16.57 / 30.25 us**
(actual unique bytes `480*n`, so ignore the JSON's `unique_gbps` which still
uses 928*n). This confirms that halving the row bytes roughly halves the
scatter floor (30.25 vs 59.8 us at n=8192) and is the only tested route whose
floor is below the exact-K8V5 2x target; however it requires changing the K8V5
byte format, and the synthetic proxy gives 3-bit ~50x baseline MSE with no
Qwen4 quality/recall validation.

The H8 multi-query kernel (`kvc_mq`, gpuq `job-34c6e19c`, NQ=2/4 queries
sharing one decoded K/V tile) verifies with 0 byte mismatches and **0.0
max_abs_err vs NQ separate single-query launches**. Against sequential
single-query launches it measures: NQ=2 1.42-1.54x; NQ=4 **1.79-2.23x**
(n=512 1.92/2.23x, n=2048 2.06/1.88x, n=8192 1.84/1.79x rot0/rot1). This
is a real ~2x gain for multi-query/MTP-verify batches, while single-token
decode and K8V5 bytes are unchanged. Clang reports 97 (NQ=1), 110 (NQ=2),
138 (NQ=4) VGPR with 0 spills.

Diagnostic runs `kvc_vdec8nu1`, `kvc_sorted`, `kvc_floor3`, `kvc_launch` and
`kvc_vdec8nu1_sorted` completed in gpuq jobs `job-1e51648c`, `job-bfb8f9dc`,
`job-f1a5c7b0`, `job-4d1e09fe`, `job-a57a2309` (logs under
`C:\Users\Clancy\AppData\Local\gpu-scheduler\logs\`; JSON under each variant
directory). Their sources all use the same read-only XOR flush kernel; some
diagnostic JSONs carry a stale template string `"read-modify-write"` in the
`methodology.flush_method` field despite executing the RO kernel (`kvc_proto/bench.json`
and `kvc_sorted` report the string correctly). `u1` reduces VGPRs from 97 to 72
with 0 spills and passes `--verify` at splits 1/32 with 0 K/V byte mismatches and
FP16 attention error <= 4.76e-5, but only changes the n=512/2048 medians by
~5-8% and is slightly slower at n=8192; no variant reaches 2x.

Rotated path of the canonical reps30 run: 32.08 / 54.24 / 108.19 us (best
observed run 31.12 / 47.89 / 106.17; essentially equal to unrotated, FWHT cost
negligible). Best-vs-legacy medians: **8.3-9.5x / 20.8-22.8x / 38.3-39.2x** faster
at n=512/2048/8192 (range: canonical reps30 vs best observed reps15 run).

The append kernel on 4096 tokens x 2 KV heads (20.58 MB read+write) runs rotated in
~113 us = **~182 GB/s (68.7% of 265 GB/s)**, with byte-exact K8V5 output.

Why the vector-decode/RO-flush result is the selected point: across the full sweep
(f32 vs f16, tile 8/12/16, splits 8/16/32/64, aliased vs separate LDS, pipeline
reordering, skip-rescale, vectorized decode, VGPR caps) the best n=8192 medians
plateau at ~105-130 us. Larger tiles/splits and aliased buffers either reduce
occupancy or lose scheduler freedom (alias version is consistently ~10-25% slower);
RMW flush includes the dirty-L2 write-back artifact; read-only flush removes it.

## 6. Roofline / optimality argument

For `n_ids` selected cells with Qwen4 geometry (`n_head=16`, `n_kv_heads=2`,
`head_dim=256`, GQA group 8):

```
unique KV bytes  = n * 2 * (272 + 192) = 928*n bytes
mandatory bytes  = 928*n + 4*n (ids) + 16384 (Q) + 2048 (q_scale) + 16384 (out)
                 = 932*n + 34,816 bytes
attention FLOPs  = 2*16*256*n (QK) + 2*16*256*n (PV) = 16,384*n
```

Hardware ridge point = 40e12 / 265e9 = **151 FLOPs/byte**. Attention arithmetic
intensity is `16384*n/(932*n+34816)` = **16.4 / 17.3 / 17.5 FLOPs/byte** at
n=512/2048/8192, ~8.6x below the ridge: the kernel is strictly memory-bound, not
TFLOP-bound.

| n_ids | unique KV B | mandatory B | memory floor @265GB/s | compute floor @40TF |
|---:|---:|---:|---:|---:|
| 512 | 475,136 | 512,000 | 1.932 us | 0.210 us |
| 2048 | 1,900,544 | 1,943,552 | 7.334 us | 0.839 us |
| 8192 | 7,602,176 | 7,669,760 | 28.943 us | 3.355 us |

The hard streaming floor at n=8192 (28.94 us) is not reachable by this access
pattern: selected cells are random rows in a 60 MB pool, so each 272 B K row spans
5x64 B lines and each 192 B V row spans 3x64 B lines (~10% over-fetch), rows hit
random DRAM pages, and every layer must cold-miss after the flush. A zero-arithmetic
memory-only kernel reading exactly the same unique K/V bytes with the same cold
flush measures **14.30 / 30.13 / 59.81 us** at n=512/2048/8192 (improved
persistent floor kernel, read-only flush; older floor kernel 13.02/22.53/55.81).
The canonical attention kernel is **2.42x / 1.69x / 1.79x** of that empirical
floor (best observed run 2.11x / 1.55x / 1.75x); at n=2048/8192 it is well
under 2x, and at n=512 the attention path also pays a second merge-kernel launch
that the one-kernel floor does not. A hypothetical 2x faster exact kernel
(<=53.6 us at n=8192) is below the measured random-access memory-only floor
(59.8 us) and, even with locality-ideal sorted ids, the one-kernel floor is
44.2 us; adding the mandatory merge launch (~11 us) leaves ~55 us before any
decode/compute work. Variant sweeps found no second design with a further 2x
gain; the remaining gap to the ideal 265 GB/s streaming bound (28.94 us at
n=8192) is scattered-row access efficiency and fixed kernel/merge overhead, not
unexamined arithmetic or memory traffic.

`buildchain/kvc_merge/lower_bound_model.py` quantifies the current physical model:
64 B cache lines fetch 320 B (K) + 192 B (V) = 512 B / 464 B useful
(**1.103x**); 128 B lines fetch 384 + 256 = 640 B (**1.379x**). Linear fits:
floor `t = 14.63 us + 5.61 ns/id`, attention `t = 30.77 us + 9.35 ns/id`
(marginal ratio 1.67x; fixed intercept delta 16.14 us).

The completed diagnostics resolve the remaining attribution:

- **Empty-launch probe**: a single empty kernel with the same grid/event
  discipline measures **11.84 / 10.81 / 11.51 us** at n=512/2048/8192
  (`kvc_launch/launch.json`). That is the fixed launch + event/stream-drain
  floor for one kernel. The attention path launches **two** kernels (decode +
  merge), so its fixed floor is ~22 us before data work; the n=512 median of
  30-35 us is mostly launch + merge overhead. The 2x target at n=512 is
  17.32 us, below even a single-launch floor plus any data work.
- **Sorted-id locality test**: sorting the selected cells drops the memory-only
  floor from 59.81 us to **44.22 us** at n=8192 (17.12 us vs 30.13 us at
  n=2048), proving that random scatter/DRAM-page locality costs ~1.35x at
  n=8192. Attention itself only improves 107.16 -> 102.32 us at n=8192
  (45.34 vs 51.06 us at n=2048), because decode/unpack/LDS/merge work dominates
  at that point. `u1 + sorted` is 110.23 us at n=8192, so the VGPR reduction
  and locality do not combine into a large win.
- **4x-MLP floor3**: four independent loads per thread does not beat the
  persistent floor at n=8192 (65.13 us vs 59.81 us; 23.59 us at n=2048 is
  within run-to-run noise), so the memory path is already MLP/bandwidth-limited
  rather than loop-issue-limited.
- **u1 VGPR cap**: 72 VGPR / 0 spills is correctness-clean and helps n=512/2048
  by ~5-8% (31.10 / 48.23 us) but is slower at n=8192 (110.74 us). The
  canonical vector-decode kernel remains the selected point.

Consequence for the fastest-possible claim: a 2x speedup over the canonical
median would require **17.32 / 25.53 / 53.58 us** at n=512/2048/8192. The
empty-launch floor alone is ~11 us per kernel (attention+merge = two kernels),
the random-access memory-only floor is 14-30 / 24-30 / 60 us across runs, and
even the locality-ideal sorted memory-only floor is 13/17/44 us.

| n_ids | 2x target | empty launch (1 kernel) | random scatter floor | sorted floor | sorted floor + merge launch (~11 us) | canonical attention |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 17.32 us | 11.84 us | 13.1-14.3 us | 13.13 us | ~24 us | 34.65 us |
| 2048 | 25.53 us | 10.81 us | 22.5-30.1 us | 17.12 us | ~28 us | 51.06 us |
| 8192 | 53.58 us | 11.51 us | 55.8-59.8 us | 44.22 us | ~55 us | 107.16 us |

At n=8192 the 2x target is already below the measured random-access memory-only
path and at the sorted-floor-plus-merge lower bound before any decode/compute
work. At n=2048 it is at/below the random floor and only ~8 us above the
sorted-plus-merge+two-launch floor. At n=512 it is below the two-kernel
launch floor (~23.6 us) and only ~4 us above the single-kernel sorted floor.
After subtracting the ~11 us launch floor, the canonical attention
data/compute time is ~19/40/96 us versus a hard streaming data floor of
1.9/7.3/28.9 us and a compute floor of 0.2/0.8/3.4 us. The gap is dominated by scattered-row access efficiency,
Q8_0/Q5_1 decode/unpack, LDS traffic and the second merge launch, not by
unexamined TFLOPs or avoidable DRAM traffic. The variant sweep (tile sizes,
splits, layouts, pipelines, VGPR caps, vector decode, sorted locality, 4x MLP)
found no second design approaching 2x; H5/H6-style byte reduction or a fused
merge could move individual components but would change the layout/quality
contract or cannot close a 1.7-2x gap while preserving KVC1 + FWHT + K8V5
byte-exactness.

`buildchain/kvc_merge/diagnostics_summary.py` reproduces the diagnostic table
from the JSON artifacts.

## 7. Radix/COW adaptation (verified)

The design/integration map is in `docs/plans/KVC_RADIX_ADAPTATION.md` and the
standalone probe in `buildchain/kvc_radix/`. Verified result (gpuq job `job-91d8297a`,
raw output `kvc_radix/probe_results.jsonl`):

- 64-cell pages matching `llama_kv_cache::bt_page` and radix 64-token hash blocks.
- 10 logical pages -> 6 physical pages before COW -> 7 after one COW break.
- 59,392 B per logical page (2 KV heads, one layer) -> 4 pages (237,568 B) saved
  per layer before COW, 3 pages (178,176 B) after COW; 9,502,720 B / 7,127,040 B
  saved over 40 layers for the two-branch probe.
- Both rotated and unrotated probes: branch outputs before/after COW match CPU
  reference, shared page unchanged, COW copy byte-unchanged, new appended token
  bytes match `ref_append_row`; **failures = 0**.
- Mapped-id/COW benchmark (320 ids, 30 synchronized iterations): decode with
  pre-mapped physical ids 21.23 us; GPU logical->physical gather alone 2.39 us;
  gather+decode 22.21 us (+0.99 us / +4.65%); one 59,392 B COW page copy
  7.27 us; four-page branch clone 12.66 us.

The existing server radix work remains independently measured (see
`docs/plans/RADIX_PREFIX_CACHE.md`, `docs/plans/RADIX_CONTEXT_PLAN.md`): ~4-9x branch/fork wall-time wins
and 2.9-4.0x parked/archive wins; block-table/live-eviction near parity and opt-in.
This prototype is the page/COW template, not yet the integrated server backend.

`q8_0/q5_1` native vector probe (`kvc_q51_probe.json`, gpuq `job-1db7f0ee`):
compiling `q8_0-q5_1` in `GGML_CUDA_FA_QUANTS` makes c0/fork deterministic
(**equal** in bt0 and bt1 COW arms, COW page logs normal). The suffix echo seen
on that contrived prompt is a greedy prompt-copy loop rather than q5_1
corruption: aligned prefix reuse with `--kv-unified --ctx-checkpoints 0` produces
byte-identical slot state to full evaluation (0 diffs; 81,056,048 bytes for
`q8_0/q5_1`, 83,033,648 for `q8_0/q8_0`, 83,635,176 for a 1450-token retrieval
prompt), while an unaligned prefix cut changes 53,371,775 bytes because the
prefill ubatch split changes (212-token final ubatch vs 200+12). Rebuilt-binary
reuse probe2b (`kvc_reuse_probe2b.json`, job-881923af) confirms aligned output
parity: retrieval prompt answers `ALPHA-0003` in all modes and aligned == normal
for both `q8_0/q5_1` and `q8_0/q8_0`; contrived beta/alpha `q8_0/q5_1` aligned
outputs equal normal, while unaligned cuts can flip wording/copy attractor. The
same contrived prompt also flips among copy outputs for `q8_0/q8_0`, and
partial-fork c1 yields another copied prompt sentence (`The beta reviewer...`).
Earlier "quality sensitivity" wording is superseded: no q5_1 KV storage/read
defect was found, and raw `/completion` copy loops on this prompt must not be
used as a quality gate. Note also that `--ctx-checkpoints` defaults to 32, so
tests must pass `--ctx-checkpoints 0` (not merely omit flags) to get single-batch
prompts. The previous-kernel/old-bundle A/B (`kvc_prev_kernel_check.json`,
`job-0859ba0f`) confirms the copy/suffix echo existed before the new KVC kernel:
old `build-hip-radix-bundle` with `q8_0/q5_1` (beta prompt) and with `q8_0/q8_0`
(alpha prompt) both emitted the exact suffix echo, while `new_generic` /
`new_kvc` emitted prompt-line copies on the contrived prompts; all five configs
answered `ALPHA-0003` on the retrieval prompt with no suffix echo.

Integration finding (`docs/plans/KVC_RADIX_ADAPTATION.md` section 8): the server's existing
`-fa on -ctk q8_0 -ctv q5_1` path already stores exactly the compact KVC row
bytes (544 B K + 384 B V per cell for 2 KV heads; 59,392 B per 64-cell page per
layer), already applies Hadamard rotation for quantized KV, and the existing
block table's `bt_page_chunks()` copies those packed bytes for COW/share/live
eviction. The prototype then adds measured mapped-id indirection/COW-page
benchmarks in `kvc_radix --radix-probe` and the server validation probe
`tools/_kvc_radix_server_probe.py`; what remains for full parity is KVC1
per-channel scaling, optional fast decode-kernel port and quality testing.

## 8. Caveats / limitations

- Standalone kernel proof uses flat `[kv_head][cell]` pools and covers only the
  sparse decode attention call (no page table/host-far split/RoPE/RMSNorm/
  indexer top-k/MTP). Gated server integration now exists separately in
  `llama.cpp-kvc` / `build-hip-kvc-opt`, using the verified llama.cpp
  `[cell][kv_head]` layout (`kvc_serverlayout`); full production parity
  (including KVC1 per-channel sidecar and controlled decode benchmarks) is not
  claimed here. The isolated `llama.cpp-kvc` tree also includes the latent QSA
  non-fused `local_idxs`/`can_reuse` fix and rebuilt binaries; the experimental
  `QSA_WARMUP_D` knob still uses a process-global prompt-end variable and is
  documented as unsafe for concurrent slots/contexts (default off).
- Quality (NIAH/recall/KL) was not measured here; KVC1+rotation is functionally
  verified byte-exact/attention-parity only. Rotation is nearly free in the
  tested kernels.
- End-to-end impact is context-dependent: at ~7K decode attention is ~2.2% of
  decode GPU time (dense `MUL_MAT` ~65%, MoE ~20%), so even an infinite speedup
  of the decode attention kernel is bounded to ~2% total there; at 99K with
  QSA+f16 KV, attention is ~4.6 of 21.8 ms/token (~21%), so the kernel can have
  a much larger effect. Server integration timing (10.1K long prompt
  54.9->58.1 tok/s) is a single-run indication, not a controlled benchmark.
- Peak bandwidth uses the measured 265 GB/s copy figure; 320 GB/s marketing spec
  would lower absolute floors 19% but does not change the memory-bound conclusion.
- Single card/seed; medians over repeated cold runs; Windows ROCm event timing
  needs the stream sync described above.

## 8.1 Bounding the H1-H9 alternatives (outside the exact K8V5 kernel)

The tested kernel variant sweep closes the exact K8V5 single-token decode
bound; the remaining surveyed hypotheses are bounded here so they are not
mistaken for untested 2x exact-kernel candidates:

| Hypothesis | What it changes | Bound / disposition |
|---|---|---|
| **H1 Kascade-QSA** cross-layer top-k reuse | QSA indexer/top-k overhead | Even deleting the entire ~4.6 ms/token QSA overhead at 99K from the measured 21.8 ms/token leaves ~17.2 ms -> at most **1.27x total**, not 2x. Recall risk remains; no 2x decode route. |
| **H2 FlexiRadix-KVC** head-stability hierarchical compact KV | Radix/page memory sharing | Memory/radix lever, not per-token decode latency; K8V5 already cuts KV to 464 B/head (2.207x). No 2x decode-kernel implication. |
| **H3 CalloRadix** speculative drafting during edits | Prefill/re-prefill after edits | Proxy shows large re-prefill exposure (251,714 tokens / 692 s over ls1 calls), but this is prompt-processing/agent work, not autoregressive decode speed. |
| **H4 SpecuCache-MTP** outcome-keyed draft cache | MTP draft/acceptance throughput | Text-level proxy shows ~49-50% exact continuation coverage (key 2-4), but it is not a kernel speedup and needs exact-verification server integration; it does not alter the K8V5 decode kernel bound. |
| **H5 TurboQuant/Kitty 2.5-4 bit KV** | KV bytes / format | Only tested route whose floor falls below the exact 2x target (3-bit 480 B/cell: 11.73/16.57/30.25 us). Breaks K8V5 byte contract; synthetic ~50x baseline MSE; no Qwen4 KL/NIAH/recall evidence. Excluded from exact proof. |
| **H6 fused KVC/FlashMLA pipeline + interleaved pages** | Second merge launch / page order | Interleaved layout verified but slower at all sizes. Fusing the merge can at most remove one ~11 us launch: bounded to ~34.65->23.6 us (1.47x), 51.06->40 us (1.28x), 107.16->96 us (1.12x), still above 2x targets. 128-cell pages are radix I/O, not decode kernel speed. |
| **H7 MoE fusion / expert schedule** | Expert matmuls | Measured expert share at 99K is ~1.4 ms of 58.7 ms/token (**2.4%**); even zero-cost experts give at most ~1.02x total decode. Closed by measurement. |
| **H8 MTP-verify multi-query KVC** | Multi-token verification attention | Implemented and verified: **1.79-2.23x at NQ=4** (1.42-1.54x at NQ=2), `max_abs_err=0`, K8V5 bytes preserved. Does not change single-token decode. |
| **H9 adaptive top-k / local window / 128-cell pages** | Selected rows / radix pages | Existing 99K logs: top_k 512/1024/1536/2048 gives ~48.45/48.02/45.99/46.21 tok/s, ~5% decode change, not 2x; 128-cell pages affect radix I/O, not decode kernel. |

None of the unresolved items is a KVC1+FWHT+K8V5 exact single-token decode
variant that could reach the 2x targets (17.32/25.53/53.58 us). H5 is the only
alternative with a non-exact floor below those targets and is explicitly
excluded pending model-quality validation and a format change; H8 is already
implemented as a verified multi-query alternative win.

## 9. Reproduction

```powershell
# CPU-only build (does not touch llama.cpp build dirs)
cd Z:\ivy-harness\research\bench\whack-arch\buildchain\kvc_final
cmd /c build_kvc_proto.bat

# GPU jobs only via gpuq
& "Z:\gpu-schedule\bin\gpuq.cmd" run --name kvc-final --timeout 900 -- ^
  ".\build\kvc_attn.exe" --verify --bench --mem-floor --mode 3 --splits 32 ^
  --tokens 4096 --reps 30 --warmup 5 --n-ids 512,2048,8192 --out ".\bench.json"

# Radix probe
& "Z:\gpu-schedule\bin\gpuq.cmd" run --name kvc-radix --timeout 300 -- ^
  "..\kvc_radix\build\kvc_attn.exe" --radix-probe
```

Key artifacts: `kvc_final/bench.json`, `kvc_merge/analyze_all.py`,
`kvc_merge/diagnostics_summary.py`, `kvc_merge/lower_bound_model.py`, corrected
`corr_*.json` sweeps, `kvc_vdec8nu1/`, `kvc_sorted/`, `kvc_floor3/`,
`kvc_launch/`, `kvc_vdec8nu1_sorted/`, `kvc_interleave/bench.json` (verified,
slower, rejected), `kvc_multistream/multistream.json` (aggregate scaling
measured), `kvc_mq/mq.json` (H8 1.8-2.2x multi-query), `kvc_serverlayout/bench.json`
(0 mismatches, slower), `kvc_floor*/floor.json`,
`kvc_radix/probe_results.jsonl`, `docs/plans/KVC_RADIX_ADAPTATION.md`,
`docs/plans/RADIX_PREFIX_CACHE.md`, `docs/plans/RADIX_CONTEXT_PLAN.md`.

Diagnostics reproduction (all gpuq-only):

```powershell
python buildchain\kvc_merge\diagnostics_summary.py
# u1 / sorted / floor3 / launch / u1+sorted: see each directory's run*.bat
# interleave and multi-stream (completed jobs job-a67ecc7b / job-6018e419):
#   python kvc_merge\multistream_summary.py
#   kvc_interleave/bench.json and kvc_multistream/multistream.json
# server/advanced diagnostics:
#   kvc_mq/mq.json (H8 multi-query), kvc_serverlayout/bench.json,
#   kvc_h5floor/floor.json (H5 480 B/cell floor probe),
#   kvc_attn_server_check.json/.log, kvc_radix_kvcopt_probe.json,
#   tools\_kvc_attn_server_check.py (gated GGML_KVC_ATTN=1),
#   tools\run_kvc_q51_fixed_probe.bat, tools\_kvc_q51_prompt_compare.py
```
