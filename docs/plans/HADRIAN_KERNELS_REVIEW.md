# Hadrian Labs Aether kernel review

> **Status:** historical external research review, not onboarding or current
> operating rules. Start with `docs/ONBOARDING.md`, `AGENTS.md`, and
> `docs/CODE_QUALITY.md`. Any harness/code change follows those standards
> (generic-only core, compatibility preservation, regression tests, no new
> broad exception handlers, green CPU/purity/ratchet/task-lint gates; `gpuq`
> for live GPU/model runs).

Date: 2026-12-22
Repo: https://github.com/hadrian-labs/aether (MIT; C++/CUDA, Blackwell `sm_120`/`sm_121` only)
Source files inspected directly from `main` (raw.githubusercontent.com) on 2026-12-22:
`docs/kernel-benchmarks.md`, `docs/flags.md`, `src/program/kernel_bench.cpp`,
`include/aether/kernels/{pdl.hpp,packed_byte.hpp,kv_fp4.cuh,kv_k8v5.cuh,expert_tma.cuh?}`,
`include/aether/prefill/{moe_fp4.hpp,moe_mxfp8.hpp}`, `src/kernels/cuda/{moe_tile.cu,expert_tile.cuh,gqa_attn.cu}`,
`src/prefill/mmq/mmq.cuh`, `src/models/qwen4exp/kernels/{qsa.cu,qsa_select.cu,qsa_topk_part.cu,qsa_prompt_union.cu,qsa_prompt_attn_body.inc,qsa_dec_fused_body.inc,qsa_dec_attn_body.inc,fwht256.cuh,kv_cal.cu,ple.cu,ngram.cpp,native_router.cu,native_qsa.cu,native_qsa_indexer.cu}`,
`src/ngram/ple_reader.cpp`, `include/aether/ngram/ple_reader.hpp`, `include/aether/core/{elastic_kv.hpp,mapped_table.hpp,expert_tier.hpp,conversation_prefault.hpp}`.

(Note: `include/aether/kernels/expert_tma.cuh` does not exist at that path; the decode TMA kernels live under `src/kernels/cuda/expert_tma.cuh` and `expert_tile.cuh`.)

## Executive summary

Hadrian's kernel work is not one trick; it is a coherent Blackwell MoE/attention engine with several genuinely notable techniques:

1. **Mixed-precision per-expert MoE (NVFP4 + MXFP8) with per-expert plans and split-rate kernels.**
2. **Fused Block-16 / 256 Walsh-Hadamard transforms in registers** with negligible overhead.
3. **Graph-capturable, PDL-chained, shape-specialized kernels** with persistent grids and exact, bit-invariant parity rules.
4. **A deep QSA sparse-attention kernel family**: exact top-k/radix/cluster selection, block-union prompt attention, split-D fallback, fused KV/Q post-processing, and multiple KV cache formats.
5. **Rotated / asymmetric KV quantization (`KVC1`, `K8V5`, `NVFP4`, `Q4_0`) with per-head Q/K channel scaling.**
6. **An explicit fix for the PLE/Engram page-fault bottleneck**: batched mapped-row prefetch, a direct-SSD worker reader with page dedup/cache/keepalive, and `--ple-io direct|ram`.
7. **Rigorous kernel engineering**: bit-exact CPU parity tests, controlled FP rounding/no-FTZ functions, graph-safe device state, kernel warm-up, register/spill gates, and compiler-bug workarounds.

Most CUDA code is **not directly portable to our RX 9060 XT / ROCm**, but several ideas map directly onto our measured bottlenecks, especially **PLE page faults**, **long-context KV cost**, and **kernel verification methodology**.

---

## 1. MoE decode and prefill kernels

### 1.1 Mixed per-expert NVFP4 + MXFP8

Files: `src/kernels/cuda/{moe_tile.cu,expert_tile.cuh}`, `include/aether/prefill/{moe_fp4.hpp,moe_mxfp8.hpp}`, `src/prefill/{moe_fp4.cu,moe_mxfp8.cu,moe_mmq.cu}`.

- Each expert has its own format and blob offsets (`NativeExpertLayout`: per-expert `gu/up/d` types, offsets, sizes; expert tier supports multi-class slots sized to per-expert blobs). A model can keep sensitive experts in 8-bit MXFP8 and the rest in 4-bit NVFP4.
- `split_tile_plan_kernel` is a **256-thread warp-parallel prefix-sum + scatter** that splits a layer's mixed-expert tile plan into FP4 and MXFP8 sub-plans. The author's note reports it cut `split_tile_plan` from 17.9–40.9 us standalone to **2.69–2.89 us** inside a graph.
- Decode uses Blackwell TMA weight streaming with data-dependent tile shapes: different `TmaCfg`/`Cfg` specializations for narrow (few pairs), mid, and wide batches (`GateUpSmall/Mid`, `Down`, `MxNarrow/MxSmall/MxMid/MxWide`), selected by `pairs` at launch.
- Persistent grids: grid size is clamped to `SMs × occupancy` (`grid_of` computes resident blocks once per kernel/device).
- All kernels call PDL (`pdl_wait()` / `pdl_launch_dependents()`) so dependent kernels can launch early during the previous kernel's tail; `PdlScope`/`launch_pdl` only enable programmatic serialization when CUDA ≥12.3 and compute capability ≥9.0.

### 1.2 Prefill W4A4 / W8A8 block-scaled tensor-core pipelines

- `prefill/moe_fp4.hpp`: NVFP4 experts multiply against **FP4 activations** with a UE4M3 scale per 16 values plus one FP32 scale per token.
  - Token activation planes are quantized once per token (`quantize_tokens`) into a 64-token-tile, bank-swizzled layout; per-expert rows are grouped and padded to whole tiles.
  - A `two` mode represents each row as **two FP4 terms** under one token scale (~8 bits effective) for accuracy.
  - Intermediate `H` uses BF16 with a single-pass BF16→FP4 quantization (instead of FP32 traffic).
  - Fused tail-scaled SwiGLU (`silu(g*s_gate) * (u*s_up) * s_down`), optional softcaps/GELU/`swiglu_limit`.
  - Flat batch path carries up to **128 expert blob pointers in kernel params** (1 KB), eliminating host syncs and per-group rebase/plan; uses packed `blk_off` with no wasted empty blocks; `run_batch` does gate/up + SwiGLU + BF16 H + quantize + down on GPU.
- `prefill/moe_mxfp8.hpp`: native MXFP8 block-scaled MMA (`mma.sync...kind::mxf8f6f4.block_scale`), 128-row GEMM blocks, E4M3 codes + UE8M0 per-32 scales; `quantize_range` lets the **device** provide first/end row bounds (no host sync); `write_table` copies blob pointers in a one-block kernel launch instead of an H2D copy that would queue behind the copy engine.
- `src/prefill/mmq/mmq.cuh`: fork of llama.cpp MMQ (commit `3cf03257...`) with stream-k work partitioning, per-expert pointers/`ids_dst` for MoE, multiple shared-memory tile layouts (`D4`/`DS4`/`D2S6` scales), format specializations (Q2_K–Q6_K, IQ1_M/IQ2/IQ3/IQ4, MXFP4, NVFP4).
- Measured (docs/kernel-benchmarks.md): NVFP4 decode at `T=12` achieves **409.97 GB/s, 91.5%** of GDDR7 peak (410.5 GB/s / 91.6% for MXFP8); prefill at `T=4096` reaches **108.83 TFLOP/s** NVFP4, and Mixed v8 (80/20) gives **87.21 TFLOP/s** (+48.7% over full MXFP8) while keeping 8-bit precision on sensitive experts.
- Note from their own numbers: mixed v8 decode has overhead at low batch (`T=1`: 34.1% peak vs 57.6% NVFP4) due to sub-plan splitting; the graph+PDL chain recovers to 85.5% at `T=12`.

### 1.3 Deterministic tile invariance

`expert_tile.cuh` documents and enforces that an entry's output bits do **not** depend on tile shape, neighbouring entries, or call size: four FP32 MMA chains over K are summed as `(c0+c1)+(c2+c3)` then multiplied by the FP32 expert scale; K order is fixed by quad/lane layout. This is why their tile-config autotuning can change shape without changing answers — a very good property for our kernel work.

---

## 2. Fused Walsh-Hadamard transforms

Files: `src/models/qwen4exp/kernels/fwht256.cuh`, `qsa_dec_fused_body.inc`, `src/kernels/cuda/moe_tile.cu`, `kv_fp4.cuh`.

- **Block-16 Hadamard (`H_16 / 4`)**: `fwht16_regs` applies 16-point butterflies in registers; `moe_tile.cu` has `rows_had16_kernel` (input rows before NVFP4 gate/up) and `h_pair_had16_kernel` (f16 pair-layout `H` before down), and `prefill/moe_fp4.cu` supports `had16` on quantization. `docs/kernel-benchmarks.md` reports **<0.9% prefill overhead** (e.g. +0.74% at T=2048, +0.80% at T=4096), **+0.5–1.1 us decode overhead**, zero extra global-memory round trips, and **fewer registers** (76 vs 79 for gate_up TMA; 66 vs 68 for down TMA; zero spills).
- **FWHT-256 (`fwht256_regs`)**: one warp per row, 8 values/lane in registers; 5 low index bits via warp `shfl_xor`, 3 high bits via register butterflies; scale `1/16` = orthonormal and self-inverse. Used both in the rotation kernel and fused into prompt attention's prologue (rotate q) and epilogue (un-rotate output).
- `qsa_dec_fused_body.inc` has a fused row FWHT that also handles q/K rotation as part of the single decode post kernel (with exact `__fadd_rn`/`__fsub_rn`).

Applicability to us: Blackwell NVFP4 kernels don't run on RX 9060 XT, but the **register/warp FWHT-256 math and its fusion points** (activation quantize, q prologue, attention output epilogue, KV append) are vendor-neutral and could be implemented in HIP if we use rotated low-bit quantization/attention.

---

## 3. QSA sparse attention kernel family (Qwen4)

This is the deepest part of the repo: `src/models/qwen4exp/kernels/qsa*.{cu,inc}`, `include/aether/models/qwen4exp/kernels/qsa*.hpp`.

### 3.1 Exact indexer selection

- `qsa.cu` (phase 1): **binary-lifting threshold search** for the width-th largest block score (32 monotone passes) with no sort and no scratch; emits selected IDs in one ascending walk, giving the exact same set as sorting by `(score desc, index asc)` with numpy tie semantics. Uses an order-preserving float→uint key (`+0.0` maps `-0.0`; NaN maps below all keys). One block per head, 24 blocks × 256 threads, scores/softmax in shared memory. Device step state (`kStepPos/NKv/NBid/Width`) derived from one position.
- `qsa_select.cu` (evolved): **radix select** (8 bits/pass, 4 passes) over per-block scores; register-resident top-k for up to ~33 blocks/thread (contexts up to ~135K); wide fallback; **thread-block cluster top-k** (8 CTAs/query on sm90+, distributed shared memory via `st.async` + `mbarrier`) for decode when a single SM would otherwise idle; multi-sequence `QsaSegTable` kernel; **`skip_identity`** early-out when `n_kv <= width`.
- Tensor-core block scoring variants:
  - **3×TF32** (`hi*hi + hi*lo + lo*hi`) preserves FP32-level accuracy for block scores;
  - **BF16 MMA** adapted from NInfer (`mma.sync...bf16`) with double-buffered key stages and per-head relu;
  - **multi-query register kernel** (`block_scores_rg_kernel`): queries held in registers, one warp per key block, a transposed `XorTree` butterfly reduces all query/head dot products with overlapped shuffles; `cp.async` ring keeps `D` key rows in flight; matches the single-query kernel's sums bit-for-bit.
- `qsa_topk_part.cu`: **partitioned radix select** (4096 blocks/partition, K=513 kept blocks, CUB `BlockScan`, `FAN=16` candidate-list merge levels) so context depth grows kernel levels rather than a single-SM workload; ids are identical to the single-query kernel's.
- Selection tie/index semantics are checked against the reference and intentionally bit-exact across variants.

### 3.2 Prompt attention

- `qsa_prompt_union.cu`: **query-tile block-union sparse GQA** adapted from NInfer. Eight adjacent queries share a CTA per KV head; a bitmap union of their selected 4-cell blocks is built deterministically in ascending order; one CTA walks the union once with per-cell per-query membership bits, staging K/V once for eight queries. If the union exceeds `ULIMIT=2048` blocks, a `split-D` per-query kernel handles the tile. Uses FP16/int8 KV modes, Q8 staging with XOR swizzle, `cp.async` double buffering, ldmatrix/MMA, fused relu-gate epilogue, and an int8 image path for the o-projection.
- `qsa_prompt_attn_body.inc`: multiple KV layouts (FP16, int8, NVFP4, Q4_0, K8V4, K8V5). Each warp owns whole 16-cell tiles, runs QK and PV over all 256 dims with a single FP16 MMA chain, keeps online softmax/output in registers and merges only once at the end. Warps gather their own tiles via `cp.async` into private double-buffered stages. NVFP4 stages raw rows and decodes only the code bytes needed for MMA fragments (scales in shared memory). Q4_0 uses a five-uint4 register window pipeline with prefetch of the next chunk. Gated variants output normalized rows and un-rotate in the epilogue.
- `qsa_dec_fused_body.inc` / `qsa_dec_attn_body.inc`: decode post-processing fused into one kernel per token/KV head — RMSNorm, RoPE (NeoX pairs/mRoPE), KVC1 Q/K scaling, KV append/quantization (q8, k8v5, q4/fp4 with FWHT), indexer tail/pool/dead-row updates and RoPE. Q post norm+RoPE+scaling+FWHT in one kernel. `decode` attention uses 64-cell chunks, `cp.async`, register online softmax, and per-window tile-count rule (`draft_tpc`) with 12-head reduce-scatter via warp shuffles.
- `gqa_attn.cu` (dense/hybrid attention): segmented multi-sequence decode in one launch (`DecSegs`), 64 hash-selected chunk splits merged by a separate kernel (`decode_merge_kernel` with `exp2f`), shared KV staging across two row tiles (`NTL=2`) with XOR-swizzled dynamic shared memory so two blocks fit per SM, sliding-window/tree-mask visibility (`tree_mask` for tree verify), far/host-split KV (`KvFar`), and a six-warp prompt FP16 kernel with 32-cell tiles. Comment notes a row's bits are identical at any window width/split count.

### 3.3 Graph-capturability and safety details

- Every QSA kernel reads per-token counts from a **device step buffer**, uses **constant-capacity grids and shared-memory allocations**, and avoids host branches on token counts so CUDA graphs replay any token position correctly.
- `indexer_key_append_kernel` folds the "block completed" rotation inside the kernel to avoid a host branch; `qsa_index_step` launches `max_blocks` with an in-kernel `b > n_bid` guard; `qsa_attend` sizes shared memory by capacity and handles empty selection in-kernel.
- Geometry validation refuses invalid `head_dim % 4`, GQA divisibility, `idx_dim`/`n_rot` mismatches, etc., rather than silently corrupting.
- Sticky CUDA errors are checked on synchronous entries; asynchronous launch checks name the correct kernel.

### 3.4 Numerics / parity discipline

- Deliberate avoidance of `__float2half` (seen producing wrong bits such as `0x3C01` for 1.0); custom `f16_from_f32` checked against numpy-generated vectors.
- Double-precision reduction functions use `__dadd_rn`/`__dmul_rn`/`__ddiv_rn`/`__dsqrt_rn`; the authors discovered `__fadd_rn`/`__fmul_rn` are single-precision intrinsics and documented the 0.4-ulp error that only a bit-exact assertion caught.
- `qsa_dec_fused_body.inc` uses inline PTX `abs.f32`, `max.f32`, `div.rn.f32` to avoid fast-math flush-to-zero/rounding differences in a file compiled with fast math elsewhere; comments describe this explicitly.
- `qsa_dec_fused_body.inc` uses `aether::kernels::q8_1_finite` / `q8_group_quant` to keep huge values from producing infinite scales.

---

## 4. KV cache formats, rotation, and KVC1 scaling

Files: `include/aether/kernels/{kv_fp4.cuh,kv_k8v5.cuh}`, `src/models/qwen4exp/kernels/{kv_cal.cu,kv_q4.cu,kv_q8.cu,qsa_dec_fused_body.inc}`.

- **K8V5**: K is ggml `block_q8_0` (32 values: fp16 scale + 32 int8 = 34 B); V is ggml `block_q5_1` (32 values: fp16 d,m + 4 bytes fifth bits + 16 nibbles = 24 B), **byte-for-byte ggml layouts**, on **channels rotated by normalized 256-point Hadamard**. Pack/unpack done one warp per 32-value group; K uses q8 with `d = amax/127`; V uses q5_1 min/max; `qh` via `__ballot_sync`.
- **NVFP4 KV**: E4M3 scale per 16 values and E2M1 codes, explicit tie-to-even conversion; E2M1 decode via fp16 bit construction; group scale floor; `kv4_hadamard256` through shared memory (orthonormal, self-inverse); decode8 returns `uint4` of fp16 pairs.
- **KVC1 (`kv_cal.cu`)**: optional model pack section magic `KVC1` storing per-QSA-layer, per-KV-head, per-head-dim `k_inv` and `k_scale` float arrays. `scale_k_f32/bf16` multiplies K rows by `k_inv`, `scale_q_f32/bf16` multiplies Q by `k_scale` using GQA mapping `h_kv = h_q / (n_head / n_head_kv)`. This is the **reciprocal post-RoPE per-head Q/K channel scaling** for making low-bit KV quantization accurate.
- KV append is fused with decode post-processing: after RoPE, `y *= k_inv`, then (for q80/q4/kv8) rotate K/V with the 256-point FWHT and quantize straight into the appropriate pool format, with host-pool mirroring for offload.
- Separate KV pools for K/V (`k_q80`, `v_q51`, `k_q4`, `v_q4`, `k_q`/`v_q`, `k_pool`/`v_pool`) and page-table indirection `[page][kv_head][page_size][head_dim]`; supports far/host KV in `KvFar`.

Applicability: the **KVC1 calibration + rotated asymmetric KV** design is fully algorithmic and could be prototyped in our llama.cpp fork (e.g., add q8_0-K/q5_1-V asymmetric KV with per-head channel scales and rotation) to attack our measured ~37 ms/token q8-KV cost at 99K.

---

## 5. PLE / Engram table I/O — the most directly relevant kernel finding

Files: `src/models/qwen4exp/kernels/{ngram.cpp,ple.cu}`, `src/ngram/ple_reader.cpp`, `include/aether/ngram/ple_reader.hpp`, `include/aether/core/mapped_table.hpp`.

`ngram.cpp` contains an explicit diagnosis of the problem we hypothesized in `docs/plans/KERNEL_PLAN.md`:

> "SIXTEEN SERIAL PAGE FAULTS ... the table is 320,001,536 rows of 90 B in a 26.8 GB mapping ... sixteen reads into sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME ... Sixteen serial NVMe reads add up to milliseconds."

Their solutions:

1. **Mapped mode (`PleIo::Mmap`)**: `prefetch_mapped_rows()` collects up to 256 `(addr,size)` pairs and calls `platform::advise_willneed()` (per-platform prefetch), issuing all 16 row prefetches in **one call** before the per-head serial reads; documented as hint-only, cannot change results.
2. **Direct mode (`PleIo::Direct`)**: `PleReader` opens the table as a direct file and uses a **worker thread** for all I/O so `issue` on the caller thread only builds jobs/wakes the worker; tickets let decode overlap row reads with embedding/layer 0 (`issue` as soon as token known, `collect` before layer 1). Features:
   - `issue` splits rows that cross a 4 KB page, deduplicates pages per ticket, sorts by page then issues pages in a fixed-seed pseudo-random order (authors say scattered reads are faster than ascending sweeps and avoid inter-page stalls);
   - bounded **8-way set-associative row cache** (clock eviction; rows are 90 B/160 B) for recurring rows within prompts;
   - thread-local reusable planning buffers to avoid heap allocation per decode window;
   - a one-page keepalive read when the SSD has been idle (some SSDs drop into low-power state and stall the first subsequent read);
   - diagnostics (`io_report`: hits, reads/bytes, p50/p99 read latency, blocked/submit ms, cache occupancy) and fault injection for tests.
3. **RAM mode (`--ple-io ram`)**: `open_ram` copies/maps the whole table in memory (requires 48–64 GB host RAM on their config); `--ple-io direct` streams from NVMe with ~0 GiB RAM overhead.
4. `PleTable::gather` falls back gracefully with zeros on I/O failure; `ngram_rows` computes the 16 n-gram hash rows; `ple.cu` reproduces captured CPU `ggml` graph arithmetic exactly (`rms_norm` with double accumulation of f32-rounded products, `ggml_silu_f32`, etc.) and uses fused post-ops/quantized GEMV kernels.
5. Related memory design: `MappedTable` pins host memory with `cudaHostAllocMapped` and device alias for tables, falling back to VRAM; `conversation_prefault.hpp` pre-touches buffer pages in segments on a worker thread with admission/reservation; `expert_tier.cpp` uses pinned RAM, warm unpinned RAM, file-backed experts, tiered LRU, per-row bus/CPU work splitting, and off-path promotion/copy streams.

**For our kernel/harness this is high-value and portable as a design:** our `bench_ple.py` already showed lazy vs eager `--lazy-mode` behavior, but we have not implemented batched page prefetch (`madvise`/Windows prefetch), a worker-thread direct-I/O reader with page dedup/cache, or `--ple-io`-style direct/ram modes. Our PLE table is ~10.73 GiB (16 heads × rows); same 16-scattered-4K-page pattern applies.

---

## 6. Other kernel points worth noting

- **`packed_byte.hpp` / CUDA 13.2 `cicc` workaround:** byte/halfword extraction from registers uses explicit shift-and-mask helpers instead of byte-pointer casts; upstream report claims +1.5% TG/+0.5% PP for IQ1–IQ3_S kernels by avoiding a CUDA 13.2 compiler miscompile. Not relevant to ROCm builds directly, but a good pattern and a reminder to lock byte-extraction behavior with bit-exact tests.
- **CPU kernels:** AVX2/AVX-512/NEON paths for NVFP4, MXFP4, EXL3, IQ1/IQ2, K-quants, Q2, STQ-PAIR trellis; `native_expert` CPU pool with affinity (`cpu_quota`, `pool.cpp`, 49 KB) and shared CPU pool across split GPUs; pinned/unpinned RAM tier and direct file reads. This matches our offloaded-expert/PLE situation.
- **Warm-up:** `warm()`/`*_warm()` pre-load kernel modules and set shared-memory attributes before the first prompt (avoids ~tens of ms lazy module load). We should consider equivalent warm-up in our server/harness before timing.
- **Shared-memory opt-in cached per device** (`std::atomic<bool> attr[64]`), avoiding repeated `cudaFuncSetAttribute` calls in graphs.
- **Attribution hygiene:** numerous kernels explicitly adapt work from `NInfer`, `ingern-batch`, `Infernix`, and `llama.cpp` with MIT/Apache notices in `THIRD_PARTY_LICENSES`. Any reuse of algorithm/design from those files should carry attribution.
- **Measured kernel methodology:** standalone `kernel_bench.cpp` synthetic geometry, L2 flush, bit-exact `--verify`, JSON output, register/stack gates, `ncu` single-shot mode; already summarized in `docs/plans/HADRIAN_LABS_REVIEW.md`.

---

## 7. What is portable to our stack vs not

| Hadrian technique | Portability to RX 9060 XT / ROCm llama.cpp | Priority for us |
|---|---|---|
| PLE/Engram batched prefetch + direct-I/O ticket reader + row cache | **Directly portable design** (use OS prefetch/overlapped reads on Windows; pinned/mapped table); no CUDA-specific dependency in `PleReader` design | **P0 — attacks our measured PLE page-fault hypothesis** |
| KVC1 per-head Q/K scaling + rotated asymmetric KV (Q8_0 K / Q5_1 V, q4) | **Portable algorithm/metadata**; implement in ggml HIP KV cache path | **P0/P1 — attacks ~37 ms/token q8 KV cost at 99K** |
| QSA prompt union / split-D / exact selection / fused KV-Q post | Algorithms and layouts portable to HIP; PTX/MMA/TMA forms not | P1 if QSA attention becomes bottleneck; current Phase 0 says attention is small share of prefill at 30K, but long-context decode cost is real |
| Graph-safe constant-capacity kernels / device step state | ROCm graphs / hipgraph equivalents possible | P1 for our kernel work |
| Register/warp FWHT-256/H16 fusion | Portable math; rewrite in HIP/GLSL-style warp shuffles + LDS | P2 unless we add rotated low-bit quant |
| MoE mixed-precision/prefill pipeline (NVFP4/MXFP8 block-scale MMA, TMA, PDL, persistent grids) | **Not directly portable** (Blackwell-specific instructions); ideas (tile-shape specialization, persistent grid, fused SwiGLU, BF16 intermediate, zero-host-sync batch tables) are portable | P2 — our measured expert path is only ~2.4% of decode at 99K |
| Bit-exact parity tests, no-FTZ IEEE helpers, L2-flush microbench, warm-up, stack/register gates | **Fully portable process improvements** | P0/P1 — apply to our QSA/MoE/quant probes |

## 8. Concrete next steps for our repo

1. **PLE reader prototype (highest leverage):** add a small worker-thread direct/prefetch reader for our Qwen4 PLE table (`per_layer_token_embd`) mirroring `PleReader`: batch 16 rows, split on 4 KB pages, page dedup, bounded row cache, ticket-based issue/collect overlapped with layer 0, optional keepalive, and Windows-compatible equivalent of `advise_willneed`/overlapped reads. Benchmark against `bench_ple.py`/`bench_prefill.py` with nonce+cached-token verification.
2. **KV experiment:** calibrate per-head Q/K reciprocal channel scales on Qwen4, store as GGUF metadata, add optional rotation + asymmetric K8V5-like KV (or q8/q4) in our llama.cpp HIP fork; measure decode at 16K/30K/99K and NIAH recall against current q8_0 KV.
3. **Kernel verification harness:** add an `aether`-style standalone HIP microbenchmark mode (`--verify` bit-exact CPU reference, median reps, L2 flush, JSON, profiler single-shot) before any further QSA/MoE kernel tuning; add kernel warm-up before `bench_*` timing.
4. **Only after measuring:** consider QSA union/split-D and FWHT fusion if attention/quantization remains the bottleneck; skip direct porting of NVFP4/MXFP8/TMA/PDL kernels.
