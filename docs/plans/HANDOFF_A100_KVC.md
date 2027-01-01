# Handoff: port the KVC build's KV-cache improvements to an NVIDIA A100 (CUDA)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md`
> and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for
> task/kernel/restore runs. This page is a subsystem/research handoff, not the
> canonical onboarding or operating rules.

## Goal

Port the KV-cache / attention changes currently working in the AMD HIP "KVC build"
(`build-hip-kvc-opt`, built from `buildchain/llama.cpp-kvc`) to an NVIDIA A100
(CUDA, `sm_80`), for `Qwen4-35B-A3B` `UD-IQ2_XXS`. Verify correctness parity
against the generic path (`GGML_KVC_ATTN=0`) and benchmark A/B on the A100.

Deliver: a working CUDA binary, the source patches, validation evidence
(JSON/logs), and a short report with A100 performance numbers and recommended
defaults.

## Starting point

- Authoritative source tree: `buildchain/llama.cpp-kvc` (base commit `9b2d8001`
  plus accumulated radix/context/KVC changes). **Copy/use the whole tree**, not
  only `kvc_attn_server.cuh`; the server, radix, QSA and KV-cache changes in it
  are required by the KVC flow and validation probes.
- Reference build: `buildchain/build-hip-kvc-opt` via `buildchain/build_kvc_opt.bat`
  (AMD gfx1200 / Windows / TheRock ROCm 10.2 — do not reuse its HIP flags on A100).
- Reference docs in `buildchain/`:
  `docs/plans/KVC_UNIFIED_BEST.md`, `docs/plans/KVC_SERVER_INTEGRATION.md`,
  `docs/plans/KVC_KERNEL_VERSION_LEDGER.md`, `docs/plans/KVC_RADIX_ADAPTATION.md`,
  `docs/plans/HARNESS_KVC_VALIDATION.md`.
- Model is not in the repo. Expected files under
  `models/qwen4-35b-a3b-iq2xxs/UD-IQ2_XXS/`:
  `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` (main) and
  `Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf` (PLE shard, passed with
  `--ple`). Override with `HARNESS_MODEL` / `HARNESS_PLE` or adapt probe scripts.

## What the KVC modifications are (summary)

- **KV format**: K = `Q8_0`, V = `Q5_1` (K8V5) instead of base `q8_0/q8_0`.
  For Qwen4 (`head_dim=256`, `n_head_kv=2`, `n_head=16`, `v_trans=false` with
  FA): K 544 B/cell, V 384 B/cell, 928 B/cell/layer (base `q8_0/q8_0` is
  1088 B; FP16 is 2048 B). 64-cell page = 59,392 B/layer. Hadamard rotation on
  Q/K/V is already done by the llama.cpp graph (`n_rot_k=256`, `n_rot_v=64`).
- **Custom kernel**: `ggml/src/ggml-cuda/kvc_attn_server.cuh`, gated by
  `GGML_KVC_ATTN=1` and dispatched from `ggml_cuda_flash_attn_ext()` in
  `fattn.cu` before the generic kernel. Mode-3 FP16 mixed-dot GQA split-KV,
  32 splits, tile 8, non-aliased LDS, vectorized tile decode, 2-launch merge.
  Multi-query NQ=2/3/4 chunks for MTP verify (NQ=9 -> 4+4+1). Device-side
  QSA sparse mask compaction (`kv_rows` or compacted dense mask, no block-table
  walk in kernel, no host sync). Q8_0 V supported on single-token only.
  Gate requires exact Qwen4 shapes/strides/types and `nq <= 16`; larger prefill
  batches stay on generic tile kernels.
- **Native `q8_0-q5_1` flash-attn**: built with
  `GGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;q8_0-q5_1;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3"`,
  plus the explicit byte-load `dequantize_V_q5_1()` fix in
  `ggml/src/ggml-cuda/fattn-common.cuh`.
- **Radix / block table / checkpoints** (shared with `llama.cpp-9b2` base tree):
  64-cell block table (`LLAMA_KV_BLOCK_TABLE=1`), page COW sharing, physical
  row mapping, radix prefix cache + fork/COW, radix tail checkpoints
  (`LLAMA_RADIX_TAIL_CKPT=0` disables), fork-boundary checkpoints.
- **KVC-only occupancy/LRU/checkpoint spill**: `used_cells()` accounting on
  `llama_kv_cache` and hybrid QSA indexer memory; `/contexts` reports
  `kv_used_cells`/`kv_capacity_cells`; server high-water LRU eviction of idle
  slots 85% -> 70% (`LLAMA_SRV_CTX_HIGH_WATER_PCT` / `_LOW_WATER_PCT`);
  radix/context LRU (`LLAMA_CTX_MAX_IDLE`, `LLAMA_CTX_CHECKPOINT_KEEP`);
  checkpoint RAM budget + disk spill (`LLAMA_CTX_CHECKPOINT_RAM_MAX`,
  `LLAMA_CTX_CHECKPOINT_SPILL_DIR`).
- **Qwen4-specific QSA patch** in `src/models/qwen4exp.cpp`: `local_idxs` in
  the QSA selection/liveness path (`-1` sentinel) and shape validation in
  `can_reuse()`.

Unique KVC-vs-9b2-tree diffs (everything else in `llama.cpp-kvc` matches the
9b2 tree): `kvc_attn_server.cuh` (new), `ggml/src/ggml-cuda/fattn.cu`,
`ggml/src/ggml-cuda/fattn-common.cuh`, `src/llama-kv-cache.cpp/.h`,
`src/llama-memory-hybrid-idx.cpp/.h`, `src/llama-memory-hybrid.cpp/.h`,
`src/llama-memory.h`, `src/llama-cparams.h`, `src/llama-context.cpp`,
`src/models/qwen4exp.cpp`, `tools/server/server-context.cpp/.h`,
`tools/server/server-task.cpp/.h`, `common/common.cpp/.h`.

## Required porting work for CUDA / A100

1. **Generalize the HIP-only hook in `ggml/src/ggml-cuda/fattn.cu`**
   - ~line 7: `#ifdef GGML_USE_HIP` around `#include "kvc_attn_server.cuh"` —
     compile it for CUDA too (e.g. `#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)`
     or unguarded; `fattn.cu` is ggml-cuda code on both backends).
   - ~line 948: same guard around `kvc_srv::ggml_cuda_kvc_attn_maybe(ctx, dst)`.
   - Do not disturb the HIP build path (`build-hip-kvc-opt` must still compile).

2. **Provide a CUDA equivalent of `amd_mixed_dot`**
   - It is used only in `kvc_attn_server.cuh` (~lines 163, 394, 612) and is an
     AMD clang builtin (`__ockl_fdot2`): FP16 x FP16 input pairs, FP32
     accumulator, `saturate=false`.
   - On CUDA add a portable helper, e.g.:
     ```cpp
     static __device__ __forceinline__ float kvc_mixed_dot(
             __half2 a, __half2 b, float c, bool /*saturate*/) {
         const float2 af = __half22float2(a);
         const float2 bf = __half22float2(b);
         return fmaf(af.x, bf.x, fmaf(af.y, bf.y, c));
     }
     ```
     (or equivalent FP32-accumulating half2 math). Keep the HIP path using
     `amd_mixed_dot` under `#if defined(GGML_USE_HIP)`; use the helper for CUDA.
   - Check the rest of the kernel compiles on CUDA: warp size 32 matches
     `lane = tid & 31`, 256 threads/CTA = 8 warps, static shared memory is a
     few KiB (fits A100), `__shfl_xor`, `__half2`, `CUDA_CHECK`,
     `cudaStream_t`, `ggml_cuda_pool_alloc`, `ggml_cuda_kernel_launch` and
     `ggml_cuda_flash_attn_ext_compact_mask` are already portable. Watch for
     nvcc warnings about union/type punning if any; check ptxas register usage
     and spills.

3. **Build CUDA with native `q8_0-q5_1` FA instances**
   - The CMake option is `GGML_CUDA_FA_QUANTS` (common for CUDA/HIP; set in
     `ggml/CMakeLists.txt`). Pass the same list as the HIP build:
     `"q4_0-q4_0;q8_0-q8_0;q8_0-q5_1;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3"`.
   - Build in a new directory, e.g. on Linux A100:
     ```bash
     cmake -S llama.cpp-kvc -B build-cuda-kvc -G Ninja \
       -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
       -DGGML_CUDA_FA=ON \
       -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;q8_0-q5_1;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" \
       -DLLAMA_BUILD_SERVER=ON -DGGML_BUILD_TESTS=OFF -DLLAMA_CURL=OFF
     cmake --build build-cuda-kvc --config Release -j
     ```
   - Do **not** reuse HIP-only flags (`GGML_HIP_*`, TheRock paths, vcvars,
     `.bat` scripts). If the A100 host is Windows, adapt the build to
     MSVC/Ninja + CUDA toolkit; otherwise use the Linux command above.
   - Confirm the startup warning `no FlashAttention vector kernel compiled for
     K/V types q8_0-q5_1, converting K and V to f16 instead (slow)` is absent.

4. **Make probes device/path portable**
   - Probe scripts under `tools/` (e.g. `_kvc_attn_server_check.py`,
     `_kvc_best_probe.py`, `_kvc_best_bt_check.py`, `_kvc_reuse_probe2b.py`,
     `_kvc_state_compare4.py`, `_kvc_radix_server_probe.py`,
     `_kvc_q51_prompt_compare.py`) currently hardcode
     `build-hip-kvc-opt/bin/llama-server.exe`, `-dev ROCm0 -mg 0`, and
     Windows paths.
   - Use env overrides / small copies (prefer not to break existing HIP
     scripts): point the exe to the CUDA build, use `-dev CUDA0` (or omit
     `-dev` on a single-GPU host), adapt model/PLE paths. `longscope_twoagent`
     constants (`EXEC_MODEL`, `EXEC_PLE`, `EXEC_EXE`) read `HARNESS_*` env.
   - Keep existing HIP scripts runnable.

## Validation gates (must pass before performance claims)

Run on an idle A100; serialize GPU work (use `gpuq`/local scheduler if
available; otherwise one server/probe at a time).

1. **Build/load sanity**: `llama-server --version`; `--list-devices` shows the
   A100; load model with `-fa on -ctk q8_0 -ctv q5_1`; log shows no `q8_0-q5_1`
   fallback warning and shows expected rotation (`n_rot_k = 256`,
   `n_rot_v = 64`).
2. **KVC off vs on parity**: `tools/_kvc_attn_server_check.py` with
   `GGML_KVC_ATTN=0` then `=1` (`-c 32768`, `--kv-unified`). Expect `KVC_ATTN:
   gate ... Knb1=544 Knb2=272 Vnb1=384 Vnb2=192` and `KVC_ATTN: dispatched
   unified kernel ... v=q5_1`; long retrieval prompt answers `Record 0003:
   asset tag ALPHA-0003` in both arms. Short arithmetic continuation may word
   differently (greedy near-tie) — compare as the probe does (semantic/long
   exact).
3. **MTP multi-query**: `tools/_kvc_best_probe.py` MTP arm
   (`--spec-type draft-mtp --spec-draft-n-max 8 --ctx-checkpoints 0`, ~9.6K
   prompt, 128 out), off vs on. Expect identical output and dispatch
   `nq=9 ... mask_mode=2 compact=1` plus `nq=2`.
4. **Block-table radix + fork checkpoints**: `tools/_kvc_best_bt_check.py`
   (`LLAMA_KV_BLOCK_TABLE=1`, 10.1K prompt) for `q8_0/q5_1` and `q8_0/q8_0`,
   off vs on (expect identical `ALPHA-0003`, normal accounting). Radix fork arm
   in `_kvc_best_probe.py` (1,224 prompt, 1,088 shared): tail-on first fork
   `checkpoint=1088`, `prompt_n=136` (tail-off `964`/`260`), 0 fork failures.
5. **Aligned prefix reuse / storage integrity**: `_kvc_reuse_probe2b.py` /
   `_kvc_state_compare4.py` with `--kv-unified --ctx-checkpoints 0`: aligned cut
   state files must be byte-identical to full eval (0 differing bytes) for
   both `q8_0/q5_1` and `q8_0/q8_0`; unaligned cuts differ numerically (known
   FP accumulation-order effect, not corruption).
6. **QSA sparse path**: long prompts dispatch with `compact=1` / `mask_mode=0`
   (single query) and `mask_mode=2` (multi-query); test `QSA_LOCAL` graph
   reuse across contexts does not error or reuse a stale graph.
7. **Optional**: `/contexts` reports `kv_used_cells`/`kv_capacity_cells`;
   high-water LRU works without crashes.

## Performance benchmarking on A100

- Baseline/config: Qwen4 IQ2_XXS, `-ngl 99 --fit off -fa on -ctk q8_0 -ctv q5_1
  -ub 256 -b 8192 --cache-ram 0 --kv-unified -c 32768`, block table off unless
  testing radix. Run 2-3 repeats on idle GPU; report medians/means and spread.
- Workloads: (a) MTP draft-8, ~9.6K prompt / 128 out decode tok/s, KVC off vs
  on; (b) single-token ~10.1K prompt decode off vs on; (c) block-table radix
  `q8_0/q5_1` and `q8_0/q8_0`; (d) radix fork branch prefill `prompt_n` / wall.
- **A100 tuning note**: kernel was tuned on RX 9060 XT 16 GB (16 SMs, ~265 GB/s).
  A100 has 108 SMs and ~1.5-2 TB/s HBM bandwidth; current grid is
  `2 KV heads * 32 splits = 64 CTAs` of 256 threads, so occupancy/tuning may
  differ. Once correctness gates pass, sweep `splits` (16/32/64) and consider
  tile/chunk tuning; measure both single-token and MTP paths. Do not change
  defaults until parity passes. Compare honestly against the generic path:
  if KVC loses on A100 for a workload, report the regression and recommend the
  appropriate `GGML_KVC_ATTN` setting rather than forcing it.

## Constraints and pitfalls

- Preserve the HIP build and Windows/ROCm files; all port edits must be
  portable or guarded. Do not overwrite unrelated user work; use new build
  dirs/output names.
- Keep the fail-closed gate: `GGML_KVC_ATTN` unset/`0` must use the stock
  generic path; `=1` enables the custom kernel only for matching geometry,
  types, strides and `nq` 1..16.
- Preserve env contracts: `GGML_KVC_ATTN`, `LLAMA_KV_BLOCK_TABLE`,
  `LLAMA_KV_BLOCK_TABLE_COW`, `LLAMA_RADIX_TAIL_CKPT`,
  `LLAMA_SRV_CTX_HIGH_WATER_PCT`, `LLAMA_SRV_CTX_LOW_WATER_PCT`,
  `LLAMA_CTX_MAX_IDLE`, `LLAMA_CTX_CHECKPOINT_KEEP`,
  `LLAMA_CTX_CHECKPOINT_RAM_MAX`, `LLAMA_CTX_CHECKPOINT_SPILL_DIR`,
  `LLAMA_ATTN_ROT_DISABLE`.
- Known non-bug: greedy prompt-copy/echo on contrived prompts occurs across
  stock/generic/KVC builds; do not classify it as a KVC regression. Use the
  retrieval/clean prompts and aligned-reuse byte compare for integrity.
- Do not add KVC1 per-channel scaling or fused append unless separately asked;
  the server write path stays llama.cpp's graph path.
- Save evidence JSON/logs alongside the build (same naming as HIP probes) and
  summarize outputs, timings and any failures.

## Deliverables

1. Patched CUDA-portable `llama.cpp-kvc` source (clear diff/commit) plus build
   instructions/script for the A100.
2. Working `build-cuda-kvc/bin/llama-server` (or `.exe`).
3. Evidence: gate/dispatch logs, off/on parity results, MTP / block-table /
   radix-fork / aligned-reuse state-compare JSON+logs.
4. Short report: CUDA port changes, A100 benchmark table (off vs on, delta %,
   output check), issues/tuning findings, recommended A100 defaults.
