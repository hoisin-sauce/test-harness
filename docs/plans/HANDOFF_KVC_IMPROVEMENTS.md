# Handoff: KVC KV-cache / attention improvements (portable implementation guide)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md`
> and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for
> task/kernel/restore runs. This page is a subsystem/research handoff, not the
> canonical onboarding or operating rules.

Purpose: let another model re-implement or port the improvements made in the
KVC build (`buildchain/llama.cpp-kvc`, tested on Qwen4-35B-A3B IQ2_XXS on an
AMD RX 9060 XT 16 GB, gfx1200/HIP) for a **different GPU, model geometry, or
serving stack**.

This document is hardware- and repo-path-independent where possible. Reference
file names are for orientation; the invariants, math, gates, and validation
method are the important part.

---

## 1. Problem being solved

Long-context serving of a large MoE Qwen4 model on a 16 GB GPU had four
bottlenecks:

1. **KV memory / bandwidth**: base KV cache used `q8_0` K + `q8_0` V (1088 B per
   cell per layer for Qwen4 geometry). Long contexts and multiple slots did not
   fit comfortably.
2. **Decode attention overhead**: generic quantized flash-attention vector/tile
   kernels were slow for single-token decode and for MTP/speculative
   multi-token verification, especially with sparse QSA (top-k) attention masks.
3. **Prefix reuse / branching**: multi-slot/radix prefix forks re-evaluated
   shared prefix tokens and could not share per-layer KV pages or get exact
   recurrent/hybrid-state checkpoints at fork boundaries.
4. **Memory lifecycle**: multi-slot long-context runs hit slot/memory pressure
   and checkpoint RAM growth; the server needed occupancy accounting, LRU
   eviction, and checkpoint spilling.

The work produced six groups of improvements: compact KV format, custom
decode/MTP attention kernel, sparse-mask compaction, paged/radix KV sharing,
recurrent checkpointing for branches, and server memory/LRU management.
Two dominant conclusions from measurement:
- **MTP speculative decoding/deeper drafts are the biggest throughput lever**
  (e.g. 58.7 -> ~128-134 tok/s on the reference box); the KVC attention kernel
  itself contributes ~2-6% on that hardware. Do not invert these priorities.
- **Queue/batching and keeping KVC on with Q5_1 V beat micro-tuning**; Q8_0 V
  and block-table-on lost in aggregate tests.

---

## 2. Compact KV format (K8V5)

### What changed

| Item | Value |
|---|---|
| Base KV types | K `q8_0`, V `q8_0` |
| KVC KV types | K `q8_0`, V `q5_1` ("K8V5") |
| Qwen4 geometry | `head_dim=256`, `n_head=16`, `n_head_kv=2`, `v_trans=false` with FA |
| K row | 272 B / KV head (`8 x 34 B` Q8_0 blocks) |
| V row (Q5_1) | 192 B / KV head (`8 x 24 B` blocks) |
| Per KV head per cell | 464 B (vs 512 B q8/q8, 1024 B FP16) |
| Per cell (2 KV heads) | **928 B** = K cell 544 B + V cell 384 B |
| Per 64-cell page / layer | **59,392 B** = 34,816 B K + 24,576 B V |
| Size vs FP16 | 2.207x smaller |

Layout in server memory is separate K and V tensors, `[cell][kv_head][row]`
(`K nb[1]=544`, `K nb[2]=272`; `V nb[1]=384`, `V nb[2]=192`). The standalone
prototype used flat `[kv_head][cell]` pools; the integrated kernel was adapted
to the server layout.

### Requirements to make it work

- Quantized KV + flash attention (`-fa on -ctk q8_0 -ctv q5_1`). Qwen4's
  Hadamard rotation (`attn_rot`, `n_rot_k=256`, `n_rot_v=64`) is already applied
  by the graph on Q/K write and output read; the kernel must **not** rotate again.
- Compile native flash-attn support for the `q8_0-q5_1` pair (cmake
  `GGML_CUDA_FA_QUANTS` includes `q8_0-q5_1`). Otherwise the backend logs
  `no FlashAttention vector kernel compiled for K/V types q8_0-q5_1, converting
  K and V to f16 instead (slow)` and converts the whole V tensor per attention
  call, which is both slow and was a source of radix/fork nondeterminism.
- Fix `dequantize_V_q5_1` (in `ggml/src/ggml-cuda/fattn-common.cuh`): assemble
  `q`/`qh` with explicit byte loads instead of aliased
  `ggml_cuda_memcpy_1<ne>` casts to remove alignment/aliasing UB.
- Keep `q8_0/q8_0` as a compatibility arm; Q5_1 is canonical and won aggregate
  tests (297.96 vs 476.95 tok/s for q8_0/q8_0 vs q8_0/q5_1 on the reference).

### Not integrated

- KVC1 per-(KV head, channel) reciprocal scaling (`k_inv`/`q_scale`) and a
  fused append kernel exist only in the standalone prototype; the server keeps
  llama.cpp's rotate + quantize/store graph path. V rotation extent 256 vs the
  current 64 remains an untested A/B.

---

## 3. Custom decode / MTP attention kernel

File: `ggml/src/ggml-cuda/kvc_attn_server.cuh`, called from
`ggml_cuda_flash_attn_ext()` in `fattn.cu` before generic kernel selection.
Gated by env `GGML_KVC_ATTN` (unset/`0` = generic path; truthy = enabled).

### Algorithm

- **Single-token decode (`nq == 1`)**:
  - Mode-3 FP16 mixed-dot GQA fused split-KV: one CTA per `(kv_head, split)`,
    8 warps = the 8 query heads of a KV group sharing decoded K/V in shared
    memory.
  - Tile 8 cells, 32 splits (64 CTAs for 2 KV heads), 256 threads/CTA.
  - Vectorized full-tile decode: one warp decodes one cell-pair; each lane owns
    8 dims and writes aligned 16-byte K / two 16-byte V-pair vectors into
    non-aliased shared arrays (`s_kh`, `s_vph`, plus raw staging).
  - QK: FP16 mixed dot with FP32 accumulation across 4 half2 pairs, warp shuffle
    reduction (offsets 16..1), scaled by `1/sqrt(256)=0.0625`.
  - Online softmax per split with two cells per lane warp; PV accumulates with
    FP16 weights (converted from float) times decoded V pairs in FP32.
  - Two-launch design: split partial outputs/max/logsum -> merge kernel
    (`nq * 16` CTAs) produces final float output. Online-softmax LSE merge.
- **Multi-query / MTP verify (`nq > 1`)**:
  - NQ=2/3/4 template kernels share one decoded K/V tile across NQ query
    tokens; batches >4 are chunked (NQ=9 -> 4+4+1).
  - Dispatched only for canonical Q5_1 V layout; Q8_0 V multi-query falls back
    to the generic sparse tile path (`if (v_q8 && nq > 1) return false`).
- **Sparse / radix row selection**:
  - Kernel consumes only a pre-mapped physical cell-id list: `ids` from
    `kv_rows` (`dst->src[5]`, I32) if present, otherwise the full row range.
  - It never walks the block table or page map. A device-side compaction turns
    a dense sparse-attention mask (QSA top-k) into an index list + device count:
    when `kv_rows == nullptr`, mask is F16 dense, and
    `0 < n_kv_max < n_ids_cap`, it compacts selected columns.
  - Single-query sparse: `ids = compacted`, `n_ids_cap = n_kv_max`, no mask.
    Multi-query sparse: compacts the exact union per 1..4-query chunk inside the
    chunk loop (cap `min(mask.ne[0], 4 * n_kv_max)`), with per-query visibility
    read from the original dense mask by cell id. Active count is read on
    device; splits balance over real cells; padded tail ids cost no work and no
    host sync occurs.
  - Negative padded ids are masked to `-inf` inside the kernel.
- **Gate (fail closed)**: requires exact op `FLASH_ATTN_EXT`, no bias/indexed
  bias, Q F32, K Q8_0, V Q5_1 or Q8_0, exact Qwen4 dims (`Q.ne[0]=256`,
  `Q.ne[2]=16`, `Q.ne[3]=1`), `nq` in 1..16, K/V shapes and strides matching
  the server layout (K cell 544 / head 272; V cell 384/192 or 544/272 for
  q8_0), F32 output with expected strides, `max_bias==0`, `logit_softcap==0`,
  optional F16 mask shape/strides. Anything else falls back to the generic
  kernel. Prefill/large batches stay on generic tile kernels.

### Logging / observability (valuable for debugging)

- Once per process: `KVC_ATTN: gate Q[...] Qnb1=... K[...] Knb1=... Vnb1=...
  dst[...] mask=... kv_rows=... n_kv_max=...`
- On dispatch signature change: `KVC_ATTN: dispatched unified kernel nq=...
  n_ids_cap=... mask_mode=... compact=... v=q5_1|q8_0 scale=...`
  (`mask_mode`: 1 dense mask, 0 compacted single-query sparse, 2 per-chunk
  sparse multi-query).
- Reference dispatch examples (Qwen4, 10.1K prompt): dense short `nq=1/2/4/10
  n_ids_cap=256 mask_mode=1 compact=0 v=q5_1`; sparse long `nq=4
  n_ids_cap=10240 mask_mode=2 compact=1`; single-token long `nq=1
  n_ids_cap=2051 mask_mode=0 compact=1`; MTP `nq=9 ... mask_mode=2 compact=1`.

### Portability notes (different vendor / architecture)

- The kernel is written in CUDA-compatible syntax but was compiled for AMD HIP
  gfx1200. Port points:
  - `amd_mixed_dot` (AMD clang builtin wrapping `__ockl_fdot2`: FP16xFP16 into
    FP32 accumulator, `saturate=false`) is used for QK and PV. On NVIDIA/CUDA
    use an equivalent FP32-accumulating half2 dot (e.g. convert both half2 to
    float2 and `fmaf`), or an MMA/vector path with equivalent numerics.
  - HIP build hook is guarded by `GGML_USE_HIP` in `fattn.cu` (include + call);
    generalize for the target backend.
  - Assumes warp size 32 (`lane = tid & 31`, `__shfl_xor` 16..1), 256 threads =
    8 warps, static shared arrays of a few KiB; verify on the target.
  - Grid is `kNKV * splits = 64` CTAs for 2 KV heads and splits=32. Reference
    hardware had 16 SMs. Re-tune `splits` / tile / NQ chunking for wider GPUs;
    keep correctness gates first.
  - Hardcoded constants `kHD=256`, `kNH=16`, `kNKV=2`, group=8, tile=8,
    splits=32. For a different model, generalize constants or let the gate
    reject and fall back to the generic path.
  - Standalone kernel tuning history (us medians at n=512/2048/8192 on RX 9060
    XT, cold L2): legacy 286/1061/4107 -> canonical 34.65/51.06/107.16 (best
    observed 30.13/46.62/104.77); H8 NQ=4 1.79-2.23x vs sequential launches;
    launch overhead ~11 us; memory floor ~59.8 us at n=8192. These explain why
    the integrated kernel is decode/MTP-only and small-batch.

---

## 4. Paged KV cache, radix prefix sharing, COW

This layer was already present in the `llama.cpp-9b2` base tree in this repo
(uncommitted relative to upstream 9b2d8001) and is shared by the KVC build. It
is a key part of the overall improvement and should be ported if the target
stack lacks it.

- **Block table** (`LLAMA_KV_BLOCK_TABLE=1`, opt-in; `LLAMA_KV_BLOCK_TABLE_COW`,
  `LLAMA_KV_BLOCK_TABLE_DEBUG`): 64-cell pages. Logical→physical map
  (`bt_to_phys`), per-physical-page refcount (`bt_refs`), on-demand allocation,
  `bt_share_page()` on prefix hit/fork, `bt_cow_break()` / `bt_prepare_write()`
  on write to shared page, COW fork (`seq_cp_cow_try`). Physical row mapping
  via `row_of(strm, cell)` is applied in `set_input_attn_mask()` and the QSA
  indexer memory (`idx_row`/`attn_row`) so attention receives physical rows.
  State I/O uses `bt_row_runs` / `bt_page_chunks`.
- **Page bytes already match compact quantized rows**: for FA
  (`v_trans=false`), `bt_page_chunks()` copies
  `slot * bt_page * ggml_row_size(type, n_embd_k_gqa)` etc.; a 64-row page is
  34,816 B K + 24,576 B V = 59,392 B/layer, exactly the K8V5 page size. No new
  packed-tensor copier was needed.
- **Key insight**: the decode kernel needs only physical row indices, so
  page-table logic lives outside the kernel; production pre-maps ids before
  dispatch (device-side mapping cost measured +0.99 us / +4.65% worst case).
- **Block table is optional and off by default** in the e2e profile: its
  prefill overhead on long prompts was measurable (~860 vs ~1500 tok/s) and the
  shared-cell radix path works without it; block-table-on lost to off in
  aggregate tests (361.50 vs 476.95 tok/s).
- **Radix tree** (`server-context.cpp`): token-hash radix over 64-token blocks,
  owners, LRU node budget (`LLAMA_SERVER_RADIX_MAX_NODES`), `/contexts` API,
  fork/COW. Radix branch prefill measured `prompt_n=136` for a 1,088-token
  shared prefix of 1,224 tokens (vs 1,224 full/260 replay).

---

## 5. Exact recurrent/hybrid checkpoints for branches

Problem: Qwen4 is hybrid — attention KV pages can be shared, but recurrent/GDN
state and some hybrid-indexer/QSA state are per-sequence and cannot be page
shared. Prefix forks must replay or restore state.

Changes (in `tools/server/server-context.cpp`, plus checkpoint storage in
`common/common.cpp`):

- **Radix tail checkpoints**: when the radix/context API is in use
  (`g_radix_api_used`) or `checkpoint_min_step <= 1024`, split the final
  `4 + n_ubatch` prompt batch at radix-tree block boundaries (64 tokens) so
  every radix prefix depth in the tail has an exact recurrent checkpoint.
  Disable with `LLAMA_RADIX_TAIL_CKPT=0`. Verified: tail-on first fork
  `checkpoint=1088`, `prompt_n=136`; tail-off first fork `checkpoint=964`,
  `prompt_n=260`; second fork gets exact 1088 via fork-boundary logic.
- **Fork-boundary checkpoint**: `fork_ckpt_tokens = (aligned > share) ? aligned
  : -1`; a replay batch for a partial fork is split at the requested aligned
  prefix boundary so the first fork captures an exact checkpoint there for all
  later forks. Zero fork failures in probe; same with block table on.
- **Checkpoint RAM budget + disk spill** (KVC-tree addition): checkpoints
  (`common_prompt_checkpoint`) can move `data_tgt`/`data_dft` to a temp file
  on RAM pressure and reload on use (`LLAMA_CTX_CHECKPOINT_RAM_MAX`,
  `LLAMA_CTX_CHECKPOINT_SPILL_DIR`, spill magic `SCKP` v1); parked/archived
  prompts trim checkpoints to `LLAMA_CTX_CHECKPOINT_KEEP` (default 4; Qwen4
  checkpoints ~63 MiB each).
- **Hybrid memory integration**: `llama_memory_hybrid_idx` reports the max of
  attention KV used cells and QSA indexer pool used cells; QSA local window
  mask (`local_idxs`) included in non-fused mask path with `-1` sentinel
  liveness and validated in graph `can_reuse()` (see §7).

---

## 6. Server occupancy accounting, LRU eviction

Observed problem: at `-c 65536` multi-slot harness runs logged 18
"failed to find a memory slot" / slot-purge retries; at `-c 131072` with the
new LRU policy there were zero emergency purges (wall fell from 949 s baseline
to 424-552 s across later runs, though repair trajectory differed).

KVC-tree additions (`tools/server/server-context.cpp`, `llama-kv-cache`,
`llama-context`, `llama-memory*`):

- `llama_kv_cache::used_cells()` sums used cells across streams;
  `llama_memory_hybrid_idx::used_cells()` returns `max(attn, indexer)`.
  Exposed through `llama_memory_used_cells()`; `/contexts` reports
  `kv_used_cells` / `kv_capacity_cells`.
- **High-water slot LRU**: before each decode batch, when unified KV crosses
  85% of `-c`, evict least-recently-used idle slots (oldest `slot.t_last_used`,
  exposed in `/slots`) down to 70%; clears tokens/KV/checkpoints. Env
  `LLAMA_SRV_CTX_HIGH_WATER_PCT` / `LLAMA_SRV_CTX_LOW_WATER_PCT` (0 disables);
  only active when `kv_unified` is enabled.
- **Radix/context LRU**: evict least-recently-used leaf radix path and queue
  idle owner contexts for deletion, unregister parked/archived/spilled contexts
  from radix and re-register on attach/unarchive/restore; bound non-live context
  handles by `LLAMA_CTX_MAX_IDLE` (default 16).
- Checkpoint RAM eviction as in §5.

---

## 7. Qwen4 QSA-specific fixes (generalizable lesson)

In `src/models/qwen4exp.cpp`:

- `build_qsa_sel()` concatenates `tail_idxs` with optional `local_idxs`
  (`extra_idxs`); tail cell live unless `n_kv` sentinel; local cell live unless
  `-1`; live clamp formula `clamp(idx + 1, 0, 1)` for local ids.
- `graph::can_reuse()` validates `(local_idxs == nullptr) == (n_local == 0)` and
  `local_idxs` shape (`ne[0]=n_local`, `ne[1]=n_tokens`). Lesson: graph-reuse
  caches must key on every shape-affecting runtime/env setting (here
  `QSA_LOCAL` / `LLAMA_ATTN_ROT_DISABLE`-style overrides), or stale graphs get
  reused across configuration changes.

Known limitation: experimental `QSA_WARMUP_D` path uses process-global
`g_qsa_prompt_end`; do not use with concurrent slots/contexts (default
`QSA_WARMUP_D=0` unaffected).

---

## 8. Things tried that did NOT pay (don't redo blindly)

- **H5 3-bit storage** (floor-kernel probe): below the exact 2x target but
  non-exact format, ~50x synthetic MSE, no Qwen4 quality evidence — excluded.
- **Interleaved `[cell][kv_head][K272][V192]` layout**: byte-exact but slower
  (39.91/54.14/110.65 us vs canonical 34.65/51.06/107.16) — rejected.
- **Server layout as standalone canonical** was slower at n=2048/8192 than
  pooled layout (30.44/58.35/118.73 us) but is the correct integration layout.
- Pipeline/prefetch reordering (`pipe8/12`, `opt4-7`), tile 12/16 variants,
  VGPR caps 64/80, sorted selected ids, 4x-MLP floor3: no meaningful win /
  regressions; sorted ids benefit limited and sorting cost not free.
- **Q8_0 V** and **block table on** lost aggregate tests; keep Q5_1 and block
  table opt-in off by default.
- **KVC kernel alone is ~2-6% on the reference hardware** (MTP +5.75%,
  single-token +3.3%, block-table +3.3%/+2.2%). MTP draft depth and request
  queueing/batching dominate (queue K7/draft8 8K: 262.78 -> 422.95 tok/s;
  KVC on 350.72 -> 476.95). Aggregate maxima caveat: synthetic benchmark
  outputs were prompt-copy/repetition (verified same with KVC off), so those
  maxima are degenerate copy-mode throughput; retrieval checks with clean
  prompts matched on/off with 0 echo/repetition.
- KVC1 scaling / fused append not worth wiring yet without evidence in-server;
  V rotation 256 vs 64 pending.

---

## 9. Implementation sequence for a new setup

1. **Baseline & harness**: record current config, run clean-prompt parity +
   throughput probes; make sure you have an off-switch to compare against.
2. **Enable compact KV**: native `q8_0-q5_1` FA + `dequantize_V_q5_1` fix;
   verify no slow F16-conversion warning; verify Hadamard rotation still applied
   by graph only. Check K/V layout byte sizes for the target model geometry.
3. **Paged/radix layer** (if target lacks it): 64-cell block table with logical
   → physical rows, refcount/COW, physical-row mapping for attention and sparse
   indexer, page-chunk copying/state I/O. Keep opt-in and off by default if
   prefill overhead hurts.
4. **Recurrent checkpoints**: tail checkpoints at block boundaries + fork
   boundary checkpoint; bound checkpoint RAM with spill/keep limits.
5. **Custom decode kernel**: add `kvc_attn_server.cuh` equivalent behind a
   false-by-default env gate with strict shape/type/stride checks and generic
   fallback; port the mixed-dot to the target ISA; preserve FP32 accumulation.
   Validate single-token first, then NQ=2/3/4 MTP sharing.
6. **Sparse compaction**: dense mask + `n_kv_max < n_ids` → device-side
   compacted id list + device count; per-chunk union for multi-query; no host
   sync; padded ids skipped.
7. **Occupancy/LRU**: used-cells accounting, high-water slot LRU, radix/context
   LRU, checkpoint spill. Gate behind envs and defaults that preserve old
   behavior when disabled.
8. **Tune on target hardware**: sweep splits/tile/NQ chunking; measure whether
   KVC on beats off per workload; leave gate off / document recommendation if it
   regresses.

---

## 10. Validation protocol (portable, evidence-based)

- **Off/on parity (`_kvc_attn_server_check.py` pattern)**: same binary,
  `GGML_KVC_ATTN=0` vs `=1`; short prompt + long retrieval prompt (450 records,
  ~10.1K tokens; question asks asset tag for module 3). Expect coherent answers
  and exact long answer `Record 0003: asset tag ALPHA-0003`; check gate and
  dispatch log lines (`nq`, `n_ids_cap`, `mask_mode`, `compact`, `v`). Greedy
  arithmetic wording after the first sentence can differ (near-tie) — use exact
  long-answer/semantic checks as existing probes do.
- **MTP (`_kvc_best_probe.py` pattern)**: 9.6K prompt/128 out,
  `--spec-type draft-mtp --spec-draft-n-max 8 --ctx-checkpoints 0`, off vs on:
  expect identical output, dispatch `nq=9 ... mask_mode=2 compact=1` and `nq=2`.
  Reference: 100.45 -> 106.23 tok/s (+5.75%).
- **Block-table radix**: `LLAMA_KV_BLOCK_TABLE=1`, 10.1K prompt, q8_0/q5_1 and
  q8_0/q8_0 off/on: both answer `ALPHA-0003`; reference 56.27->58.15 (+3.3%)
  and 56.53->57.75 (+2.2%).
- **Radix fork/checkpoint**: 1,224 prompt / 1,088 shared, `--ctx-checkpoints 32
  --checkpoint-min-step 512`, 4 slots; tail-on first fork `checkpoint=1088`,
  `prompt_n=136`, 0 fork failures; tail-off `964`/`260`; full independent
  prefill `prompt_n=1224`.
- **Aligned prefix reuse byte-exactness**: `--kv-unified --ctx-checkpoints 0`;
  slot state saved after full eval vs prefix reuse with cut at ubatch boundary
  must be identical: q8_0/q5_1 81,056,048 B 0 diffs
  (SHA-256 `10833ab7...`), q8_0/q8_0 83,033,648 B 0 diffs, retrieval prompt
  83,635,176 B 0 diffs. Unaligned cut (1224 vs 1024) differs in 53,371,775 of
  81,056,048 bytes due to FP accumulation order from a different ubatch split,
  not storage corruption.
- **Probe confounds to avoid**:
  - `--ctx-checkpoints` defaults to 32 with min step 8192, so omitting it still
    splits long prompts at `4 + n_ubatch` / `4` offsets. True single-batch
    testing needs `--ctx-checkpoints 0`.
  - Omit `--kv-unified` at your peril: it gives per-slot context and changes
    `QSA_LOCAL`; layout parity needs `--kv-unified`.
  - Greedy prompt-copy/suffix echo on contrived prompts is a model/prompt
    attractor present in stock, old, Moefuse, generic, and KVC builds; it is
    not q5_1 storage corruption. Use clean retrieval prompts and aligned state
    compares.
  - Single-run tok/s numbers are noisy; use repeats, report spread.

---

## 11. Reference implementation file map (for orientation only)

- `ggml/src/ggml-cuda/kvc_attn_server.cuh` — new unified kernel + gate.
- `ggml/src/ggml-cuda/fattn.cu` — include/hook before generic dispatch.
- `ggml/src/ggml-cuda/fattn-common.cuh` — `dequantize_V_q5_1` byte-load fix.
- `ggml/CMakeLists.txt` / build flags — `GGML_CUDA_FA_QUANTS` includes
  `q8_0-q5_1`.
- `src/llama-kv-cache.cpp/.h` — block table, COW, physical row mapping,
  `used_cells()`, radix/page chunks.
- `src/llama-memory-hybrid-idx.cpp/.h`, `llama-memory-hybrid.*`,
  `llama-memory.*`, `llama-memory-recurrent.*` — hybrid/QSA indexing and
  checkpoint/mapping support, occupancy.
- `src/llama-context.cpp/.h`, `src/llama-cparams.h` — memory APIs, context
  params/buffer sharing, `llama_memory_used_cells()`.
- `src/models/qwen4exp.cpp` — QSA local-idx mask/liveness + `can_reuse`
  validation.
- `tools/server/server-context.cpp/.h`, `server-task.cpp/.h` — radix tree,
  contexts/forks, tail/fork checkpoints, LRU/high-water, `/contexts` fields,
  resumable continuation helpers (not KV-specific but in the same tree).
- `common/common.cpp/.h` — checkpoint RAM/disk spill.
- Docs: `docs/plans/KVC_UNIFIED_BEST.md`, `docs/plans/KVC_SERVER_INTEGRATION.md`,
  `docs/plans/KVC_KERNEL_VERSION_LEDGER.md`, `docs/plans/KVC_RADIX_ADAPTATION.md`,
  `docs/plans/HARNESS_KVC_VALIDATION.md`.

### Adaptation matrix

| Different setup | What to change |
|---|---|
| NVIDIA/CUDA or other GPU | Replace `amd_mixed_dot` with target FP16->FP32 dot/MMA; generalize HIP include/hook; retune splits/tile/NQ; keep gate/fallback |
| Different model geometry | Kernel constants are Qwen4-specific (`kHD=256`, `kNH=16`, `kNKV=2`, group=8); template/generalize or let gate reject and fall back; recompute row/cell/page byte sizes |
| No sparse QSA/top-k | Skip mask compaction; pass `kv_rows`/physical ids directly; single dense path |
| No recurrent/hybrid state | Checkpoint/fork work is simpler or no-op; all KV can page-share |
| Non-GPU / CPU backend | Skip custom kernel; keep compact format, paging/radix, checkpoints, LRU/spill, QSA fixes as applicable |
| No paged/radix support yet | Implement §4-§6 first; they are backend-agnostic and give most of the memory/branching benefit |
