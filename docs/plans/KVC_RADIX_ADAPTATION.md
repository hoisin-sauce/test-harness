# Adapting the KVC prototype to the radix / COW KV cache

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


Status: design + verification (2026-12-22). Implementation lives in the isolated
`llama.cpp-kvc` tree and is tracked in `docs/plans/KVC_SERVER_INTEGRATION.md`; the server
q5_1/radix-prompt mismatch has been resolved as prompt/model copy-loop
sensitivity to batch-split numerics, not q5_1 KV storage corruption (see
section 10 resolution below).

## 1. What already exists in the repo

The radix work in `buildchain/llama.cpp-9b2` already provides most of the tree and
page-management machinery:

- `tools/server/server-context.h/.cpp`: multi-node token-hash radix tree over
  `server_tokens` (`server_tokens::hash_block_size = 64`), owners, LRU node budget
  (`LLAMA_SERVER_RADIX_MAX_NODES`), and `radix_lookup_locked()` for prefix matches.
- `src/llama-kv-cache.h/.cpp`: opt-in block table (`LLAMA_KV_BLOCK_TABLE=1`),
  page size `bt_page = 64` cells, logical page -> physical page maps
  (`bt_to_phys`, `bt_to_log`), per-physical-page refcount (`bt_refs`), used-cell
  counts (`bt_used`), on-demand physical allocation, `bt_share_page()`,
  `bt_cow_break()`, `bt_prepare_write()`, COW forks (`seq_cp_cow_try`), and
  physical row runs for state I/O (`bt_row_runs`, `bt_page_chunks`).
- `set_input_attn_mask()` (`src/llama-kv-cache.cpp:3035-3042`) already translates
  logical selected `kv_rows` to **physical rows** with `row_of()` when the block
  table is non-identity. The QSA/indexer pool paths do the same in
  `llama-memory-hybrid-idx.cpp` (`idx_row`, `attn_row`, `set_input_kpool`).
- `src/llama-kv-cache.cpp:1416-1450` (`bt_page_chunks`) defines the byte chunks
  copied by `bt_cow_break()`: today it assumes per-row K/V element layouts and
  a contiguous 64-row page per layer.

The KVC prototype (`buildchain/kvc_proto/`) stores compact rotated K/V rows in
flat `[kv_head][cell]` pools:

- K row: Q8_0 blocks, `head_dim=256` -> `8 * 34 = 272 B` per cell per KV head.
- V row: Q5_1 blocks -> `8 * 24 = 192 B` per cell per KV head.
- Per-cell pair: `464 B`; per 64-cell page: **29,696 B per KV head** (59,392 B
  for 2 KV heads), per layer. With ~40 Qwen4 layers, one 64-token page is
  ~2.38 MB compact vs ~5.24 MB at FP16 K/V (2.207x smaller).
- KVC1 per-(KV head, channel) reciprocal scales and FWHT-256 rotation are
  applied in the fused append path; packed bytes are already transformed and
  ready to share/COW as opaque page bytes.

## 2. Key observation: decode needs physical rows, not a new math path

The KVC decode kernel consumes an arbitrary `ids[]` list of selected rows and
already runs the optimized GQA/split-KV kernel on physical row indices. The
radix/block-table path already converts logical cells to physical rows in
`set_input_attn_mask()` before `ggml_flash_attn_ext_rows`/QSA sees them.

Therefore the **decode kernel math and GQA layout do not need to change** to
support radix sharing, as long as the KVC pool uses the same physical row
numbering as the block table (`row_of(strm, cell)`). For the standalone KVC
prototype the equivalent is an optional page-table indirection:

```
phys_cell = (page_table[logical_cell >> 6] << 6) | (logical_cell & 63)
```

A small prototype can either pass already-mapped physical ids (production
pattern, zero extra per-row work) or resolve with a page table once per selected
cell; the optimized 8-head GQA loop itself stays unchanged.

## 3. Proposed storage layout for paged KVC

Use 64-cell pages so radix nodes, block-table pages, and KVC pages are one
object:

```
k_page = 64
k_page_bytes = 64 * 272 = 17,408 B  (K, per KV head, per layer)
v_page_bytes = 64 * 192 = 12,288 B  (V, per KV head, per layer)
```

Keep rows contiguous inside each page; choose `[kv_head][phys_page][cell_in_page]`
(or `[phys_page][kv_head][cell_in_page]`) so a page is a contiguous byte range
for `bt_page_chunks`, COW copy, file/state I/O, and host eviction. Row stride
stays 272/192 B, so decode gathers and the GQA tiled loader are unchanged.

The block table's logical page map + `bt_refs` is reused as-is:

1. **Prefix hit / fork**: `bt_share_page(strm, lp_src, lp_dst)` increments
   `bt_refs[pp]` and points the destination logical page at the same physical
   page. No K8V5 bytes are copied or re-quantized.
2. **Append to exclusive page**: allocate a physical page when first written;
   apply `k_inv` + FWHT + Q8_0/Q5_1 append at the physical cell.
3. **Append to shared page**: call `bt_cow_break()` first. Its page-chunk copy
   copies the compact K/V page byte-for-byte (including all layers), then the
   append writes the new cell into the private page.
4. **Free**: `bt_free_lp()` drops the logical reference; the physical page is
   reclaimed only when `bt_refs` reaches 0. Existing LRU/live-eviction logic can
   back `bt_host[pp]` with the same compact page bytes.

KVC1 scales are small per-layer arrays (`2 * n_kv_heads * head_dim * 4 B`) and
are global to the KV head/channel; they do not need to be stored per page unless
later calibration becomes prefix-dependent. Rotation is already baked into the
stored K/V bytes.

## 4. Integration points in the llama.cpp fork

Minimal path to make the real server use compact rotated K/V with radix pages:

1. **Block-table chunk copy**: generalize `llama_kv_cache::bt_page_chunks()` for
   packed K/V tensors. For a Q8_0 K tensor of shape `[row_bytes, n_rows]` or a
   packed `[272 B * n_kv_heads]` row, a physical page chunk is
   `slot * 64 * row_bytes` with length `64 * row_bytes`; separate K and V chunks
   per layer and per KV head if stored in separate tensors/pools. `bt_cow_break`
   and live-eviction restore then copy exact compact bytes.
2. **Write path**: route the K/V write index tensor through `bt_prepare_write()`
   / physical `row_of()` (already threaded into `set_input_k_idxs` and
   `set_input_v_idxs`), then call the fused KVC append kernel instead of writing
   fp16 rows. The append kernel only needs the physical destination cell plus
   per-(kv_head,channel) `k_inv` and rotation flag; it can write directly into
   the packed page pool.
3. **Memory layer**: present the packed pools to the graph as a
   `llama_memory`/`llama_kv_cache_context` implementation whose attention K/V
   tensors are the packed page pools (or a custom op/backend bridge), while
   exposing the same `row_of`, `cell_of_row`, `block_table_enabled`, `seq_cp`,
   `seq_cp_cow`, state-I/O and live-eviction contracts to the server/radix tree.
   The existing QSA `kv_rows` selection can keep logical cell indices because
   `set_input_attn_mask` maps them to physical rows; the KVC attention kernel
   reads packed rows at those physical row numbers.
4. **Indexer / hybrid alignment**: Qwen4 has separate attention K/V, QSA
   indexer k-pool and recurrent/GDN state. Attention and indexer pages must stay
   aligned for selected row ids (existing code already maps both through their
   caches' `row_of`). Recurrent/GDN state is still per-sequence and must keep
   using checkpoint restore/replay on radix forks; it is not page-shareable.
5. **Partial forks / COW granularity**: radix nodes are 64-token blocks, so full
   blocks share pages directly. Partial forks whose boundary is not a multiple
   of 64 either fall back to shared-cell semantics until the boundary, or COW
   the boundary page before writing; the existing `bt_prepare_write()` (`bt_used`
   + `bt_refs > 1`) already gives the right predicate.

## 5. Standalone prototype probe (`buildchain/kvc_radix/`)

Before touching `llama.cpp-9b2`, the KVC prototype now includes a `--radix-probe`
mode (`buildchain/kvc_radix/kvc_attn.hip`, built with the normal
`build_kvc_proto.bat`). It models two radix branches with `PAGE=64`: 4 shared
prefix pages + 1 private tail page per branch (10 logical pages total), maps
selected logical ids to physical ids before the unchanged optimized decode
kernel, forces a COW page copy on branch 1, writes a new K8V5 token through
`kv_append_fused_kernel`, and checks:

- both branches' rotated/unrotated decode outputs against the CPU reference on
  the shared physical pages;
- branch 0's shared physical page bytes are byte-for-byte unchanged after COW;
- branch 1's COW page copy preserves every untouched slot byte-for-byte;
- branch 1's new-token K/V bytes match `ref_append_row` byte-for-byte;
- both branches decode correctly again after COW;
- logical vs physical page accounting and bytes saved per layer / 40 layers.

Expected probe geometry: 10 logical pages -> 6 physical pages before COW
(4 pages / 237,568 B saved per layer at 59,392 B/page) -> 7 physical pages after
COW (3 pages / 178,176 B saved per layer). The same probe is the template for a
mapped-id gather kernel measurement and later llama.cpp page-table plumbing. The
broader prototype design is:

- Fill a shared prefix of P 64-cell pages once; both branches point their
  logical page tables at the same physical pages (`refs++`).
- Append a distinct suffix to each branch into fresh physical pages; map selected
  logical ids through a page table to physical ids and run the unchanged
  optimized GQA decode kernel on both branches.
- Compare outputs against the flat unshared baseline; force a COW on one shared
  page (`bt_cow_break`-equivalent copy), write one branch's new cell, and verify
  the other branch's page bytes are unchanged and both decode outputs are
  correct.
- Report logical vs physical page counts, bytes saved per layer/model, and the
  decode latency difference (expected near zero because mapping happens before
  the kernel; any page-table lookup cost can be measured separately).
- Add a tiny mapped-id gather kernel (`phys_ids[i] = page_table[ids[i] >> 6]<<6 |
  (ids[i]&63)`) to measure the worst-case kernel-side indirection cost vs the
  production path where `set_input_attn_mask` already supplies physical rows.

## 6. Expected benefit and open risks

- **Benefit**: shared radix prefix pages are stored once in compact K8V5 form.
  For B branches sharing P 64-token pages over L layers, naive storage is
  `B * P * L * 59,392 B` (2 KV heads); radix sharing stores
  `P * L * 59,392 B` once plus private tails, saving `(B-1) * P * L * 59,392 B`
  plus the existing 2.207x compact-vs-FP16 saving. This compounds the server's
  existing radix prompt-token savings with the KVC memory improvement.
- **Risks**:
  - KVC pool must be page-contiguous per layer/KV head for `bt_cow_break` and
    live host eviction; separate KV-head pools must expose separate chunks or be
    interleaved per page.
  - Existing block-table/radix code assumes per-row K/V byte strides when
    building mask/row mappings; only byte-size/chunk helpers and packed-tensor
    plumbing need changing, not the row-to-cell logic.
  - `LLAMA_KV_BLOCK_TABLE` and live eviction are currently opt-in and noisy at
    ~0-5% overhead; KVC page pooling should be A/B'd with the same probes
    (`tools/_block_table_probe.py`, `_bt_cow_fork_probe.py`, `_radix_tree_probe.py`).
  - Recurrent/GDN state, QSA indexer k-pool, and MTP draft caches still need
    checkpoint/row-space handling; K8V5 radix sharing only covers full-attention
    KV pages.
  - Quality of KVC1+rotation is still only parity-tested against the CPU
    reference in the standalone prototype; NIAH/KL testing is unchanged by
    adding radix sharing because sharing does not alter stored values.

## 7. Verified standalone radix/COW probe (2026-12-22, gpuq job `job-91d8297a`)

After fixing the CLI dispatch order (so `--radix-probe` runs without also
passing `--verify`/`--bench`), the standalone probe passed on the RX 9060 XT:

```json
{"radix_probe_start": {"page_cells": 64, "prefix_pages": 4, "logical_pages": 10,
  "physical_pages_before_cow": 6, "physical_pages_after_cow": 7,
  "bytes_per_page_one_layer": 59392}}
{"radix_probe": "unrotated", "b0_before": true, "b1_before": true,
  "shared_page_unchanged": true, "cow_copy_unchanged": true,
  "cow_append_bytes_match": true, "b0_after": true, "b1_after": true, "ok": true}
{"radix_probe": "rotated", "b0_before": true, "b1_before": true,
  "shared_page_unchanged": true, "cow_copy_unchanged": true,
  "cow_append_bytes_match": true, "b0_after": true, "b1_after": true, "ok": true}
```

Accounting: 10 logical 64-cell pages map to 6 physical pages before COW
(4 pages / 237,568 B saved per layer) and 7 after one shared page is COW-broken
(3 pages / 178,176 B saved per layer); over 40 layers the savings are
9,502,720 B before COW and 7,127,040 B after COW (for these two branches). Both
unrotated and rotated paths verified: branch 0's shared page was byte-unchanged,
branch 1's COW copy was byte-exact, the new appended token matched the CPU
`ref_append_row` K/V bytes, and both branches' decode outputs matched the CPU
reference before and after COW. Raw output is saved at
`buildchain/kvc_radix/probe_results.jsonl`.

## 8. Important integration finding: existing llama.cpp compact quantized KV + rotation + block table

A closer read of `llama.cpp-9b2` shows that most of the low-level storage
plumbing for KVC compact pages already exists in the server path when the KV
cache uses ggml quantized types with flash attention:

- **Row layouts match KVC exactly.** With `-fa on -ctk q8_0 -ctv q5_1`,
  `llama_kv_cache` allocates K as `[n_embd_k_gqa=512, kv_rows]` Q8_0 and V as
  `[n_embd_v_gqa=512, kv_rows]` Q5_1. For Qwen4 geometry (`head_dim=256`,
  2 KV heads) one cell is 16 Q8_0 blocks (16 x 34 = **544 B** K) and 16 Q5_1
  blocks (16 x 24 = **384 B** V), i.e. 464 B per KV head and **928 B per cell**,
  identical to the KVC prototype's compact byte layout (only the per-cell row
  interleaves the two KV heads; the prototype stores `[kv_head][cell]` pools,
  which the decode kernel can adapt to with strided head rows).
- **Rotation is already wired.** When `model.attn_rot` is enabled (default) and
  the cache type is quantized, `llama_kv_cache` creates Hadamard rotation
  matrices (`n_rot_k = 256` for Qwen4 head_dim=256; `n_rot_v = 64` currently)
  and `llama-graph.cpp` applies `llama_mul_mat_hadamard` to Q/K/V on write and
  to the output, matching the prototype's orthonormal FWHT concept.
- **Flash attention supports both types.** `ggml_cuda_fattn_kv_type_supported`
  lists `GGML_TYPE_Q8_0` and `GGML_TYPE_Q5_1`; quantized V auto-enables flash
  attention in `llama-context.cpp` and the vec/tile kernels read quantized K/V
  in place.
- **Block-table page chunks already handle these rows.** For flash attention
  (`v_trans == false`), `llama_kv_cache::bt_page_chunks()` uses
  `ggml_row_size(type, n_embd_k_gqa)` / `ggml_row_size(type, n_embd_v_gqa)` and
  copies `slot * bt_page * row_bytes` chunks. A 64-row page is therefore
  **34,816 B K + 24,576 B V = 59,392 B per layer**, exactly the KVC page bytes.
  `bt_share_page`, `bt_cow_break`, live eviction/restore, state I/O and the
  radix/server context API are byte-opaque over these chunks already.

So the radix/COW page-sharing layer does **not** need a new packed-tensor chunk
copier for the compact `Q8_0` K / `Q5_1` V layout; it is already byte-compatible.
What remains for full KVC1-parity integration is:

1. **KVC1 per-channel Q/K scaling**: extend the optional `k_cache_s`/`v_cache_s`
   model tensors from scalar `{1}` to per-(KV-head, channel) scales (shape
   `n_embd_k_gqa`), and teach the graph to apply `q_scale` per query-head group
   and reciprocal `k_inv` to K before write (V needs no KVC1 scale). The current
   FP8-cache scaling path in `llama-model.cpp`/`llama-graph.cpp` is the hook.
2. **Fused append kernel**: replace the graph's rotate + `ggml_set_rows`
   quantization path with `kv_append_fused_kernel` if it wins in-server, or keep
   the graph path; V rotation extent (256 vs current 64) should be A/B'd.
3. **Fast decode kernel**: port the GQA-fused split-KV decode path into the
   flash-attn/QSA decode dispatch for `Q8_0 K + Q5_1 V` (the standalone prototype
   measured 30-105 us/layer for 512-8192 selected cells with cold L2), and adapt
   its per-cell row stride to the existing interleaved 544 B/384 B rows.
4. **Server validation probe**: `tools/_kvc_radix_server_probe.py` (queued) runs
   `q8_0/q8_0 bt=0` vs `q8_0/q5_1 bt=0` vs `q8_0/q5_1 bt=1 COW` with radix
   contexts and fork/completion output comparison, capturing KV buffer size,
   block-table/COW log events and radix shared-token accounting.
5. **Quality**: NIAH/KL/recall comparison of `q8_0/q5_1` + rotation (+ KVC1
   sidecar scaling) vs q8/q8/f16 under the radix fork workload.

## 9. Mapped-id / COW timing benchmark (gpuq job `job-746b9293`, updated probe)

The updated `kvc_radix --radix-probe` measured, for 320 logical ids (5 logical
pages of 64 cells), 30 freshly synchronized iterations on the RX 9060 XT:

| measurement | value |
|---|---:|
| decode with pre-mapped physical ids (production `set_input_attn_mask()` path) | 21.227 us |
| GPU logical->physical gather kernel (`kvc_map_ids_kernel`) alone | 2.385 us |
| gather kernel + decode (worst-case extra-launch indirection) | 22.213 us |
| indirection delta / % of decode | +0.986 us / +4.65% |
| COW copy of one 64-cell page (59,392 B, both KV heads, K+V) | 7.267 us |
| full clone of 4 shared prefix pages (4 x 59,392 B) | 12.656 us |

Correctness/accounting remained `failures=0` for both unrotated and rotated:
10 logical pages -> 6 physical before COW -> 7 after COW; shared page unchanged,
COW copy byte-exact, new appended token byte-exact, branch outputs before/after
match CPU reference. The ~5% gather+kernel delta is an upper bound for
worst-case device-side mapping; production llama.cpp already supplies physical
rows from `set_input_attn_mask()`, so its decode path pays no extra kernel.

## 10. Server probe: compact Q8_0 K / Q5_1 V + radix/block-table COW

`tools/_kvc_radix_server_probe.py` (gpuq job `job-82a85317`, 45 s, output
`buildchain/kvc_radix_server_probe.json`) exercised the existing radix server
bundle with three arms (1,224-token shared prefix + 3 branches, no MTP):

| arm | load | radix creates `prompt_n` | fork c0 -> c0_fork | c0 vs fork output | log evidence |
|---|---:|---|---:|---|---|
| `q8_0 / q8_0`, block table off | ok | 1224, 260, 260 | 0.001 s, shared_tokens 1224 | **equal** | 23 radix nodes, 2 hits, 1928 shared tokens |
| `q8_0 / q5_1`, block table off | ok (~5.6 s) | 1224, 260, 260 | 0.001 s | **not equal** | same radix accounting |
| `q8_0 / q5_1`, block table + COW on | ok (~5.6 s) | 1224, 260, 260 | 0.001 s | **not equal** | COW fork logs: 20 pages (`lp_src` 0..19 -> `lp_dst` 60..79, refs 4/2; final partial page 8 cells) |

Findings:

- The server accepts `-ctk q8_0 -ctv q5_1` with `-fa on` and the block-table
  page/COW machinery runs on these compact rows: fork is ~1 ms, `prompt_n` is
  only the 260-token branch suffix after radix hit, and COW fork page sharing is
  logged exactly as expected.
- **Block-table/COW is not the cause of the output mismatch:** `q8_0/q5_1`
  with the block table **off** also differs between c0 and its fork. The mismatch
  is therefore in the quantized-V flash-attention / hybrid recurrent replay path
  (or generic sampled-output comparison), not in KVC COW. It must be resolved
  (and quality NIAH/KL tested) before claiming `q8_0/q5_1`+radix correctness.
- `q8_0/q8_0` with the same radix/block-table code is deterministic and equal.
- The compact page byte size and COW copying path are confirmed compatible with
  KVC's 59,392 B/page layout; the remaining integration gaps are KVC1 per-channel
  scaling and optional fast decode/append kernel port. The q5_1 parity concern
  above was resolved as no storage/read corruption (see resolution below).

### Root-cause lead (from the probe log)

The `q8_0/q5_1` server log contains:

```
W ggml_cuda_flash_attn_ext_vec: no FlashAttention vector kernel compiled for
K/V types q8_0-q5_1, converting K and V to f16 instead (slow). Add
"q8_0-q5_1" to GGML_CUDA_FA_QUANTS to compile it.
```

The radix bundle's `build-hip-9b2-mmq` configuration had
`GGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3`,
so `q8_0/q5_1` never reached a native vector kernel. The fallback calls
`ggml_get_to_fp16_rows_cuda(type)`, which in `ggml-cuda/convert.cu` supports
only `Q8_0`; for `Q5_1` V it falls back to `ggml_get_to_fp16_cuda` over the
whole `V` tensor (`ggml_nelements(V)`) on every attention call. This explains
both the ~5.6 s load/run slowness and a plausible source of the fork-output
mismatch (the fallback conversion runs on the full tensor while `kv_rows`/
radix fork supplies physical row indices). A clean test is a server bundle built
with `-DGGML_CUDA_FA_QUANTS=...;q8_0-q5_1;...` so both K and V stay in their
native quantized vector path. The CPU-only build of
`buildchain/build-hip-kvc-q51` (reusing the `build-hip-9b2-mmq` object tree)
completed (`BUILD_OK`, `bin/ggml-hip.dll` rebuilt with
`GGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;q8_0-q5_1;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3`).
The probe against that bundle completed as gpuq job `job-1db7f0ee`
(`kvc-q51-probe`, output `buildchain/kvc_q51_probe.json`). Results:

- `q8_0/q8_0 bt=0`: fork output equal, but **not semantically correct**: c0's
  prompt is TAIL(alpha) while its output is `"Branch beta: this branch keeps
  its own constraints, notes and merge target."` - the exact phrase from c1's
  beta tail. c1 itself echoes the suffix. The probe only checked c0==fork
  determinism, not expected branch.
- `q8_0/q5_1 bt=0`: c0 vs fork **equal** (deterministic), but all three
  completions echo the suffix instead of answering.
- `q8_0/q5_1 bt=1 COW`: c0 vs fork **equal**; COW page logs (`lp_src 14..19 ->
  lp_dst 74..79`, refs 4/2) and radix accounting normal, but same echo output.
- Re-examination of the fixed probes (`job-e05a2612`, `job-8015d98a`) shows the
  same c0==fork equality only proves determinism; the q8_0/q8_0 c0 beta output
  for an alpha prompt means the radix/context probe already has a semantic
  contamination/state issue even without q5_1.

So compiling `q8_0-q5_1` removes the radix/fork nondeterminism, but the native
q5_1 vector kernel (or its interaction with Hadamard-rotated V) is not yet
quality-correct. The gated `GGML_KVC_ATTN=1` server check (`job-08039a94`)
compares q5_1 off vs the custom KVC decode kernel and will distinguish the
generic vector path from our K8V5 kernel. As a diagnostic fix in the isolated
`llama.cpp-kvc` copy, `dequantize_V_q5_1` now assembles `q`/`qh` with explicit
byte loads instead of aliased `ggml_cuda_memcpy_1<ne>` casts (removing
alignment/aliasing UB); `build-hip-kvc-opt` rebuilt `BUILD_OK`. The first
server check (`job-08039a94`) then produced coherent off/on answers (long
record extraction exactly equal), so the fixed generic q5_1 path no longer
echoes suffixes in normal decode. The radix fork/COW probes completed:

- `job-e05a2612` (`kvc_q51_fixed_probe.json`, fixed generic path) and
  `job-8015d98a` (`kvc_radix_kvcopt_probe.json`, custom KVC kernel) both report
  c0 == c0_fork in bt0 and bt1 COW arms, with normal COW page logs
  (`lp_src 12..19 -> lp_dst 72..79`, refs 4/2) and normal radix accounting.
- The custom kernel dispatched on the compacted QSA path (`n_ids=1283 mask=0`).
- Both fixed-generic and custom-kernel q5_1 arms still echo the suffix on the
  radix prompt, while normal server-check prompts are coherent and long record
  extraction is exact.
- The earlier interpretation "q8_0 is correct, q5_1 is a quality regression" was
  wrong: q8_0 c0 answers beta for an alpha prompt, so the probe has a baseline
  semantic mismatch independent of q5_1 and the KVC kernel.
- Introduction point: all `/contexts`/radix/fork code is uncommitted work added
  to `llama.cpp-9b2` on 2026-12-21 (absent from the Dec-12 `llama.cpp-latest`
  tree and from base commit 9b2d8001). The earliest saved artifact already
  showing the wrong output is `radix_tree_probe.json` (2026-12-21 02:22):
  `off0` was created with `radix=False` and `TAILS[0]` (alpha), yet its
  completion returned `"Branch beta: ..."`. That means the radix prefix index
  itself is not required to reproduce it; the issue was present during the
  Phase 1-4 context lifecycle work and was missed because the probes checked
  c0==fork equality / HTTP 200, not the expected branch answer.
- Likely areas are the contexts/suffix API, slot/prompt or hybrid multi-sequence
  state, or partial radix fork sharing; fresh-server prompt comparison
  (`job-19534d87`, expanded to fresh-server cases) remains queued to isolate
  normal completion vs single-context API vs multi-context/fork.

### Resolution of the q5_1 / radix-prompt echo (2026-12-22)

The queued follow-ups completed (`kvc_reuse_probe.json` job-57eb0753,
`kvc_reuse_probe2.json` job-cd7c9f13, `kvc_fork_probe3.json` job-25ea1ac9,
`kvc_state_compare4.json` job-502c551c). Key findings:

1. **Probe setup confound found.** The server defaults to `n_ctx_checkpoints = 32`
   and `checkpoint_min_step = 8192`, so omitting `--ctx-checkpoints` does not
   disable prompt splitting: the server still breaks at the near-end offsets
   `4 + n_ubatch` and `4` (e.g. a 593-token prompt was processed as batches
   `333, 256, 4`). Probe2 also omitted `--kv-unified`, giving per-slot context
   32768 and `QSA_LOCAL=0`. True single-batch testing requires
   `--ctx-checkpoints 0` (and `--kv-unified` to match the original layout).
2. **Aligned prefix reuse is byte-identical to full evaluation.** With
   `--kv-unified --ctx-checkpoints 0` and slot-state save/compare:
   - `q8_0 / q5_1`, contrived 1236-token prompt, full eval vs prefix cut at 1024
     (same ubatch decomposition `4x256 + 212`): identical 81,056,048-byte state
     file, same SHA-256 `10833ab7...`, **0 differing bytes**.
   - `q8_0 / q8_0`, same prompt/cut: identical 83,033,648-byte state, 0 diffs.
   - `q8_0 / q5_1`, retrieval prompt (1450 tokens), full eval vs cut at 1280:
     identical 83,635,176-byte state, 0 diffs.
   - `q8_0 / q5_1`, same contrived prompt, full eval vs **unaligned** cut at
     1224 (prefix ends in a 200-token ubatch instead of sharing full 212-token
     ubatch with suffix): **53,371,775 of 81,056,048 bytes differ** (first diff
     offset 700,528). The non-aligned split changes FP accumulation order in
     matmuls/attention/recurrent layers, altering cached KV and state bytes.
3. **The repeated text is a greedy copy loop, not q5_1 corruption.** The
   contrived test prompt ends in an instruction-like suffix; greedy
   `temperature=0/top_k=1` decoding copies that suffix (12 tokens) and starts
   repeating it (`...which branch is this?\n\nAnswer with one...`), or copies
   another prompt line (`The beta reviewer...`, `Question: ... naming alpha.`).
   The same prompt flips between such copy outputs for `q8_0/q8_0` too
   (`normal`, `-ub 12`, reuse cut variants), and partial-fork `c1` gives
   `The beta reviewer...` in probe3 while solo/full/reuse give the suffix echo.
   All of these are prompt-sentence copies, not semantic branch answers.
4. **Output parity with rebuilt binary (`kvc_reuse_probe2b.json`, job-881923af,
   `--kv-unified --ctx-checkpoints 0`):** aligned reuse output equals full
   evaluation on the retrieval prompt for both `q8_0/q5_1` and `q8_0/q8_0`, and
   on both contrived beta/alpha prompts for `q8_0/q5_1`. The retrieval prompt
   answers `ALPHA-0003` correctly in all modes; unaligned cuts can change
   wording or flip the contrived prompt between copy attractors.
5. **Conclusion:** `q8_0/q5_1` KV write/read and prefix reuse are byte-exact
   when the prefill ubatch decomposition matches. The earlier "q5_1 radix echo"
   was a model copy-loop attractor selected by small numerical differences from
   different prompt/checkpoint/ubatch splitting (amplified by q5_1 V rounding
   vs q8_0/f16 on this fragile prompt), not a KVC/q5_1 storage bug. Do not
   classify these probe outputs as quality failures; use a non-degenerate
   retrieval/instruction prompt and `--ctx-checkpoints 0` for reuse parity tests.

## Branch prefill at zero shared-prefix cost (2026-12-22)

Unified kernel build `build-hip-kvc-opt` (`docs/plans/KVC_UNIFIED_BEST.md`) adds:

- **Radix tail checkpoints**: when the radix/context API is used (or
  `checkpoint_min_step <= 1024`), the final `4 + n_ubatch` batch is split at
  64-token radix block boundaries so every tail radix prefix depth has an exact
  recurrent checkpoint. `LLAMA_RADIX_TAIL_CKPT=0` disables.
- **Fork-boundary checkpoint**: a partial fork that replays a gap splits the
  replay batch at the requested aligned boundary, so the first fork captures an
  exact checkpoint there for all later forks at that depth.
- Evidence (`kvc_best_probe.json`, job `ddf8d1f2`, 1,224-token prompt, radix
  prefix 1,088): tail-on first and second forks both `checkpoint=1088`,
  `prompt_n=136`, `shared_tokens=1088`, radix `shared_tokens=2176`,
  `fork_failures=0`; tail-off first fork `checkpoint=964`, `prompt_n=260`, then
  second fork `checkpoint=1088`, `prompt_n=136`. Same result with
  `LLAMA_KV_BLOCK_TABLE=1`. Base prompt_n remains 1,224; tail checkpoints add
  ~0.17 s of 63 MiB checkpoint capture to the base create in this probe.
