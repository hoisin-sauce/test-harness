# Plan + execution: less static token-context handling on llama-server

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


## Goal
Move from “one static prompt array per slot, client resends full context and
full-prompt forks only” to named token-context handles with shared-prefix KV,
so long-scope tasks can branch implementation/thinking contexts cheaply.

## Phased plan

### Phase 0 — Shared-prefix fork primitive (done)
- Add `POST /slots/{dst}?action=fork` (`{"from": src_slot}`) to llama-server.
- Clone prompt metadata/checkpoints, call `llama_memory_seq_cp(src, dst)`.
- With `--kv-unified`, attention + QSA-indexer KV cells are shared by
  sequence-id membership (`seq_cp` same-stream fast path); recurrent state is
  restored from cloned checkpoint. Partial hybrid forks rejected.
- Build fork-enabled bundle `buildchain/build-hip-radix-bundle`.

### Phase 1 — Named token-context handles + suffix-only completions (done)
- Add `POST /slots/{slot}?action=context_create`:
  `{"context_id": "...", "prompt": "..."}`.
  Tokenizes prompt once, primes the slot with `n_predict=0`, stores
  `{slot, server_tokens}` in a server-side context table.
- Extend `POST /slots/{dst}?action=fork` to accept
  `{"from_context": "base", "context_id": "branchN"}`; forks the template
  slot and binds a new context handle to the target slot.
- Extend raw `/completion`: if `context_id` + `suffix` are supplied, the server
  concatenates the stored context tokens with tokenized suffix tokens and
  sends only the suffix; no full context text/tokenization from the client.
- Python client helpers in `longscope_twoagent.py`:
  `context_create`, `context_fork`, `post_context_suffix`, `slot_fork`.
- GUI/plan notes updated; API documented in `docs/plans/RADIX_PREFIX_CACHE.md`.

### Phase 2 — Context lifecycle / dynamic slots (done prototype 2026-12-21)
- Added `GET /contexts` and `POST /contexts` (`action = create | fork | delete | list`).
- Context manager fields: `context_id, slot, spilled, file, parent, n_tokens, last_used`.
- Dynamic slot leasing: `choose_context_slot()` picks an unassigned slot; if all
  8 slots are assigned to live contexts it saves the LRU context via
  `SLOT_SAVE`, erases its slot, marks it spilled, and reuses the slot.
- `ensure_context_slot()` restores a spilled context via `SLOT_RESTORE` before
  serving `/completion` with `context_id`; contexts no longer have to stay on a
  fixed slot (up to 8 live slots, additional contexts spilled to
  `buildchain/slot_cache/ctx_<id>.bin`).
- `/completion` with `context_id` + `suffix` calls `ensure_context_slot()`.
- Client helpers: `contexts_list`, `context_create_managed`,
  `context_fork_managed`, `context_delete`.
- Limitation found in benchmark: hybrid context snapshots currently include
  large checkpoints (165–415 MB per spilled context at 42–261 tokens), so spill
  is correct but disk/RAM-heavy; checkpoint trimming/compression is the next
  optimization.

### Phase 3 — Partial fork at arbitrary positions (done 2026-12-21, probe `job-3acd89ff`)
- For attention/QSA-indexer cache: `seq_cp(src, dst, 0, p)` range sharing
  (`llama_memory_hybrid_idx::seq_cp` partial path; QSA k-pool aligned to a
  multiple of 4 cells in `server_slot::fork_prompt_from`).
- For hybrid recurrent state: restore nearest checkpoint <= aligned p from
  the source slot's checkpoint list (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`),
  then replay only the gap on the first suffix request.
- Fork draft/MTP state alongside main state (checkpoint `data_spec`).
- Periodic checkpoint capture during prompt prefill: `--checkpoint-min-step N`
  splits long prompt batches every N tokens and the checkpoint spacing
  condition uses `>=`, so a checkpoint exists at every N-token boundary.
  `--ctx-checkpoints` still caps retained checkpoints per slot.
- Client helpers: `context_fork(..., n_tokens=...)` and
  `context_fork_managed(..., n_tokens=...)`.
- Live probe: 145-token prompt, partial forks at 64/100/128/150/200 tokens all
  HTTP 200; each restored its nearest aligned checkpoint (64->64, 100->64,
  128->128, 150/200->128) and suffix completions succeeded (`prompt_n` 13-50
  in ~0.22-0.25s each).

### Phase 4 — Dynamic recurrent row pool / block-table kernels / radix tree

#### Phase 4a — Multi-node token-hash radix prefix index (done 2026-12-21, probe `job-a07bb649`)
- Server-side radix tree over `server_tokens` chained SHA-256 prefix hashes
  (one node per 64-token block): node = `{hash, parent, depth, children,
  owners, last_used, hits}`. Nodes are created for each context's full blocks
  on `POST /contexts create` / `fork`, and owners are removed (with leaf
  pruning) on delete.
- `POST /contexts create` becomes prefix-aware by default: `radix_lookup_locked`
  finds the deepest cached prefix with a live/spilled owner context, ensures
  the owner slot (restoring it if spilled), forks the owner into a leased slot
  with `n_tokens = matched depth` (partial fork shares up to the nearest
  checkpoint and the completion task replays only the remainder), then
  evaluates only the tail. Pass `"radix": false` to force a full prefill.
- LRU node budget (`LLAMA_SERVER_RADIX_MAX_NODES`, default 65536): when
  exceeded, least-recently-used leaf nodes are evicted; internal nodes are
  never orphaned. Node `last_used` is refreshed on lookup hits.
- Metrics in `GET /contexts` and `POST /contexts {"action":"list"}` under
  `"radix"`: `nodes, leaves, branches, max_depth, max_nodes, lookups, hits,
  misses, shared_tokens, evictions, fork_failures, spills, restores,
  node_hits`. `POST /contexts create` also returns `timings`, `prompt_n`,
  `forked_from`, `radix_prefix_tokens`, `shared_tokens`.
- Client helpers: `contexts_list` returns `radix`; `context_create_managed(...,
  use_radix=False)` opts out for A/B runs and surfaces the new fields.

#### Phase 4b-1 — Extra recurrent rows for parked contexts (done 2026-12-21, probes `job-ce6ade47`, `job-fb2ba076`)
- `LLAMA_CTX_SEQ_MAX=N` (unified KV only) raises `cparams.n_seq_max` above
  `n_parallel` in `common_context_params_to_llama`; recurrent cache rows, KV
  seq-id bitsets, output rows (`server_output_limits`,
  `common_base_params_to_speculative`) and spec init `n_seq` scale to N.
- Context manager now has two resident tiers: attached (slot id = seq id, as
  before) and parked (extra seq id `n_parallel .. N-1`, no slot). Parking
  copies the slot prompt metadata into the main-loop
  `parked_contexts[seq]` record and moves target cache state with
  `llama_memory_seq_cp(slot.id, seq)` + `seq_rm(slot.id)` (zero-copy cell
  sharing, recurrent tail refcount); draft state is saved with
  `llama_state_seq_get_data_ext(ctx_dft, ...)` and speculative state with
  `common_speculative_get_state`.
- New main-loop tasks: `SERVER_TASK_TYPE_CONTEXT_PARK`,
  `SERVER_TASK_TYPE_CONTEXT_ATTACH`, `SERVER_TASK_TYPE_CONTEXT_DROP`
  (`POST /contexts` handlers wait on them).
- `choose_context_slot` parks the LRU attached context into a free parked seq
  (when one is free) before falling back to SLOT_SAVE disk spill;
  `ensure_context_slot` attaches a parked context into a freed slot; delete
  drops parked cache state without touching disk.
- `K = N - n_parallel` parked seq capacity; live capacity is `n_parallel + K`.
  A swap while all slots are attached needs one free parked seq; use
  `N = n_parallel + desired_parked + 1` to avoid a disk spill during accesses.
- `GET /contexts` adds `"context_pool": {parked_seq_base,
  parked_seq_capacity, parked, parks, attaches}` and per-context `"parked"`,
  `"parked_seq"`. Client: `contexts_list` returns `context_pool`.
- Benchmark (`job-ce6ade47`, 12 contexts, 1,224-token prompt, radix on,
  `--ctx-checkpoints 12 --checkpoint-min-step 512`, 8 slots):
  - Baseline (no extra seq ids): 8 attached + 4 spilled; spill files
    348-430 MB each; completions on the 4 spilled oldest contexts took
    1.187 / 1.454 / 1.550 / 1.818 s (6.009 s total, includes disk restore
    and a victim spill per access).
  - Parked (`LLAMA_CTX_SEQ_MAX=13`, 5 extra seq ids): 8 attached + 4 parked,
    zero spills and zero spill files; the same completions took
    0.336 / 0.408 / 0.385 / 0.380 s (1.509 s total) -> **3.98x faster**;
    `prompt_n=12`, `cache_n=1224` in both arms; after accesses
    `parks=8, attaches=4`, radix `spills=0, restores=0`.
  - Create wall for the 12 contexts: 12.145 s baseline -> 10.434 s parked
    (no disk spills during creation).
- Correctness: `job-fb2ba076` sanity prompt ("What is 2 + 2?") gives the same
  greedy "4" for fresh, spilled/restored and parked/attached contexts. On the
  1,224-token prompt greedy text is not token-identical between cache paths
  (near-tie argmax flips after k-pool re-pooling) while `prompt_n`/`cache_n`
  match; semantic equivalence is verified on confident prompts.

#### Phase 4b-2a — Host-RAM archive for overflow contexts (CPU spill, done 2026-12-21, probe `job-03410197`)
- When all slots are attached and no parked seq id is free, `choose_context_slot`
  now archives the LRU attached context to host RAM instead of writing a
  `ctx_<id>.bin` slot file (`LLAMA_CTX_HOST_ARCHIVE=0` restores disk-spill
  behavior for A/B). New main-loop tasks: `SERVER_TASK_TYPE_CONTEXT_ARCHIVE`
  (captures prompt + target `llama_state_seq_get_data_ext`, draft state and
  speculative state into `archived_contexts[key]`, then clears the slot seq)
  and `SERVER_TASK_TYPE_CONTEXT_UNARCHIVE` (restores the bytes into a leased
  slot, checks draft state, reinstates prompt/checkpoints). No checkpoints are
  serialized: prompt checkpoints stay in the `server_prompt`.
- `ensure_context_slot` unarchives transparently before `/completion`;
  `delete` drops the RAM record. `GET /contexts` adds per-context `"archived"`,
  `"archived_bytes"` and pool fields `archived, archives, unarchives,
  archive_bytes, host_archive`.
- `LLAMA_CTX_SEQ_MAX` and host archiving are independent tiers: with N=13
  (`K=5` parked seqs) 12 contexts stay parked with 0 archives; with N=9
  (`K=1`) 12 contexts are 8 attached + 1 parked + 3 host-archived.
- Benchmark (`job-03410197`, 12 contexts, 1,224-token prompt, radix on,
  `--ctx-checkpoints 12 --checkpoint-min-step 512`, 8 slots, same suffix):

| Arm | State after creates | Disk files | 4 completions (c0..c3) | Create wall |
|---|---|---|---:|---:|
| disk (4b-1 baseline, `LLAMA_CTX_HOST_ARCHIVE=0`) | 8 attached + 4 spilled | 348-430 MB each | 5.383s | 12.134s |
| parked (`LLAMA_CTX_SEQ_MAX=13`) | 8 attached + 4 parked | none | 1.460s | 10.369s |
| archive_k0 (host archive only, K=0) | 8 attached + 4 archived | none | 1.842s | 10.053s |
| archive_k1 (`LLAMA_CTX_SEQ_MAX=9`, K=1) | 8 attached + 1 parked + 3 archived | none | 1.811s | 10.168s |

  - Host archive is **2.92x faster than disk spill** (5.383s -> 1.842s) with
    zero extra recurrent rows/seq ids; `archive_bytes` after the accesses is
    408 MB for 4 archived contexts (~102 MB each, no checkpoints serialized).
  - `archive_k1` needs `parked_seq_capacity=1` and keeps 3 archived
    (306 MB), 1.811s total: **2.97x faster** than disk with only one extra
    recurrent row.
  - `prompt_n=12`, `cache_n=1224` in all arms; zero `ctx_*.bin` files in all
    non-disk arms; sanity (`sanity_archive`): archived "2 + 2" context
    unarchives and answers `"4\n\nQ: What is"`, `prompt_n=1`, 0.282s.
  - Probe: `tools/_host_archive_probe.py`, results
    `buildchain/host_archive_probe.json`.

#### Phase 4b-2b-1 — Recurrent row pool decoupled from `n_seq_max` + per-row host eviction (done 2026-12-21, probe `job-f5c20501`)
- `llama_memory_recurrent`: per-sequence tail metadata moved out of the cell
  pool into `seq_tail` (size `n_seq_max`), so `mem_size` (GPU rows) no longer
  has to equal `n_seq_max` (sequence ids). Model memory creation reads
  `LLAMA_CTX_RS_ROWS=R` (`1 <= R < n_seq_max`) for the recurrent row count;
  graph reservation caps `n_seqs` to R (`graph_reserve_n_seqs`).
- Per-row spill: `seq_recurrent_spill(seq)` serializes one sequence's
  recurrent state into host RAM (`seq_spilled` map) and frees its GPU row;
  `seq_recurrent_restore(seq)` loads it back into a free row through the
  existing recurrent `state_read` path; `seq_recurrent_drop` discards it.
  Exposed via new memory virtuals and C API:
  `llama_memory_seq_recurrent_spill/restore/spilled/drop`.
- Server: `PARKED_RS_HOT_ROWS = max(0, R - n_parallel)`. The PARK task calls
  `spill_parked_recurrent_if_needed()` after moving a context to a parked seq
  id (LRU resident parked rows are spilled until within budget); the ATTACH
  task restores a spilled row before `seq_cp(seq -> slot.id)`; delete drops
  the spilled bytes. Spill/restore is logged as
  `parked recurrent row spilled/restored: seq=...`.
- Benchmark (`job-f5c20501`, 12 contexts, 1,224-token prompt, radix on,
  `--ctx-checkpoints 12 --checkpoint-min-step 512`, 8 slots; N=14 seq ids):

| Arm | GPU recurrent rows | Parked state after creates | Row spills/restores (create + 4 completions) | 4 completions | Create wall |
|---|---:|---|---:|---:|---:|
| parked_4b1 (`LLAMA_CTX_SEQ_MAX=14`) | 14 | 4 resident | 0 / 0 | 1.503s | 10.478s |
| **row_spill_9** (N=14, `LLAMA_CTX_RS_ROWS=9`) | **9** | 1 resident + 3 host-spilled | 3+7 / 0+4 | **1.605s** | 10.525s |
| **row_spill_8** (N=14, `LLAMA_CTX_RS_ROWS=8`) | **8** | 0 resident + 4 host-spilled | 4+8 / 0+4 | **1.645s** | 10.345s |

  - 12 live contexts (8 attached + 4 parked) stay disk-free with **5 fewer
    GPU recurrent rows** (9 vs 14) at **+0.10s** over 4 access cycles
    (1.605s vs 1.503s, ~25ms per row spill+restore); with rows=8 (6 fewer
    rows) overhead is +0.14s (1.645s).
  - `prompt_n=12`, `cache_n=1224` in all arms; zero spill/archive files;
    `pool_after_comp` shows `parked=4, parks=8, attaches=4, archived=0`.
  - Sanity (`spec` off, N=9, `LLAMA_CTX_RS_ROWS=8`): "2 + 2" context is
    parked with its row spilled (1 spill, 1 restore), unarchives on access and
    answers `"4\n\nWhat is the square"` (`prompt_n=1`, 0.197s).
  - Probe: `tools/_row_spill_probe.py`, results `buildchain/row_spill_probe.json`
    and log `buildchain/row_spill_probe.log`.

#### Phase 4b-2b-2a — Refcounted page store for archived context state (done, gated opt-in 2026-12-21, probe `job-2a060510`)
- Host-archived context state (`data_tgt`, `data_dft`) is no longer kept as
  one flat blob per context. `server_context_impl` now splits each blob into
  64 KiB pages stored in a content-addressed `archive_pages` map
  (`{data, refs}`) with an `archive_page_index` (64-bit hash bucket + exact
  byte compare, FNV-1a block hash). Archived contexts keep a page-id table
  (`tgt_pages`, `dft_pages`, sizes) plus the small speculative bytes and the
  prompt/checkpoints (shared_ptr) - a page-table over refcounted COW pages.
- On archive, identical pages (shared prefix cells from radix forks serialize
  to identical leading page bytes) are referenced again (`refs++`) instead of
  copied. On unarchive, the blob is rebuilt from the page table and restored
  with `llama_state_seq_set_data_ext`; pages dropping to refcount 0 are freed.
  Delete/drop releases the page references. `n_aux` was added to
  `server_task_result_slot_save_load` to report unique bytes added/freed.
- `GET /contexts` pool fields: `archive_bytes` (logical bytes of archived
  contexts), `archive_unique_bytes` (unique page bytes in RAM),
  `archive_saved_bytes`, `archive_page_size`.
- Benchmark (`job-2a060510`, 12 contexts, 1,224-token prompt, radix on,
  `--ctx-checkpoints 12 --checkpoint-min-step 512`, 8 slots):

| Arm | State after accesses | Logical archive | Unique pages | Saved | 4 completions (4b-2a -> pages) |
|---|---|---:|---:|---:|---:|
| archive_k0 (host archive, K=0) | 8 attached + 4 archived | 408.0 MB | 372.1 MB | **35.8 MB (8.8%)** | 1.842s -> 2.126s |
| archive_k1 (`N=9`, K=1) | 8 attached + 1 parked + 3 archived | 305.8 MB | 272.0 MB | **33.8 MB (11.1%)** | 1.811s -> 2.010s |

  - Zero spill files; `prompt_n=12`, `cache_n=1224` in all completions; no
    state-size or decode regressions.
  - Trade-off: page-table hashing/copying adds ~0.2-0.3s over four accesses
    (~50-70ms per archive cycle) in exchange for ~34-36 MB host RAM saved via
    shared COW pages across contexts sharing a prefix.
  - Decision (2026-12-21): **gated behind `LLAMA_CTX_ARCHIVE_PAGES=1`,
    default OFF**; the default flat host archive keeps the 4b-2a latency
    (1.842s/1.811s, saved=0). `archive_pages` and `archive_unique_bytes` in
    the pool JSON report the active mode.
  - Probe: `tools/_archive_page_probe.py`, results
    `buildchain/archive_page_probe.json`, log `buildchain/archive_page_probe.log`.

#### Phase 4b-2b-2b — GPU block-table row indirection in `llama_kv_cache` (done prototype 2026-12-21, probes `job-ee83ffc2`, `job-89c216e0`)
- `llama_kv_cache` now has a page-granular block table over physical K/V rows
  (64-cell pages, 256-row permuted blocks; opt-in `LLAMA_KV_BLOCK_TABLE=1`,
  `=2` identity mode for A/B; default off = identity):
  `bt_to_phys`/`bt_to_log` per stream, `row_of(strm, cell)` /
  `cell_of_row(strm, row)` helpers and context passthroughs. Logical cells
  keep positions/seq bitsets; K/V tensors hold rows in physical page order.
  Pages are permuted inside each 256-row block (reversed), so padded `n_kv`
  bounds still cover physical rows without growing attention masks.
- Row indirection is threaded through:
  - K/V writes: `set_input_k_idxs`, `set_input_v_idxs` (transposed V included).
  - Attention reads/masks: `set_input_attn_mask` maps `get_seq_cells` output
    to physical rows for `kv_rows` and maps mask columns back to logical cells;
    `set_input_pos_bucket`, `set_input_relative_pos`, `set_input_k_shift`.
  - QSA / indexer k-pool (`llama-memory-hybrid-idx.cpp`): `pool_cells`,
    `new_pool_idxs`, `new_pool_rep`, padded cells use indexer-cache physical
    rows; `pool_idxs`, `tail_idxs` use attention-cache physical rows so the
    QSA `sel` mask is aligned with the K/V row order.
  - QSA local window (`models/qwen4exp.cpp`): maps `k_idxs` rows back to
    logical cells and back to physical rows for `local_idxs`.
  - State IO: `state_write_data`, `state_read_data` and `state_clear` split
    logical cell ranges into row-contiguous runs (archive/unarchive and
    checkpoint-state restores work under the block table).
  - MTP/draft context: its own unified caches get the same block table and
    generic paths (benchmark arms ran with MTP draft enabled).
- Verification:
  - 2+2 sanity with `LLAMA_KV_BLOCK_TABLE=0/1/2`: identical
    `"4\n\nWhat is the square"`, `prompt_n=1`, `cache_n=18`.
  - Long prompt (1,136 tokens, permuted blocks 0..4) `bt=0` vs `bt=1`:
    identical `"4\n\nQuestion: What is"`, `prompt_n=1`, `cache_n=1136`.
  - Block table + archive round trip: archived "2 + 2" context unarchives and
    answers `"4\n\nWhat is the square"`, `prompt_n=1`.
- Benchmark (`job-ee83ffc2`, 12 contexts, 1,224-token prompt, radix on,
  N=14, R=9 row-spill arm, MTP on):
  - `bt=1`: completions 0.438/0.451/0.380/0.435 = **1.704s** (`prompt_n=12`,
    `cache_n=1224`, parked=4, zero files) vs `bt=0`: 0.376/0.426/0.434/0.430 =
    **1.666s** (+0.038s, ~2.3%).
  - `bt=1` + flat host archive: **2.041s** (4 archived, 408 MB logical) vs
    flat archive 4b-2a baseline 1.842s (+0.2s from state-IO row-run splitting)
    with zero spill files and correct archive/unarchive.
  - `job-89c216e0`: confident-prompt checks (above).
- Dynamic page pool + refcount/COW (2026-12-21, `job-57679328`, `job-01e914a3`, `job-46c19b45`):
  - Physical pages start unmapped and are allocated on demand (`bt_alloc_phys`,
    ascending order inside the 256-row block so prefill/state IO stays
    contiguous) when a cell first becomes used (`apply_ubatch`,
    `state_read_meta`), and reclaimed when the last cell of a logical page is
    removed (`seq_rm`, `seq_keep`, `seq_add` -> `bt_free_lp`). `prepare()` is
    now a dry run for the page table (`bt_skip_update`): it speculatively
    places cells for graph sizing, skips `bt_note_cell`/`bt_prepare_write`
    mutations, restores the cells, and lets the real `apply_ubatch()` perform
    the page-table update. This removed the full block-table snapshot/restore
    copy on every `prepare()`. `bt_nonident` counts non-identity page mappings
    so the identity hot path skips row translation.
  - `bt_refs` refcounts physical pages; `bt_share_page` maps an empty logical
    page to an existing physical page; `bt_cow_break` copies the 64 K/V rows
    across layers (incl. transposed V) into a fresh page. `bt_prepare_write`
    breaks COW/allocates before writes, including indexer k-pool rep rows in
    `set_input_kpool` (padded pool slots are non-rep and skip the copy).
  - QSA local window is now position-based (`seq_rows_window`), so it is
    correct when sequence cells are cloned/reordered by forks.
  - State IO coalesces logical ranges into physical `bt_row_runs` once per
    range (page-granular), fixing the earlier ~0.2s archive regression.
  - Dedicated fork API: C `llama_memory_seq_cp_cow` -> virtual `seq_cp_cow`
    (kv cache / hybrid / hybrid-idx); copies each source page's cells for the
    destination sequence into fresh logical pages that share the source
    physical page (`bt_refs++`), deterministic across attention and indexer
    caches. Server full `/contexts fork` uses it; indexer k-pool staleness is
    set to the copied boundary so prefix pooled keys are not re-pooled.
  - Evidence `job-46c19b45` (full fork of 1,136-token context): `cow_fork=36`
    logical pages (attention+indexer), physical `alloc=60` unchanged (pages
    shared, not copied), first completion triggers `cow=3` breaks, both c0 and
    c1 return identical `"4\n\nQuestion: What is"` (`prompt_n=1`,
    `cache_n=1136`); deleting c1 frees 36 logical pages without freeing the
    shared physical pages, deleting c0 frees the remaining 36.
  - Partial radix forks now use **COW pages by default when the block table is
    enabled** (`LLAMA_CTX_PARTIAL_COW=0` restores shared-cell bitsets for A/B);
    with the block table off `seq_cp_cow` falls back to shared cells. Overhead
    was reduced from 2.086s -> 1.985s -> 1.779s and now reaches parity with
    shared-cell via:
    - Hybrid-indexer `seq_cp` full/partial copies now assign k-pool staleness
      at the copied boundary (`mem_idx_stale_assign`) instead of `0`, so
      attaching/parking or partial-forking no longer re-pools the entire
      copied prefix (COW breaks during completions dropped to **0**).
    - `find_slot()` under the block table first avoids cells in shared physical
      pages (retrying with COW if none are free), eliminating boundary-page COW
      breaks during fork replays.
    - `bt_free_lp()` now always clears the reverse-map owner (`bt_to_log`) when
      the last reference drops, preventing ghost mapped pages from inflating
      `bt_phys_used_p1()`.
    - `get_n_kv()` uses an O(1) tracked `bt_max_pp` mapped-page extent when
      pages are remapped (identity mappings reuse the plain logical extent);
      QSA mask width/sentinel follow the attention cache's mapped extent;
      `bt_alloc_phys`/`bt_cow_break` allocate the lowest free physical page
      globally; the earlier head-advance experiment was removed (it inflated
      padded `n_kv` 1536 -> 1792).
    - Latest same-build runs (GPU-run variance ~0.05-0.2s): default COW partial
      `block-table-maxpp` bt_rows **1.923s**, archive **1.593s**, no-bt
      **1.918s** (within 5ms of bt-off); earlier default run
      `block-table-default-pcow2`: 1.884s vs no-bt 1.835s (+0.049s); shared-cell
      (`LLAMA_CTX_PARTIAL_COW=0`, `block-table-pcow0e`) 1.892s vs no-bt
      1.839s (+0.053s); quiet-run earlier `job-102d1138`/`job-5aaaadd3`:
      1.779s vs 1.676s (no-bt 1.602s). Partial COW is now at parity/slightly
      ahead of shared-cell, and the block table overhead over bt-off has
      narrowed to ~0-5% in the latest runs. Correctness: sanity 2+2
      `"4\n\nWhat is the square"`, `prompt_n=12`, `cache_n=1224`, 12 creates
      no errors, 0 spill files; full-fork regression `bt-cow-fork7`:
      `cow_fork=36` (plus 16 on the default-COW partial c2), `cow=0` breaks,
      `alloc=63`, identical c0/c1 output, delete frees 16 + 38 + 36 logical
      pages.
  - Planner-path validation (`tools/_block_table_planner_probe.py`,
    `buildchain/block_table_qwen4_probe.json`, Qwen4-35B-A3B IQ2_XXS + PLE,
    `-c 32768 -ub 128 -b 2048 -np 1 --kv-unified --jinja`): `LLAMA_KV_BLOCK_TABLE=0`
    vs `=1` produced identical outputs on all three chat-completion requests
    (`"4"`, `"4"`, `"Check hidden gate before merging."`), identical
    `prompt_n` (41/4/27), and matching timings (bt=1 1.527/0.085/0.224s vs
    bt=0 1.602/0.092/0.288s; first request cached-prefix behavior matched).
    The harness is Qwen4-only, so no Qwen3.5 planner is configured or launched.
    No multimodal projector/model is present under `models/` (only text
    GGUFs and Qwen4 PLE); the Qwen4 PLE path is covered by the target probes.
  - Dry-run `prepare()` + sentinel mask mapping (2026-12-21, jobs
    `bt-dryrun-*`, `bt-maskstop-*`): `prepare()` now sets
    `bt_skip_update=bt_enabled`, so speculative cell placement skips
    `bt_note_cell`/`bt_prepare_write` and no longer snapshots/restores the
    four block-table vectors; the real `apply_ubatch()` applies page
    allocation/COW/refcounts after cells are restored. Attention-mask row
    translation now stops at the first `-1` sentinel per slice (valid cells
    are packed first by `get_seq_cells()`) instead of scanning the full padded
    mask width.
    - Same-build row-spill/archive runs (`_block_table_probe.py`, 12 contexts,
      1,224-token prompt, N=14/R=9, MTP on): dry-run run 1 `bt_rows` **1.926s**,
      archive **1.582s**, no-bt **1.860s**; run 2 **1.813s** / **1.551s** /
      **1.853s**; mask-sentinel run **1.899s** / **1.558s** / **1.832s**.
      Archived arm (4 archived, ~408 MB logical, zero spill files) is stable at
      **1.55-1.58s**. The bt_rows vs no-bt gap is now within GPU-run noise
      (mean +0.031s, ~1.7%; individual runs -0.040s to +0.067s), not a
      consistent win, so the block table remains opt-in.
    - Correctness after both optimizations: sanity 2+2
      `"4\n\nWhat is the square"`, 12 creates no errors; `_bt_cow_fork_probe.py`
      `cow_fork=36` full (+16 partial), `cow=0`, `alloc=42` total, identical
      c0/c1 output, delete frees 16+38+36=90 logical pages (`match_c0_c1=true`);
      `_bt_confident.py` bt0/bt1 long prompts identical
      `"4\n\nQuestion: What is"` (`prompt_n=1`, `cache_n=1136`) and archive
      round trip `"4\n\nWhat is the square"` (`prompt_n=1`, `cache_n=18`);
      `_bt_pool_probe.py` selftest ok and debug rows **1.853s** (`alloc=298`,
      `free=318`, `cow=0`).
  - Decision: block table stays **opt-in (`LLAMA_KV_BLOCK_TABLE=1`, default
    off)**. Qwen4 target (including PLE) is validated and latest Qwen4 runs are
    at noisy near-parity with bt-off (~0-5%), but other model
    families/multimodal paths in the shared binary are not validated and
    run-to-run noise remains ~0.05-0.2s; host archive page store stays gated
    (`LLAMA_CTX_ARCHIVE_PAGES=1`, default off). Live shared-page eviction is
    implemented opt-in (`LLAMA_KV_LIVE_EVICT_PAGES=N`) with a virtual-page ->
    resident-slot layer, host backing, LRU eviction and smaller K/V tensor
    allocation; see the 2026-12-21 live-eviction section below.
- Remaining honest gap: live eviction requires a resident cap covering the
  active working set and is opt-in; partial radix forks use COW pages by
  default when the block table is enabled (shared-cell bitsets remain the
  bt-off fallback).

## Phase 2 live benchmark (`job-e3e9b433`, 15s)

- Created 10 contexts + base/branch via `POST /contexts` with only 8 slots.
- `create10_wall`: **2.99s** (live creates ~0.15s; first spill ~0.5–0.8s).
- `GET /contexts` after 12 contexts: **8 live, 4 spilled** (`base`, `branch1`,
  `c0`, `c1`).
- Completing a suffix on the spilled `base` context restored it and ran:
  HTTP 200, `prompt_n=1` (suffix only), 0.50s.
- Deleting `branch1`: HTTP 200 in 0.029s; list no longer contains it.
- Spill files observed: `ctx_base.bin` 250 MB, `ctx_branch1.bin` 415 MB,
  `ctx_c0.bin` 165 MB (includes hybrid context checkpoints; see limitation).

## Executed benchmark (2026-12-21, radix bundle, `-np 8 -c 262144 --kv-unified`, Qwen4 MTP-8)

Server: `buildchain/build-hip-radix-bundle/llama-server.exe`; probe uses a
1,821-token shared prefix (`Shared context handle probe ...`).

| Operation | Result |
|---|---:|
| `context_create` (prompt prime) | 1,821 tokens stored in context `base` |
| `context_fork` into slots 1–3 (`from_context=base`, new context ids) | **0.70–0.79 ms** each, `n_saved=1821` |
| Three concurrent suffix-only completions (`context_id` + 12-token suffix) | **0.64 s wall**, `prompt_n=12` each, payload **156 B** |
| Baseline full-prompt completion | **3.55 s**, `prompt_n=1832`, payload **10,645 B** |

This confirms:
- Context handles + suffix-only requests work end-to-end and remove full
  context retransmission/tokenization on the client path.
- Forked branch slots share the prefix cells in unified KV (0.7 ms fork vs
  387 MB slot restore for the larger harness context).
- Longer-scope tasks can keep one large shared code/context prefix alive in
  unified 262K-token KV pool while branch requests send only suffixes.

## Phase 3 live probe (`job-3acd89ff`, 15s)

- 145-token prompt in `base`; partial fork requests at 64/100/128/150/200
  tokens returned HTTP 200.
- Restored nearest aligned checkpoint: 64->64, 100->64, 128->128,
  150/200->128; suffix completions processed `prompt_n` 13-50 in
  0.22-0.25s each.
- Probe source: `tools/_partial_fork_probe.py`; log `buildchain/partial_fork_probe.log`.

## Phase 4a live benchmark (`job-a07bb649`, 39s, radix bundle)

Server: `-np 8 -c 262144 --kv-unified --ctx-checkpoints 32
--checkpoint-min-step 128 --cache-ram 0`; 1,224-token prompt (1,088-token
shared prefix + 136-token branch tail). Probe: `tools/_radix_tree_probe.py`,
results JSON `buildchain/radix_tree_probe.json`.

| Arm (`POST /contexts create`) | `prompt_n` | wall | notes |
|---|---:|---:|---|
| Baseline `radix=false` x3 | 1,224 each | 4.09 / 2.60 / 2.67s | full prefill every time |
| Radix `on0` (first, miss) | 1,224 | 2.70s | registers tree |
| Radix `on1` | **260** | **0.636s** | `forked_from=on0`, prefix=1088, shared=964 |
| Radix `on2` | **260** | **0.639s** | `forked_from=on1`, prefix=1088, shared=964 |

- 78.8% of prompt tokens skipped per branch (1,224 -> 260) and **~4.1x faster
  wall** (2.60s -> 0.64s) for independent `create` calls with a shared prefix.
- Radix metrics after the 3 radix creates: `nodes=23, leaves=3, branches=1,
  max_depth=1216, lookups=3, hits=2, misses=1, shared_tokens=1928,
  evictions=0, fork_failures=0`.
- Deterministic greedy completion on `off0` vs `on0` (stored prompt + 12-token
  suffix): identical content, `prompt_n=12, predicted_n=16`.
- Delete `on2`: `nodes 23 -> 21`, `leaves 3 -> 2`, `evictions 2`.
- LRU cap check (`LLAMA_SERVER_RADIX_MAX_NODES=6`): after `lru_base` create
  `nodes=6, max_depth=384, evictions=13`; `lru_branch` lookup matched 384
  tokens, `forked_from=lru_base`, `shared_tokens=384`, `prompt_n=840`,
  1.78s, `evictions=26`.

## Remaining limitations (honest status)
- Parked contexts need `LLAMA_CTX_SEQ_MAX=N` (unified KV); `N` sets sequence
  ids / KV bitsets. GPU recurrent rows are set by `LLAMA_CTX_RS_ROWS=R`
  (default N, must be >= `n_parallel`; rows above `n_parallel` are the hot
  parked budget). Parked contexts beyond the hot budget keep their recurrent
  row spilled in host RAM and restore it on attach (~25ms per spill+restore
  cycle in the probe). Contexts beyond `n_parallel + K` are host-archived in
  RAM (~102 MB each at 1,224 tokens, no checkpoints serialized) instead of
  spilling to disk; an opt-in refcounted 64 KiB archive page store
  (`LLAMA_CTX_ARCHIVE_PAGES=1`) dedups shared prefix pages (~34-36 MB saved,
  +0.2-0.3s latency).
- GPU block-table row indirection is implemented as an opt-in prototype
  (`LLAMA_KV_BLOCK_TABLE=1`, default off) for `llama_kv_cache` across kv_rows,
  K/V write indices, masks, indexer k-pool, QSA local window, state IO and
  MTP. Physical pages are allocated on demand, refcounted, COW-breakable and
  reclaimed when empty; full `/contexts fork` uses COW page forks
  (`llama_memory_seq_cp_cow`, `job-fe6cbdaf`), and partial radix forks use COW
  pages by default when the block table is enabled. State IO coalescing removed
  most archive overhead; after the dry-run `prepare()` and sentinel mask-mapping
  optimizations the latest row-spill runs are within GPU-run noise of bt-off
  (`bt_rows` 1.813-1.926s vs no-bt 1.832-1.860s; archive 1.55-1.58s), so the
  block table remains opt-in. Live shared-page eviction is implemented opt-in
  (`LLAMA_KV_LIVE_EVICT_PAGES`), with row-spill/confident probes passing.
- Partial forks replay the gap after the nearest checkpoint; checkpoint spacing
  is controlled by `--checkpoint-min-step` (default 8192) and each checkpoint
  costs ~60-80 MiB, so smaller steps trade memory for less replay. With
  `--ctx-checkpoints 32 --checkpoint-min-step 128` spill files reached 922 MB
  per context; with step 512 they were 348-430 MB. Tune checkpoints for the
  prompt length when spilling is expected.
- Spill files include checkpoints and can be hundreds of MB. Radix nodes are
  64-token blocks; suffixes shorter than 64 tokens add no tree node.
- Long-prompt greedy text can differ between full-prefill, checkpoint-fork,
  restored and parked paths on near-tie tokens (k-pool re-pooling changes low
  bits); token counts match and confident prompts give identical answers.

## Harness throughput integration (2026-12-21)

- `tools/longscope_twoagent.py`:
  - `_env()` strips `LLAMA_KV_BLOCK_TABLE`, `LLAMA_KV_BLOCK_TABLE_DEBUG`,
    `LLAMA_KV_BLOCK_TABLE_COW` and `LLAMA_CTX_ARCHIVE_PAGES` unless explicitly
    opted in with `HARNESS_BLOCK_TABLE=1` / `HARNESS_ARCHIVE_PAGES=1`; pure
    throughput runs never inherit experimental page-store/debug overhead.
  - `HARNESS_PROFILE=throughput` enables `--kv-unified` (unless
    `HARNESS_KV_UNIFIED=0`) and raises the default `-b` to 16384 while keeping
    `-ub` unchanged. Measured: `-ub 512` made the 9.8k-token prime regress from
    ~20.6s to ~35.4s, so `-ub` is deliberately not raised.
  - Added `warmup_server()` and `SharedRuntime.warmup_result`; warmup is opt-in
    (`HARNESS_WARMUP=1`) because a 964-token warmup cost 3.25s and did not pay
    back within a single batch.
  - Added `prime_base_for_slots()` (prefill once, fork children, fall back to
    save/restore) and routed implementation-branch batches through it.
  - Confirmed the existing branch fan-out already does parent-first prime,
    idle-source `slot_fork`, concurrent `ThreadPoolExecutor` requests, keeps
    contexts attached for the batch, and erases/cleans only afterwards.
- Harness throughput probe (`tools/_harness_throughput_probe.py`, K=7 branches,
  ~9.8k-token executor prefix, 8-token decode, radix bundle, MTP on,
  `HARNESS_PROFILE=throughput`, block-table env sanitized by `_env()`):
  - fork mode for all 6 child slots (`fork_s` 0.004-0.027s each), prime
    `prompt_n=9812`, `prompt_n_sum=182` (suffix only), `fan_total_wall_s=22.771s`.
  - Recorded baseline in `buildchain/primed_harness_bench/results.json`:
    independent K=7 prefill `147.465s`; saved/restored primed arm `23.811s`
    (`prompt_n_sum=182`). New fork run is ~6.5x faster than independent prefill
    and ~1.05x faster than the recorded primed run while keeping prompt_n equal.
  - Control without profile (`-ub 256 -b 8192`, no warmup): `fan_total_wall_s=22.859s`;
    `-ub 512 -b 16384`: `fan_total_wall_s=39.910s` (regression).
- Design D2 fan-out parent prefill + fork (2026-12-21):
  - `design.py` D2 requirement-group subagents now share `TEST_SYS` and a
    common user prefix (`clar_block + plan_block + SPEC + ALL IDS + API INDEX +
    VISIBLE TEST NAMES + REQUIRED FILES`), with the group assignment moved to
    the tail so one parent prefill covers every group.
  - `run_design_stage(..., prime_fn=...)` calls the optional hook once before
    `_map_parallel`; `run()` passes `design_prime_fn`, which prefills the
    template worker slot, forks the idle pool slots with `slot_fork`, and
    records the result in `out["design_prime"]`.
  - Priming uses `chat_reasoning(..., max_tokens=1)` (not `chat_for_design`,
    which adds 1600 reasoning tokens: measured prime 48.697s / 5950 slot tokens
    vs 9.747s / 4350 with the direct prefill).
  - Probe `tools/_harness_design_prime_probe.py` (radix bundle, throughput
    profile, 5 slots, 17,547-char common prefix): prime `prompt_n=4350` in
    9.747s; 4 slot forks ok in 0.002s each; 4 concurrent workers each prefill
    only `prompt_n=288` (sum 1152) in 4.869s, vs ~4x full-prompt prefills.
- Parallel-attempt parent prefill/fork (2026-12-21):
  - `SharedRuntime` can reserve a parent slot (`HARNESS_ATTEMPT_PARENT_FORK=1`
    uses the last slot; `HARNESS_PARENT_SLOT=N` is explicit). Worker pool and
    `max_workers` exclude it so parent state stays idle and stable.
  - `prime_and_fork_from_parent(branch_slots, prompt, filename)` serializes
    prompt-hash cache lookup/prefill + slot forks under one lock: first attempt
    primes parent once, later attempts with the same prompt (`cache_hit=true`)
    reliably fork it into their own leased slots and erase only after their
    branch batch. Saved base file is removed when the parent is replaced or on
    runtime stop.
  - `run()` uses parent mode for branch batches when `parent_slot` is set
    (`exec_slot` becomes the first branch slot, only `k-1` extra leases needed).
  - `kv_unified_enabled()` mirrors the server rule so
    `HARNESS_PROFILE=throughput` (unset `HARNESS_KV_UNIFIED`) also enables
    `use_fork`. `longscope_task.can_share` allows parallel attempts with
    `planner=self` when `HARNESS_ATTEMPT_PARENT_FORK=1`.
  - Probe `tools/_harness_attempt_fork_probe.py` (2 concurrent attempts, 4
    slots, parent slot 3, 4391-token shared prefix): attempt 1 primes
    (`fan_s=11.144s`, `cache_hit=false`), attempt 2 reuses parent
    (`fan_s=11.146s`, `cache_hit=true`), both fork (`mode=fork`) and prefill
    only `tail_prompt_n=22` (0.395s / 0.337s); total wall 11.541s versus ~22s
    for two independent prefills.
- Phase-aware request grouping in branch batches (2026-12-21):
  - Added `StageGate` (reusable `threading.Barrier` with waits/abort/summary).
    Parallel branch batches create one gate and `execute_phase` waits at the
    fixed stage boundaries `survey`, `plan`, `act`, `tests`, so all branches
    issue same-stage prefill/decode work together instead of drifting into
    mixed stages. A branch exception aborts the gate so peers cannot deadlock;
    summary is recorded in `out["stage_barriers"]` and emitted as
    `stage_barrier` events. Controlled by `HARNESS_STAGE_BARRIER` (default on)
    and `HARNESS_STAGE_BARRIER_TIMEOUT` (600s).
  - Ready implementation phases are sorted by directory/first-file/id prefix key
    (`HARNESS_PHASE_SORT=1` default) so batches pick related-file phases first
    while still requiring disjoint files.
  - CPU probe `tools/_harness_stage_group_probe.py` (4 branches, drifting stage
    durations 50/150/250/350ms, 4 stages): without gate stage-start skew grows
    from 0.0003s to 0.9018s; with `StageGate` max skew is **0.0001s** with the
    same wall time (1.402s vs 1.404s), waits `survey/plan/act/tests=4`.
- Cross-attempt phase-wave + inner-stage synchronization (2026-12-21):
  - Added `AttemptPhaseSync` in `tools/longscope_twoagent.py`. When all
    attempts run concurrently (`par >= total`), `longscope_task.main()` creates
    one coordinator and passes it through `_run_attempt` into `run()`.
  - Once an attempt has fixed its branch batch (and acquired its slots), it
    calls `begin_wave(attempt_id, wave, n_branches)`. The coordinator waits for
    all active attempts to announce that wave and builds a stage barrier for
    the **total branches across attempts**. Each branch executes through an
    `_AttemptStageAdapter` passed into `execute_phase`, so `survey`, `plan`,
    `act` and `tests` wait for every branch of every concurrent attempt in the
    same wave. When `HARNESS_ATTEMPT_SYNC=0` or `par < total`, the previous
    per-attempt `StageGate` remains in use.
  - Wave start is independent of phase count: an attempt with fewer phases (or
    an exception) calls `done()` in `run()`'s `finally`, removing it from the
    active set, aborting outstanding stage barriers so peers cannot deadlock,
    and releasing later waves. A branch exception also aborts its wave barrier.
  - Controlled by `HARNESS_ATTEMPT_SYNC` (default on) and
    `HARNESS_ATTEMPT_SYNC_TIMEOUT` (600s), both exposed in `gui_config.py`.
    Each attempt records `out["attempt_sync"]` and `out["phase_waves"]`; the
    multi-attempt batch JSON records `attempt_sync` summary. Synchronization
    is intentionally only enabled when `par >= total`; when `par < total`,
    queued attempts start later and are not aligned with earlier ones.
  - CPU probe `tools/_harness_attempt_sync_probe.py`
    (`buildchain/harness_attempt_sync_probe/result.json`):
    - phase arm: 3 attempts with 4/3/2 phases and differing durations; max
      wave-start skew **0.1605s -> 0.0001s**, waits `{0:4, 1:3, 2:2}`,
      released waves `[0,1,2,3]`.
    - stage arm: 2 attempts with differing branch counts per wave
      (`[2,1]` vs `[1,2]`, 3 branches in each wave) and drifting stage
      durations; max stage-start skew **0.115s -> 0.0001s**, stage waits
      `survey/plan/act/tests = 6` each, released waves `[0,1]`.
    - Synthetic wall time rises (phase 0.342s -> 0.582s; stage 0.290s ->
      0.362s) because each barrier waits for its slowest participant; the
      intended gain is same-wave GPU request grouping, not CPU wall time.
- Live shared-page eviction (2026-12-21, implemented opt-in):
  - The block table now separates logical virtual pages from resident GPU
    slots (`bt_to_phys` -> virtual page -> `bt_slot` -> GPU row slot).  With
    `LLAMA_KV_LIVE_EVICT_PAGES=N` (rounded down to a multiple of 4 pages) the
    K/V tensors are allocated for only `N*64` rows instead of `kv_size`, so the
    GPU arena really shrinks.  Evicted pages are copied to host RAM
    (`bt_host`) via the same per-layer K/V chunk layout used by COW, and
    restored on demand into a free/evicted slot.  LRU eviction skips pages
    pinned for the current batch; `prepare()` pins all pages of ubatch
    sequences and actual `apply_ubatch()` pins pages allocated while filling
    the batch; `row_of()` also restores/pins a page on demand as a safety net.
    State IO ensures its cell ranges are resident; `state_read_meta()` clears
    stale pins from the previous decode.
  - The resident cap must cover the active batch working set (including new
    suffix pages).  With too small a cap, `bt_alloc_phys` logs
    `no resident slot` and decode cannot proceed; this is a configuration
    limit, not silent fallback.
  - Evidence (`tools/_bt_live_evict_probe.py`, row-spill workload N=14/R=9,
    cap=64 pages = 4,096 rows vs 262,144 rows): evict-off total **1.825s**,
    evict-on **1.719s**; events `alloc=411 free=316 cow=0 cow_fork=728
    evict=114 restore=17`, zero spill files; all 4 completions matched
    `status`, `prompt_n`, `cache_n` and content (`MATCH` all true).
    Confident 2+2 probe (`tools/_bt_live_evict_confident.py`, cap=20 pages =
    1,280 rows, 8 contexts): all 4 completions answer `"4"`, status/prompt_n/
    cache_n match; events `evict=216 restore=80`, `row_evicted=0`,
    `restore_fail=0`.  Greedy tails can differ after `"4"` on near-tie tokens
    as noted for row/COW reordering; confident answers are identical.
  - Default remains off (`LLAMA_KV_LIVE_EVICT_PAGES` unset); when enabled it
    requires `LLAMA_KV_BLOCK_TABLE=1` and a cap sized to the active workload.
    The harness maps `HARNESS_BLOCK_TABLE=1` + `HARNESS_LIVE_EVICT_PAGES=N`
    into the server env (and strips the LLAMA var when block table is off);
    both GUI fields are exposed.
- Request queue + bandwidth levers (2026-12-21):
  - Added `RequestBroker` in `tools/longscope_twoagent.py`: a per-port
    coalescing queue (default on, `HARNESS_REQUEST_QUEUE=1`,
    `HARNESS_REQUEST_QUEUE_WINDOW_MS=8`) that launches requests produced by a
    synchronized wave together.  The A/B probe
    (`tools/_vram_request_queue_probe.py`, 4 pinned slots, shared prefix +
    unique tail, MTP on) observed one 4-request batch (`submitted=4`,
    `batches=1`, `max_batch_observed=4`) and wall time 21.821s -> 21.035s
    (queue only), with identical completions; backend sampling (`-bs`,
    `HARNESS_BACKEND_SAMPLING`, opt-in default off) gave 21.503s (bs only) /
    21.273s (bs+queue) and draft-acceptance 104 -> 103 with one concurrent
    near-tie tail difference, so `-bs` remains opt-in.
  - VRAM staging audit: token/position/seq metadata is only tens of bytes per
    token; the dominant host<->GPU traffic is raw-logits D2H (~68 MiB per
    step for 8 slots with MTP-8), then KQ-mask H2D (MBs per large ubatch) and
    PLE gather H2D (~8 KiB/token).  Backend sampling removes the logits D2H;
    request coalescing improves occupancy; staging token IDs in VRAM alone
    would not address bandwidth.
- Scope decisions:
  - **Live shared-page eviction is implemented opt-in** (`LLAMA_KV_LIVE_EVICT_PAGES`
    + block table), with real smaller K/V tensor allocation; still requires a
    cap >= active working set and is not default-on.
  - **Block table remains opt-in (`LLAMA_KV_BLOCK_TABLE=1`, default off).**
    Qwen4 (including PLE) is validated and dry-run/sentinel runs are at noisy
    near-parity with bt-off (archive arm 1.55-1.58s); other model families and
    multimodal paths are untested, so opt-in is the accepted final state for
    this prototype.
- Remaining harness gaps: cross-attempt synchronization requires `par >= total`
  and aligns phase waves plus the fixed `survey/plan/act/tests` stage order;
  alignment critics keep focus-specific system prompts so they are not primed
  by the D2 parent path; skeleton/index still lacks an end-to-end task-quality
  / gate A/B.
- Harness repair/time improvements (2026-12-21, implemented after the ls3
  baseline/run-3 comparison):
  - Edit/context path (`tools/longscope_twoagent.py`): required-symbol
    inventory from spec + visible tests; AST contract preflight (compile,
    duplicate defs, required symbols/kwargs) that skips a doomed gate; whole-file
    and unified-diff edit fallbacks; `salvage_edits` preserves
    `create`/`new_method`/`class`/`diff`/`whole_file`; prompt-template echo
    rejection; deterministic missing-method `NotImplementedError` stub fallback;
    one-failing-test repair hints; rejection classification
    (`find0`/`missing_symbol`/`syntax`/`duplicate_def`/`doc`/`other`) with
    strategy escalation/abort; parallel best-candidate repair on every repair
    attempt; cached/reused agent tests; optional one-turn self-review
    (`HARNESS_SELF_REVIEW`, default off); fail-fast/deadline hooks.
  - Prefetch/cancellation: client-side cancellable HTTP (`CancelToken`) and
    `PrefetchJob`; default `HARNESS_REPAIR_PREFETCH=fork` forks the worker KV
    base into spare slots and prefetches normal/minimal repair-strategy
    prefixes, falling back to full-prefix prefill if fork fails; gate pass
    cancels/cleans prefetch without blocking, gate failure waits only for the
    matching prefix (`HARNESS_PREFETCH_WAIT_S`, default 120s); next-phase
    prefetch is available behind `HARNESS_REPAIR_PREFETCH=next_phase` /
    `HARNESS_NEXT_PHASE_PREFETCH=1`; metrics are recorded per phase
    (`prefetch_mode`, `prefetch_s`, `prefetch_wait_s`, `prefetch_cancelled`,
    `prefetch_fork_ok`, `prefetch_saved_est_s`, `prefetch_prefix_hit`,
    `repair_prefill_s`).
  - Gate/runner path (`tools/longscope_task.py`): fail-fast unresolved phase
    (`HARNESS_FAIL_FAST_PHASE`, default off; ls3 benchmark sets 1), overall
    wall-time budget (`HARNESS_MAX_WALL_S`, default 0; ls3 benchmark sets
    1500s and derives `HARNESS_DEADLINE_TS`), parallel visible/hidden snapshots
    with hidden integrity verification, targeted phase gates (full suite only
    at final gates), optional final-suite xdist (`HARNESS_PYTEST_XDIST`,
    default `auto` when available), per-gate timeouts with diagnostic tails
    (`HARNESS_GATE_TIMEOUT_S=600`, `HARNESS_FINAL_GATE_TIMEOUT_S=900`), and
    focused node-id support in `run_phase_gate`.
  - Evaluation (`tools/_harness_improvement_probe.py`,
    `buildchain/harness_improvement_eval.json`): phase-contract test-gaming
    observed low in existing ls3 artifacts (0 tamper attempts; genuine
    implementation attempts), with medium design risk from literal visible-test
    assertions; independent hidden/oracle/corpus/mutation/integrity checks
    mostly cover it, but pipeline wiring is not independently checked. Prefetch
    CPU model favors **6.2 fork-based prefetch** over 6.1 next-phase prefetch
    (next-phase hides only ~1.8s behind the gate; fork expected ~+7.45s/phase
    default and ~+14.7s/phase all-fail, with 6.3 both-strategy prefetch only
    useful on top of 6.2).
  - Tests: `tools/test_harness_repairs.py` (16 CPU tests) and
    `tools/test_harness_gates.py`; combined harness/skeleton/oracle/design/
    OpenCode/GUI-flag suite **170 passed**. New `HARNESS_*` flags are exposed
    in `tools/gui_config.py`.

## Test-suite expansion and mutation audit (2026-12-21)
- Full suite (GUI venv, `buildchain/gui-venv/Scripts/python.exe -m pytest -q`
  over all `tools/test_*.py`): **868 passed** (up from 442).
- New/extended test files:
  - `test_harness_core_extra.py`, `test_task_runner_extra.py`,
    `test_harness_repairs.py`, `test_harness_gates.py`: mutation-guided
    harness/task/repair/gate coverage.
  - `test_support_modules.py`: support modules (`agent_log`, `attempts`,
    `events`, `gate_workspace`, `gui_prefs`, `integrity`, `longscope_model`,
    `mutation`, `outcome`, `prompt_context`, etc.).
  - `test_design_oracle_gui_extra.py`: design/oracle relations, tautology
    checks, highlighting, GUI helpers/palette/theme/editor flows.
  - `test_docs_gui_extra.py`: `docs_builder` AST/docs output and
    `harness_gui` pure/offscreen Qt flows.
  - `test_probe_scripts.py` (99 tests) and `test_cli_scripts.py` (199 tests):
    every underscore/non-underscore probe, bench and CLI script exercised
    with mocked process/HTTP/time/filesystem (no GPU/model/network).
  - `test_multi_codebase.py`: two synthetic codebases (`orbit`, `ledger`)
    with nested packages, dataclasses, async, tests, docs, broken/empty files;
    read-only indexing of real `whack-26`; real `ls1`/`ls2`/`ls3` task specs,
    relations, corpus replay and oracle/design checks; `gui_config` option
    matrix and launch/env round-trips.
- Mutation audit (`buildchain/mutmut_audit/`, see `README.md`):
  - Tools: mutmut 3.10.0 + coverage 7.17.5 (`buildchain/mutmut-venv`),
    invoked as `python -c "from mutmut.__main__ import cli; cli()"` (Windows
    spawn workaround) from a staged tools root
    (`research/bench/.mutmut_stage_<pid>` / `.mutmut_mutants_<pid>`), using
    the GUI venv Python + mutmut site-packages so PySide6 tests also run.
    Top-level-only scripts that mutmut cannot instrument use the AST fallback
    `tools/mutation.py.generate_mutants` (`run_fallback.py`).
  - Manifest (`buildchain/mutmut_audit/manifest.json` + `SUMMARY.md`):
    **104/104 non-test `tools/*.py` modules touched by mutation tests**
    (62 via mutmut, 42 via AST fallback; 0 missing, 0 untouched).
    Sampled results: **567 killed / 170 survived / 2 timeout / 2 skipped**,
    sampled mutation score **0.7673**.  The audit samples up to 6-30 mutants
    per module, so survival counts are a test-gap guide, not a full score.
  - Survivor-guided tests added during the audit (examples):
    `attempts.py` full run 163 -> **175/176 killed** (remaining survivor
    equivalent `UTF-8` casing; sampled 30/30 killed), `gui_prefs` 6/6,
    `bench_mtp` 6/6, `bench_context` 6/6, `prefix_probe` 6/6,
    `bench_prefill` 6/6, `analyze_orders` 6/6, `agent_log` 6/6,
    `_agents_config_probe` 6/6, `_bt_cow_fork_probe` 6/6,
    `_bt_pool_probe` 6/6, `_bt_live_evict_confident` 6/6,
    `_bt_live_evict_probe` 6/6, `_row_spill_probe` 6/6, `design` 6/6,
    `longscope_twoagent` 6/6, `opencode_model` 6/6, `mutation` 6/6;
    `events` 5/6, `oracle` 4/5 (1 skipped), `gate_workspace` 5/6,
    `qsa_recall` 5/6, `qsa_probe` 5/6, `append_probe` 5/6,
    `api_index_probe` 5/6, `docs_builder` 5/6, `repo_index` 5/6,
    `longscope_task` 5/6, `_park_sanity_probe` 5/6,
    `_radix_tree_probe` 5/6, `_vram_request_queue_probe` 5/6.
    Remaining survivors are mostly equivalent mutants (encoding alias,
    `errors="REPLACE"`, `flush=False`, missing-key default `None` vs `0`) or
    low-value output-string changes; `harness_gui` fallback sampled 0/6 killed
    and remains a target for full mutmut runs.
  - Source bugs found and fixed while expanding tests: `docs_builder` enum
    base detection, attrs-only class summary, multi-line module doc HTML/Qt
    rendering, Markdown TOC anchors; `gui_config.save_answers` no-id answer;
    `analyze_ops` malformed CSV `TypeError`; `prompt_overlap`/`analyze_orders`
    zero-division; `testdev_agent.clean_code` import precedence;
    `harness_gui` `tests_root` unbound when visible tests are absent.
- Latest ls3 end-to-end status:
  - Baseline `buildchain/ls3_e2e_bench/ls3_before.json` succeeded in **20m20s**
    (1220.08s wall, 1219.0s elapsed, 844.4s agent wall, 4 phases, repair
    435.3s).
  - Post-change runs 4/5/6 were cancelled 7m03s / failed 4m39s / failed 4m42s
    (`HARNESS_PARALLEL_REPAIR=0`), with run 6 failing at phase 1 (`no gates
    were run`, `phase 1 unresolved after repair budget: repair budget
    exhausted`).
  - Harness fixes during tuning (all CPU-tested):
    - stub-failure detection no longer masks unrelated errors; stub hints are
      only added when the stub is the blocker; gates run after stub insertion.
    - AST preflight detects undefined uppercase constants in defaults/bases
      (`DEFAULT_SCHEMA`) and deterministically defines them from visible-test
      literals; detects undefined private `self.<helper>()` calls and inserts
      schema-key helpers (`_scoped_key -> f"{self.schema}:{key}"`) or stubs;
      both fixers also run after repair edits.
    - repair prompts include the failing oracle relation source; template-echo
      replies retry immediately; placeholder `...` bodies are rejected; stalled
      repairs drop full-file context, include only directive-named method
      excerpts, switch to a behavior strategy, and request find/replace edits.
    - `/completion` stop sequences cut prompt-like trailing sections after JSON
      (`\n``` `, `\n## File:`, `\n===== CURRENT`, `\n\nRules:`); new
      `HARNESS_ACT_N`, `HARNESS_REPAIR_N`, `HARNESS_STOP_SEQS` flags are
      exposed in `gui_config.py`.
    - repair abort only triggers for repeated hard rejection categories, not
      transient format/batch-limit rejections; repair edit batch limit raised
      to 16.
  - **Run 18 (`job-0b1fdee2`, `HARNESS_PARALLEL_REPAIR=0`,
    `HARNESS_REPAIR_PREFETCH=0`): success_verified in 14m53s**
    (`buildchain/ls3_e2e_bench/ls3_run18_success.json`,
    `summary_run18_success.json`): wall 893.46s / elapsed 892.7s (vs baseline
    1220.08s, **-326.6s, -26.8%**), agent wall 733.7s (vs 844.4s), visible and
    hidden exit 0, oracle/corpus/integrity green, plan_valid true, 4 phases.
    Only **phase 1 needed repairs (3 attempts)**; phases 2/3/4 finished with
    **0 repair attempts** (`repair` total 218.2s vs baseline 435.3s, -50%).
    `mutation` checks took 126.9s of run 18.
  - **Run 19 (`job-7bb02b32`, same flags + `HARNESS_MUTATION=0`):
    success_verified in 12m29s** (`ls3_run19_success_mut0.json`,
    `summary_run19_success_mut0.json`): wall 748.81s / elapsed 747.5s (vs
    baseline 1220.08s, **-471.3s, -38.6%**), agent wall 590.8s (vs 844.4s,
    -30.0%), visible/hidden exit 0, oracle/corpus/integrity green, 4 phases.
    Repair phases: phase 1 = 3 attempts, phases 2/3/4 = 0 attempts; repair
    total 175.2s vs baseline 435.3s (-59.8%).  Disabling phase mutation checks
    removed 126.9s of mutation/strengthening overhead and reduced repair time
    further (218.2s -> 175.2s); baseline repair gates failed in phases 1-3,
    while the tuned harness resolves every phase on its own gate.
    Artifacts: `buildchain/ls3_e2e_bench/ls3_run19_success_mut0.json` /
    `summary_run19_success_mut0.json` / `ls3_run19_success_mut0.agent_log.jsonl`.

- Other longscope tasks trial (2026-12-21, tuned flags, mutation off, parallel/prefetch off):
  - ls2 (uildchain/ls2_e2e_bench/): all 3 phases resolved
    (phase 1 repair_attempts=0, phase 2=3, phase 3=0; agent_wall=620.4s,
    wall=900.8s), final visible **926 passed / 1 failed**
    (	est_brave_rate_limit_retries_then_raises_source_error), hidden
    **509 passed / 1 failed** (	est_per_source_override_changes_backoff),
    oracle final failed.  Root cause: model used scalar RetryPolicy.backoff
    while the task oracle/hidden tests require a tuple backoff sequence; the
    final repair call was truncated at 2500 output tokens.  Harness fixes:
    missing-file creation from create:true edits, module-level assignment
    symbol replacement, larger repair token cap (including 
epair_once
    honoring HARNESS_REPAIR_N/HARNESS_ACT_N), max_edits=16.
  - ls1 (uildchain/ls1_e2e_bench/): phase 1 visible test
    	est_register_and_duplicate expects openalex registered by adapter
    import (phase-2 work); with fail-fast on, phase 1 looped on that test;
    with fail-fast off, phases 2/3 ran but hit anchor/template-echo and
    oracle regressions (
elation_paper_sources_are_unchanged,
    source_catalog missing); cancelled after 18m23s.  Needs phase-aware
    gate/contract or stronger phase-coupling hints before it can succeed.

## Verification
- Gate + harness + skeleton/index + OpenCode suite: **132 passed** (latest
  run after Qwen4-only planner, skeleton auto-selection, env-flag exposure,
  cross-attempt phase-wave + inner-stage sync, live eviction, request broker /
  backend-sampling flag; new:
  `test_attempt_phase_sync_aligns_waves_and_releases_on_done`,
  `test_attempt_phase_sync_aligns_inner_stages_across_attempts`,
  `test_server_cmd_backend_sampling_and_request_broker`,
  `test_harness_is_qwen4_only_for_planning`,
  `test_skeleton_auto_mode_and_required_files_tuning`,
  `test_env_hygiene_disables_block_table_and_debug_by_default`,
  `test_server_cmd_throughput_profile`, `test_warmup_server_prefills_erases_and_reports`,
  `test_prime_base_for_slots_uses_fork_then_falls_back`,
  `test_parallel_d2_prime_fn_gets_shared_prefix`,
  `test_shared_runtime_parent_slot_and_base_cache`,
  `test_stage_gate_groups_parallel_branches_and_aborts`;
  `test_context_manager_client_helpers` checks `radix` and `context_pool`).
- Multi-agent full-generation benchmark (`tools/_harness_agents_bench.py`,
  `job-550ea9de`, `buildchain/harness_agents_bench/result.json`): one
  9,791-token primed context forked to K slots, 64-token decode per agent,
  K=6/8/10: generation wall **7.021 / 6.748 / 8.453s**, aggregate predicted
  **54.69 / 75.88 / 75.72 tok/s**, total wall (prime+fork+gen)
  **26.806 / 26.559 / 28.291s**; all forks succeeded and each suffix prefilled
  only 25 prompt tokens.
- Optimal code-generation throughput configuration (`tools/_agents_opt_probe.py`,
  `tools/_agents_config_probe.py`, `buildchain/agents_opt_probe/optimal.json`):
  - Recommended (synthetic 7K sweep): **6 concurrent agents**, **MTP draft
    depth 8**, **request broker on (8 ms window)**, **backend sampling off**,
    throughput profile (`--kv-unified -b 16384`), q8 KV, ~7K context (measured
    6,944 tokens), server `npar=10`, block table/live eviction off.
  - Real-code multi-task matrix (`tools/_agents_code_matrix.py`,
    `buildchain/agents_code_matrix/{final,ctx_modes,k6qbt,qbt1024,batchlive,final_recommendation}.json`;
    ls1/ls2/ls3 auto prompts 15,898/10,253/8,918 tokens; parent slot primed
    once per task, forked per arm; 512- and 1024-token generations; interleaved
    reps):
    - **Context auto** wins: ls2 forced skeleton 84.7 tok/s vs auto/legacy
      ~111-124; ls3 auto/legacy ~137-140; ls1 auto picks skeleton (skeleton
      beat legacy 118 vs 84).  Forced skeleton regresses ls2.
    - **Final config**: **HARNESS_SKELETON=auto, K=7, draft 8, block table ON,
      request queue OFF, backend sampling OFF, throughput profile (b=16384,
      --kv-unified), q8 KV, npar=10, live eviction off**.
    - Final clean auto matrix (`final.json`): 512 tokens **129.44 ± 14.08**
      decode / **124.43 ± 13.10** wall (n=6, 95% CI); 1024 tokens
      **134.82 ± 9.65** decode / **131.41 ± 8.74** wall (n=6); all
      **132.13 ± 8.29** decode / **127.92 ± 7.79** wall (n=12).  Per-task
      decode: ls1 **142.24 ± 2.69**, ls2 **116.92 ± 13.57**, ls3
      **137.22 ± 10.23** tok/s.
    - Lever checks: block table ON beat OFF in 5/6 matched comparisons
      (K6/512: bt1 129.4/125.9 vs bt0 124.2/119.9; K7/512: 124.2/120.4 vs
      117.1/115.6); queue effect was small/inconsistent (K6/512 q1 better,
      K7/512 q0 better, K7/1024 mixed), so queue off is chosen for the clean
      final CI.  Batch size: b=16384 **138.4** vs b=8192 **130.6** and
      b=32768 **134.0** tok/s.  Live eviction cap 512: **122.5** vs off
      **138.4** tok/s (overhead/noise; keep off).  Backend sampling remains
      off (106.7 on vs ~118 off).
    - K=6 vs K=7: K=7 leads 512-token tasks and overall (earlier matrix
      125.8 vs 122.3; 1024 tie within CI); K=7 selected.
    - Caveat: throughput only; end-to-end task-quality/gate A/B for skeleton
      is still pending.
  - Evidence: K6/draft8 aggregate decode **186.1-201.9 tok/s** (wall-inclusive
    **167.0-189.9 tok/s**) across runs; K7/draft8 ~191 tok/s; K10/draft8
    **154.5-194.9 tok/s** with higher variance; K6 draft3 172.8 / draft5
    155.7 tok/s; backend sampling on 182.4 vs off 199.3 tok/s; queue off 183.3
    vs on 199.3 tok/s; context 4K/7K/10K = 153.8 / 185.3 / 173.8 tok/s.
    K=6 gives the best reliable aggregate throughput with headroom for 4 extra
    slots (planner/parent/forks).
- 7K/512 multi-agent benchmark (`tools/_harness_agents_bench_7k.py`,
  `buildchain/harness_agents_bench_7k/summary.json`; 7,020-token primed
  context, 512-token generations, MTP-8, q8 KV, throughput profile, npar=10;
  3 runs for K=6/8/10): K=6/8/10 mean generation wall **18.464 / 36.236 /
  35.124s**, mean per-agent decode **35.71 / 20.77 / 18.46 tok/s**, aggregate
  decode **194.64 / 117.61 / 154.54 tok/s** (sd 14.9 / 9.0 / 23.8), total wall
  **32.108 / 49.901 / 48.810s**; single-agent reference (1 run, same config)
  decode **108.87 tok/s** / wall **104.56 tok/s**. K=6 was consistently the
  fastest aggregate arm; K=8/10 suffer concurrent MTP verify/batch overhead
  and run-to-run acceptance variance.
- Harness skeleton A/B benchmark (`tools/_harness_skeleton_ab.py`,
  `buildchain/harness_skeleton_ab.json`, `harness_skeleton_ab_gpu.json`):
  CPU auto picks skeleton for ls1/wide and legacy for ls2/ls3; Qwen4 GPU
  prefill wide arm legacy `prompt_n=6810` / 16.043s vs skeleton
  `prompt_n=4408` / 9.671s (-35% prompt tokens, 1.66x faster).
- Harness throughput probe: `tools/_harness_throughput_probe.py`,
  `buildchain/harness_throughput_probe/result_throughput.json`,
  `result_off.json` (K=7 fork runs) vs recorded
  `buildchain/primed_harness_bench/results.json`.
- Harness design prime/fork probe: `tools/_harness_design_prime_probe.py`,
  `buildchain/harness_design_prime_probe/result.json`.
- Parallel-attempt parent fork probe: `tools/_harness_attempt_fork_probe.py`,
  `buildchain/harness_attempt_fork_probe/result.json`.
- Stage-gate grouping probe: `tools/_harness_stage_group_probe.py`,
  `buildchain/harness_stage_group_probe/result.json`.
- Cross-attempt phase-wave + inner-stage sync probe:
  `tools/_harness_attempt_sync_probe.py`,
  `buildchain/harness_attempt_sync_probe/result.json` (phase max skew
  0.1605s -> 0.0001s, waits 4/3/2; stage max skew 0.115s -> 0.0001s with
  differing branch counts per wave, stage waits 6 each).
- Live shared-page eviction probes: `tools/_bt_live_evict_probe.py`
  (`job-8f7c6d82`, `buildchain/bt_live_evict_probe.json`, cap 64 pages:
  evict-off 1.825s vs evict-on 1.719s, `evict=114 restore=17`, 4/4 completions
  match) and `tools/_bt_live_evict_confident.py` (`job-fdea10cb`,
  `buildchain/bt_live_evict_confident.json`, cap 20 pages: all answers `"4"`,
  `evict=216 restore=80`, `row_evicted=0`, `restore_fail=0`).
- Request queue / backend-sampling probe: `tools/_vram_request_queue_probe.py`
  (`job-9f18ac90`, `buildchain/vram_request_queue_probe.json`: old 21.821s,
  `-bs` only 21.503s, broker only 21.035s, `-bs`+broker 21.273s; broker
  submitted 4 requests in 1 batch of 4).
- Partial-COW fork benchmark (default COW vs `LLAMA_CTX_PARTIAL_COW=0`):
  `block-table-maxpp` (`block_table_probe.json`),
  `block-table-pcow0e` (`block_table_probe_pcow0.json`),
  `block-table-default-pcow2` / `block-table-pcow0d`, earlier quiet runs
  `job-102d1138` / `job-5aaaadd3` (`block_table_probe_pcow1.json`), 2.086s
  run `job-e1fa49e6`, 1.985s run `job-74cc354b`, 1.779s run `job-102d1138`,
  QSA assert fix before `job-f75ea11a`, full-fork regression `bt-cow-fork7`
  (`buildchain/bt_cow_fork_probe.json`).
- Qwen4 planner-like block-table validation: `bt-qwen4-planner`
  (`job-f77e7abb`, `tools/_block_table_planner_probe.py`,
  `buildchain/block_table_qwen4_probe.json`,
  `buildchain/block_table_qwen4_probe.log`; 3/3 outputs match bt=0/1).
  Historical Qwen3.5 probe output remains in
  `buildchain/block_table_planner_probe.json` for reference only; the harness
  no longer configures or launches a Qwen3.5 planner.
- Dry-run `prepare()` / mask-sentinel block-table probes:
  `job-b5a5252a` (`bt-dryrun-main`), `job-8f57853a` (`bt-dryrun-main2`,
  saved as `buildchain/block_table_probe_dryrun2.json`), `job-544a5fe3`
  (`bt-maskstop-main`, latest `buildchain/block_table_probe.json`),
  `job-bef9327a` / `job-fe6cbdaf` (COW fork regression,
  `buildchain/bt_cow_fork_probe.json`), `job-d0e6d754` / `job-d5248f2d`
  (confident/archive prompts, `buildchain/bt_confident.json`), and
  `job-f554eb47` (page selftest/rows, `buildchain/bt_pool_probe.json`).
- Partial-fork live probe: `job-3acd89ff` (`tools/_partial_fork_probe.py`).
- Radix-tree live benchmark: `job-a07bb649` (`tools/_radix_tree_probe.py`,
  `buildchain/radix_tree_probe.json`, `buildchain/radix_tree_probe.log`).
- Parked-context benchmark: `job-ce6ade47` (`tools/_parked_context_probe.py`,
  `buildchain/parked_context_probe.json`) and correctness sanity
  `job-fb2ba076` (`tools/_park_sanity_probe.py`,
  `buildchain/park_sanity_probe.json`).
- Host-archive benchmark (`disk` vs `parked` vs `archive_k0` vs `archive_k1` +
  archive sanity): `job-03410197` (`tools/_host_archive_probe.py`,
  `buildchain/host_archive_probe.json`).
- Recurrent row-pool spill benchmark (`parked_4b1` vs `row_spill_9` vs
  `row_spill_8` + sanity): `job-f5c20501` (`tools/_row_spill_probe.py`,
  `buildchain/row_spill_probe.json`, `buildchain/row_spill_probe.log`).
- Archive page-store benchmark (`archive_k0` vs `archive_k1` vs 4b-2a host
  archive numbers): `job-2a060510` (`tools/_archive_page_probe.py`,
  `buildchain/archive_page_probe.json`, `buildchain/archive_page_probe.log`).
- GPU block-table probe (`bt_rows` vs `no_bt_rows`, `bt_archive`, sanity):
  `job-ee83ffc2` (`tools/_block_table_probe.py`,
  `buildchain/block_table_probe.json`, `buildchain/block_table_probe.log`) and
  confident-prompt/archive checks `job-89c216e0` (`tools/_bt_confident.py`,
  `buildchain/bt_confident.json`), identical 2+2 outputs `job-5c620af0`
  (`tools/_bt_sanity.py`, `buildchain/bt_sanity.log`).
- Block-table dynamic page pool / COW selftest + row-spill rerun:
  `job-57679328` (`tools/_bt_pool_probe.py`, `buildchain/bt_pool_probe.json`,
  `buildchain/bt_pool_probe.log`).
- Full COW fork + reclamation probe (`cow_fork=36`, matching outputs,
  delete frees 36+36 logical pages): `job-46c19b45`
  (`tools/_bt_cow_fork_probe.py`, `buildchain/bt_cow_fork_probe.json`),
  COW-off row-spill comparison `job-01e914a3` (`tools/_bt_pool_probe.py 0`),
  latest bt_rows/archive sanity `job-590c2c85`
  (`tools/_block_table_probe.py`), confident prompts `job-9955d087`
  (`tools/_bt_confident.py`).
- Bundle: `buildchain/build-hip-radix-bundle/` (updated `llama-server.exe`,
  `llama-server-impl.dll`, `llama-common.dll`, `llama.dll`); source changes in
  `buildchain/llama.cpp-9b2/common/{common.cpp,speculative.cpp}`,
  `buildchain/llama.cpp-9b2/include/llama.h`,
  `buildchain/llama.cpp-9b2/src/{llama-context.cpp,llama-model.cpp,llama-memory.h,llama-memory-hybrid.h,llama-memory-hybrid.cpp,llama-memory-recurrent.h,llama-memory-recurrent.cpp,llama-memory-hybrid-idx.cpp}`
  and `buildchain/llama.cpp-9b2/tools/server/{server-task.h,server-context.h,server-context.cpp}`.
