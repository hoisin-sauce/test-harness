# Shared-prefix / radix KV cache prototype (2026-12-21)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


## What was built

A first working shared-prefix KV implementation for the Qwen4 llama-server:

- **Server fork API** in `buildchain/llama.cpp-9b2/tools/server`:
  `POST /slots/{dst}?action=fork` with JSON `{"from": src_slot}`.
  It copies the source slot's prompt metadata and calls
  `llama_memory_seq_cp(src_seq, dst_seq, -1, -1)`.
- **Unified KV mode** (`--kv-unified`) is required for memory sharing:
  with one KV stream, `llama_kv_cache::seq_cp` within the same stream adds the
  destination `seq_id` to the existing cells instead of copying K/V bytes.
  With non-unified KV the API still works but copies the stream.
- **Qwen4 hybrid state handling:** checkpoints from the template slot are
  cloned for the fork; the branch reuses the shared attention/QSA-indexer cells
  and restores the recurrent checkpoint state. (Phase 0 rejected partial-prefix
  forks; Phase 3 below adds them via nearest-checkpoint restore plus replay.)
- **New runnable bundle:** `buildchain/build-hip-radix-bundle/llama-server.exe`
  (QSA server DLLs + the fork-enabled server implementation). The existing
  `build-hip-qsa-bundle` is left untouched.
- **Harness integration** in `longscope_twoagent.py`:
  - `--kv-unified` is passed when `HARNESS_KV_UNIFIED=1`.
  - `slot_fork(port, dst, src)` helper in `longscope_twoagent.py`.
  - Implementation branch batches use fork mode by default when
    `HARNESS_KV_UNIFIED=1` (controlled by `HARNESS_RADIX_FORK=1`): the shared
    code context is prefilled once on the template/worker slot, forked into
    branch slots via `/slots/<dst>?action=fork` (~0.7 ms per fork in the probe),
    and branch slots are erased after merge to release their sequence
    references. If fork fails it falls back to the existing primed-base
    save/restore path.
  - GUI env flags `HARNESS_KV_UNIFIED` and `HARNESS_RADIX_FORK` exposed.

## Live validation (Qwen4, `-np 8 -c 262144 --kv-unified`)

Probe with a 1,681-token shared prefix:

| Arm | Prompt tokens processed | Branch wall |
|---|---:|---:|
| Independent branch prefills | 1,692 per branch | 36.8s (7 concurrent) |
| Primed template + `/slots/<id>?action=fork` | **15 per branch** | **4.0s (7 concurrent)** |

Fork calls returned in **0.7–0.8 ms** each (`n_saved: 1681`), versus
save/restore copies (~0.3s per slot, 386MB slot files). The server reported
`fused_kv_rows=1 kv_unified=1`.

## How to use

```powershell
# launch/use the fork-enabled server bundle with unified KV
set HARNESS_EXE=Z:\ivy-harness\research\bench\whack-arch\buildchain\build-hip-radix-bundle\llama-server.exe
set HARNESS_KV_UNIFIED=1
set HARNESS_RADIX_FORK=1
& "Z:\ivy-harness\research\.venv314\Scripts\python.exe" tools\longscope_task.py --task ls3 --mode agent --planner model --protocol design --attempts 1 --out results\ls3_radix.json
```

Or start the server directly:
```powershell
& "Z:\ivy-harness\research\bench\whack-arch\buildchain\build-hip-radix-bundle\llama-server.exe" ... --kv-unified --slot-save-path buildchain\slot_cache\
```

## Current limitation vs a full multi-node radix tree

The fork primitive is the shared-prefix foundation; a full arbitrary radix tree
would need multiple live template sequences (one per cached prefix node). With
the hybrid Qwen4 model, recurrent cache rows are bounded by `n_parallel`
(server slots), so nodes beyond the available slots must be evicted to
snapshots or a larger internal sequence allocation would be needed. The
current harness uses one shared code-context template per branch batch, which
is the common long-scope pattern (one packed repository context, several
implementation branches). Unified KV + fork removes duplicate prefix cells in
GPU memory and allows longer shared-context tasks within the same 262,144-token
pool.

Tests: `test_slot_fork_helper_and_kv_unified_flag` covers the client helper and
flag; full gate suite **107 passed** after Phase 4a (see below).


## Phase 1 context-handle API (added 2026-12-21)

- POST /slots/{slot}?action=context_create body {context_id:base,prompt:...}
  tokenizes/primed the prompt once and stores a named context handle.
- POST /slots/{dst}?action=fork accepts {from_context:base,context_id:branch}.
- Raw POST /completion accepts {context_id:branch,suffix:...,...}:
  server sends only suffix tokens; stored prefix tokens remain server-side.
- Client helpers: context_create, context_fork, post_context_suffix.
- Probe result: 1,821-token prefix; 3 forked branches suffix 12 tokens each in
  0.64s total with 156-byte payloads vs 3.55s / 10,645-byte full-prompt baseline;
  forks ~0.7ms.
- Plan/status/limitations: `docs/plans/RADIX_CONTEXT_PLAN.md`.

## Phase 2 context lifecycle (added 2026-12-21)

- `GET /contexts` and `POST /contexts` (`action = create | fork | delete | list`).
- Dynamic slot leasing (`choose_context_slot`): prefer unassigned slot, else
  SLOT_SAVE + SLOT_ERASE LRU context to `ctx_<id>.bin` under `--slot-save-path`.
- `ensure_context_slot` restores spilled contexts via SLOT_RESTORE on
  `/completion` with `context_id`; client helpers `contexts_list`,
  `context_create_managed`, `context_fork_managed`, `context_delete`.
- Probe `job-e3e9b433`: 12 contexts on 8 slots -> 8 live / 4 spilled;
  10 creates 2.99s; spilled `base` restored and served suffix in 0.50s
  (`prompt_n=1`); delete 0.029s; spill files 165-415 MB.

## Phase 3 partial forks at arbitrary positions (added 2026-12-21)

- `POST /contexts fork` and `POST /slots/{dst}?action=fork` accept `n_tokens`.
- Attention + QSA-indexer cells are range-shared (`seq_cp(src, dst, 0, p)`),
  aligned to a multiple of 4 cells for the QSA k-pool.
- Hybrid recurrent + draft/MTP state is restored from the nearest source
  checkpoint <= aligned p; the remainder is replayed by the next request.
- Periodic checkpoints: `--checkpoint-min-step N` splits prefill batches at N
  tokens and the spacing check uses `>=`, so a checkpoint exists at each
  N-token boundary (default 8192; `--ctx-checkpoints` caps count).
- Probe `job-3acd89ff`: 145-token prompt, partial forks at 64/100/128/150/200
  all HTTP 200; checkpoints 64->64, 100->64, 128->128, 150/200->128; suffix
  completions `prompt_n` 13-50 in ~0.22-0.25s.

## Phase 4a multi-node radix prefix index (added 2026-12-21)

`POST /contexts create` now deduplicates shared prefixes across context handles
by default:

- Radix tree keyed by the chained SHA-256 prefix hashes of `server_tokens`
  (`server_tokens::hash_block_size = 64`); each node stores
  `{hash, parent, depth, children, owners, last_used, hits}`.
- On `create`, `radix_lookup_locked` finds the deepest cached prefix with a
  live or spilled owner context, restores/fork its slot with
  `n_tokens = matched depth`, and the completion task only evaluates the tail.
  Body `"radix": false` forces a full prefill (A/B baseline).
- On context delete, owners are removed and empty leaf nodes are pruned. When
  `LLAMA_SERVER_RADIX_MAX_NODES` (default 65536) is exceeded, LRU leaf nodes
  are evicted while internal chains stay valid.
- Metrics (`GET /contexts`, or `POST /contexts {"action":"list"}`) include a
  `"radix"` object: `nodes, leaves, branches, max_depth, max_nodes, lookups,
  hits, misses, shared_tokens, evictions, fork_failures, spills, restores,
  node_hits`. `create` responses add `timings`, `prompt_n`, `forked_from`,
  `radix_prefix_tokens`, `shared_tokens`.
- Benchmark `job-a07bb649` (1,224-token prompts, checkpoint step 128):
  baseline `radix=false` creates processed 1,224 prompt tokens (2.60-2.67s
  after the first); radix `on1`/`on2` processed **260** prompt tokens in
  **0.64s** (`forked_from` on0/on1, matched 1,088, shared 964: nearest
  checkpoint, ~4.1x faster). Output for `off0` vs `on0` was identical.
  Radix stats: `nodes=23, leaves=3, branches=1, hits=2, misses=1,
  shared_tokens=1928, fork_failures=0`. Deleting `on2` pruned 2 nodes.
  With `LLAMA_SERVER_RADIX_MAX_NODES=6`, base create left `nodes=6,
  evictions=13`; the next create matched 384 tokens and saved 384 prompt
  tokens. Details: `docs/plans/RADIX_CONTEXT_PLAN.md` and
  `buildchain/radix_tree_probe.json`.
- Not yet implemented (Phase 4b): dynamic recurrent row pool decoupled from
  `n_parallel`, block-table/COW KV pages with kernel indirection for dense
  flash-attn / QSA `kv_rows` / indexer k-pool / MTP. Live context state still
  maps to the 8 slots; overflow contexts spill to slot files.

## Phase 4b-1 parked contexts on extra recurrent rows (added 2026-12-21)

Live contexts are no longer limited to `n_parallel` slots:

- Start the server with `--kv-unified` and `LLAMA_CTX_SEQ_MAX=N` (N in
  `(n_parallel, 256]`). `common_context_params_to_llama` raises
  `cparams.n_seq_max` to N, so the hybrid recurrent cache allocates N rows and
  KV seq-id bitsets/output rows cover ids `0..N-1`. The MTP draft context and
  speculative `n_seq` follow the same `n_seq_max`.
- Seq ids `0..n_parallel-1` stay attached to slots exactly as before. Contexts
  that do not fit are **parked**: `SERVER_TASK_TYPE_CONTEXT_PARK` copies the
  slot prompt metadata (tokens + checkpoints) to a main-loop record and moves
  target cache state with `llama_memory_seq_cp(slot.id, seq)` +
  `seq_rm(slot.id)` (zero-copy cell sharing; recurrent tail cell is
  refcounted by seq membership); draft state is saved with
  `llama_state_seq_get_data_ext(ctx_dft, ...)` and speculative state with
  `common_speculative_get_state`. `SERVER_TASK_TYPE_CONTEXT_ATTACH` restores it
  into a freed slot and `SERVER_TASK_TYPE_CONTEXT_DROP` erases a parked seq.
- `POST /contexts create|fork|completion` lease a slot by parking the LRU
  attached context into a free seq id first; only when no parked seq is free
  does the server fall back to SLOT_SAVE disk spill.
- `GET /contexts` lists `"parked"`, `"parked_seq"` per context and
  `"context_pool": {parked_seq_base, parked_seq_capacity, parked, parks,
  attaches}`. `contexts_list` returns `context_pool`.
- Capacity: `K = N - n_parallel` parked seqs. A swap while all slots are
  attached needs one free parked seq, so use `N = n_parallel + parked + 1` to
  avoid a spill on access.
- Benchmark `job-ce6ade47` (12 contexts, 1,224-token prompt, radix on,
  `--ctx-checkpoints 12 --checkpoint-min-step 512`, 8 slots):
  - baseline (no extra seq ids): 8 attached + 4 spilled, spill files
    348-430 MB each, completions on the 4 spilled contexts
    1.187/1.454/1.550/1.818 s (6.009 s total);
  - parked (`LLAMA_CTX_SEQ_MAX=13`): 8 attached + 4 parked, zero spills and
    zero spill files, same completions 0.336/0.408/0.385/0.380 s (1.509 s
    total, **3.98x faster**), `prompt_n=12`, `cache_n=1224`, `parks=8`,
    `attaches=4`; create wall 12.145 s -> 10.434 s.
- Correctness sanity `job-fb2ba076`: "What is 2 + 2?" returns the same "4"
  for fresh, spilled/restored and parked/attached contexts. On the 1,224-token
  prompt greedy text is not token-identical across cache paths (near-tie flips
  after k-pool re-pooling); `prompt_n`/`cache_n` match.
- Remaining Phase 4b-2b: block-table/COW KV pages and kernel indirection for
  dense flash-attn / QSA `kv_rows` / indexer k-pool / MTP, plus per-row host
  eviction instead of one recurrent row per live context.
- Bundle note: `llama-common.dll` must be refreshed with
  `llama-server.exe`, `llama-server-impl.dll` and `llama.dll` when
  `common/` changes (the radix bundle loads it from its own directory).

## Phase 4b-2a host-RAM archive for overflow contexts (added 2026-12-21)

When all slots are attached and no parked seq id is free, the context manager
now spills the LRU attached context to **host RAM** instead of disk
(`LLAMA_CTX_HOST_ARCHIVE=0` restores the old disk-spill behavior):

- New main-loop tasks `SERVER_TASK_TYPE_CONTEXT_ARCHIVE` (capture prompt +
  `llama_state_seq_get_data_ext(ctx_tgt, slot.id)`, draft state via
  `ctx_dft`, speculative state via `common_speculative_get_state`, then clear
  the slot cache state) and `SERVER_TASK_TYPE_CONTEXT_UNARCHIVE` (restore into
  a leased slot with `llama_state_seq_set_data_ext`, drop mismatch-only draft
  state, reinstate prompt/checkpoints). Checkpoints are not serialized; they
  stay in the `server_prompt`.
- `ensure_context_slot` unarchives transparently; `delete` drops the RAM record
  via `SERVER_TASK_TYPE_CONTEXT_DROP` with a key.
- `GET /contexts`: per-context `"archived"`, `"archived_bytes"`; pool
  `"archived, archives, unarchives, archive_bytes, host_archive"`.
  `contexts_list` passes them through.
- Works with or without parked seqs: `K = N - n_parallel` parked seq ids hold
  the newest resident parked contexts, older overflow contexts are archived.
- Benchmark `job-03410197` (12 contexts, 1,224-token prompt, radix on,
  `--ctx-checkpoints 12 --checkpoint-min-step 512`, 8 slots):

| Arm | State after creates | Disk files | 4 completions | Create wall |
|---|---|---|---:|---:|
| disk (`LLAMA_CTX_HOST_ARCHIVE=0`, K=0) | 8 attached + 4 spilled | 348-430 MB each | 5.383 s | 12.134 s |
| parked (`LLAMA_CTX_SEQ_MAX=13`, K=5) | 8 attached + 4 parked | none | 1.460 s | 10.369 s |
| archive_k0 (host archive, K=0) | 8 attached + 4 archived | none | 1.842 s | 10.053 s |
| archive_k1 (`LLAMA_CTX_SEQ_MAX=9`, K=1) | 8 attached + 1 parked + 3 archived | none | 1.811 s | 10.168 s |

  - Host archive is 2.92x faster than disk spill with no extra recurrent rows;
    `archive_k1` is 2.97x faster with one extra row and 306 MB host archive.
  - `prompt_n=12`, `cache_n=1224` in all arms; archive size ~102 MB per
    1,224-token context (attention + indexer + recurrent state, no checkpoints).
  - Sanity: an archived "2 + 2" context unarchives and answers
    `"4\n\nQ: What is"` (0.282 s, `prompt_n=1`).
  - Probe `tools/_host_archive_probe.py`, results
    `buildchain/host_archive_probe.json`.
- Still open (Phase 4b-2b-2b): GPU block-table/COW kernel indirection for dense
  flash-attn / QSA `kv_rows` / indexer k-pool / MTP.

## Phase 4b-2b-2a refcounted page store for archived state (added 2026-12-21)

- Archived context blobs (`data_tgt`, `data_dft`) are split into 64 KiB pages
  in a content-addressed `archive_pages` store (`{data, refs}`) with a
  64-bit FNV-1a block hash + exact byte compare (`archive_page_index`).
  Archived contexts keep page-id tables (`tgt_pages`, `dft_pages`) - a
  block table over refcounted COW pages. Shared prefix cells from radix forks
  serialize to identical leading page bytes and are referenced (`refs++`)
  instead of copied. Unarchive rebuilds the blob from the page table;
  refcount-0 pages are freed; delete/drop releases references.
- `GET /contexts` pool: `archive_bytes` (logical), `archive_unique_bytes`,
  `archive_saved_bytes`, `archive_page_size` (65536).
  `server_task_result_slot_save_load` gained `n_aux` (unique bytes
  added/freed by archive tasks).
- Benchmark `job-2a060510` (12 contexts, 1,224-token prompt, radix on,
  `--ctx-checkpoints 12 --checkpoint-min-step 512`, 8 slots):

| Arm | State after accesses | Logical | Unique | Saved | 4 completions (4b-2a -> pages) |
|---|---|---:|---:|---:|---:|
| archive_k0 (`K=0`, host archive) | 8 attached + 4 archived | 408.0 MB | 372.1 MB | 35.8 MB (8.8%) | 1.842 s -> 2.126 s |
| archive_k1 (`N=9`, `K=1`) | 8 attached + 1 parked + 3 archived | 305.8 MB | 272.0 MB | 33.8 MB (11.1%) | 1.811 s -> 2.010 s |

  - Zero spill files; `prompt_n=12`, `cache_n=1224`.
  - Trade-off: ~0.2-0.3 s extra over four accesses for ~34-36 MB host RAM
    saved by COW page sharing. Because of this latency regression the page
    store is **gated behind `LLAMA_CTX_ARCHIVE_PAGES=1` and OFF by default**;
    the default flat host archive keeps the 4b-2a timings (1.842 s / 1.811 s).
  - Probe `tools/_archive_page_probe.py`, results
    `buildchain/archive_page_probe.json`, log `buildchain/archive_page_probe.log`.

## Phase 4b-2b-2b GPU block-table row indirection prototype (added 2026-12-21)

- `llama_kv_cache` gained a page-granular block table over physical K/V rows:
  64-cell pages, pages reversed inside each 256-row block (so padded `n_kv`
  bounds still cover physical rows); `bt_to_phys` / `bt_to_log` per stream,
  `row_of(strm, cell)` and `cell_of_row(strm, row)` helpers (also on
  `llama_kv_cache_context`). Enabled by `LLAMA_KV_BLOCK_TABLE=1`; `=2` turns
  the same indirection on with an identity mapping (A/B); default is off.
- Row indirection is applied at every boundary where cell ids meet K/V rows:
  - `set_input_k_idxs`, `set_input_v_idxs` (including transposed V),
    `set_input_k_shift`, `set_input_pos_bucket`, `set_input_relative_pos`.
  - `set_input_attn_mask`: `get_seq_cells` output (kv_rows) mapped to physical
    rows; mask builder maps columns back with `cell_of_row`.
  - QSA / indexer k-pool (`llama-memory-hybrid-idx.cpp`): `pool_cells`,
    `new_pool_idxs`, `new_pool_rep` and padded rows use indexer-cache rows;
    `pool_idxs`, `tail_idxs` use attention-cache rows so the QSA `sel` mask
    matches K/V row order.
  - QSA local window (`models/qwen4exp.cpp`): `local_idxs` rebuilt through
    `cell_of_row`/`row_of`.
  - State IO: `state_write_data`, `state_read_data`, `state_clear` iterate
    row-contiguous runs (archive/unarchive, checkpoints, slot files).
  - MTP/draft context: its own unified caches use the same generic paths.
- Verification (`job-5c620af0`, `job-89c216e0`):
  - 2+2 prompt: identical `"4\n\nWhat is the square"` for `bt=0/1/2`.
  - 1,136-token prompt: identical `"4\n\nQuestion: What is"` for `bt=0` and
    `bt=1` (`prompt_n=1`, `cache_n=1136`).
  - Block table + host archive round trip: archived 2+2 context answers
    `"4\n\nWhat is the square"` after unarchive.
- Benchmark (`job-ee83ffc2`, 12 contexts, 1,224-token prompt, N=14, R=9,
  MTP on):
  - `bt=1`: 1.704 s (prompt_n=12, cache_n=1224, parked=4, no files) vs `bt=0`:
    1.666 s (+0.038 s, ~2.3%); 4b-2b-1 row-spill baseline `job-f5c20501`:
    1.605 s.
  - `bt=1` + flat host archive: 2.041 s vs 1.842 s flat 4b-2a (+0.2 s state IO
    run splitting); archive state restored correctly, no spill files.
- Dynamic page pool + refcount/COW (added 2026-12-21, `job-57679328`,
  `job-01e914a3`, `job-46c19b45`):
  - Logical pages start unmapped; physical pages are allocated on demand
    (ascending inside the 256-row block) when a cell first becomes used and
    reclaimed when the last cell of a logical page is freed (`seq_rm`,
    `seq_keep`, `seq_add`); `prepare()` rolls the block table back with the
    cells. `bt_nonident` enables identity fast paths when no page is remapped.
  - `bt_refs` refcounts shared physical pages. `bt_share_page` shares a page
    with an empty logical page; `bt_cow_break` copies all 64 K/V rows across
    layers (incl. transposed V) into a fresh page before writes; indexer k-pool
    rep rows call `bt_prepare_write` (padded non-rep slots skip the copy).
  - State IO now builds physical row runs once per range (`bt_row_runs`),
    reducing archive restore overhead (flat archive `job-590c2c85`: 1.919s vs
    1.842s baseline, within noise).
  - Fork API: `llama_memory_seq_cp_cow` -> virtual `seq_cp_cow`; full
    `/contexts fork` clones source cells into fresh logical pages sharing the
    source physical pages (`bt_refs++`) in both attention and indexer caches,
    sets k-pool staleness at the copied boundary, and falls back to `seq_cp`
    when pages/space are unavailable. Partial radix forks keep the shared-cell
    bitset because COW cloning there measured 2.08s vs 1.72s on the row-spill
    probe.
  - Evidence `job-46c19b45`: full fork clones `cow_fork=36` pages with
    `alloc=60` physical pages unchanged; first completion triggers `cow=3`;
    c0 and c1 outputs match (`"4\n\nQuestion: What is"`); deleting c1 frees 36
    logical pages while shared physical pages remain for c0; deleting c0 frees
    the rest. Debug selftest still reports `shared=true, cow_break=true` and
    the 2+2 answer `"4\n\nWhat is the square"`.
  - Block table remains opt-in (`LLAMA_KV_BLOCK_TABLE=1`): `job-01e914a3`
    row-spill 1.721s (COW fork off) vs `job-590c2c85` bt-off 1.599s; host
    archive page store remains gated (`LLAMA_CTX_ARCHIVE_PAGES=1`).
  - Honest status: COW forks are wired into the full fork path and verified;
    live shared-page eviction is not implemented (only empty-page reclamation
    and context-level archiving), and partial radix forks remain shared-cell.

## Phase 4b-2b-1 recurrent row pool + per-row host eviction (added 2026-12-21)

`llama_memory_recurrent` now decouples the GPU cell pool (`mem_size`) from the
number of sequence ids (`n_seq_max`), so parked contexts can outnumber GPU
recurrent rows and cold parked rows spill to host RAM:

- Per-sequence tail metadata moved from `cells[seq].tail` into a separate
  `seq_tail` vector (size `n_seq_max`); cell indices must be `< mem_size`.
- `LLAMA_CTX_RS_ROWS=R` (1 <= R < n_seq_max) sets the recurrent row count in
  `llama_model::create_memory`; graph reservation caps `n_seqs` to R. Server
  budget: `hot_rows = max(0, R - n_parallel)` resident parked rows.
- New memory methods + C API: `seq_recurrent_spill(seq)` serializes one
  sequence's recurrent state to host RAM (`seq_spilled`) and frees its GPU
  row; `seq_recurrent_restore(seq)` loads it into a free row;
  `seq_recurrent_spilled(seq)`, `seq_recurrent_drop(seq)`; exposed as
  `llama_memory_seq_recurrent_{spill,restore,spilled,drop}`.
- Server: PARK spills LRU resident parked rows above the hot budget; ATTACH
  restores a spilled row before `seq_cp(seq -> slot.id)`; delete drops it.
  Log lines: `parked recurrent row spilled/restored: seq=...`.
- Benchmark `job-f5c20501` (12 contexts, 1,224-token prompt, radix on,
  `--ctx-checkpoints 12 --checkpoint-min-step 512`, 8 slots, N=14):

| Arm | GPU recurrent rows | Parked state | Row spills / restores | 4 completions | Create wall |
|---|---:|---|---:|---:|---:|
| parked_4b1 (`N=14`) | 14 | 4 resident | 0 / 0 | 1.503 s | 10.478 s |
| row_spill_9 (`N=14, R=9`) | 9 | 1 resident + 3 spilled | 10 / 4 | 1.605 s | 10.525 s |
| row_spill_8 (`N=14, R=8`) | 8 | 0 resident + 4 spilled | 12 / 4 | 1.645 s | 10.345 s |

  - Same 12 live disk-free contexts with 5-6 fewer GPU recurrent rows at
    +0.10-0.14 s over four access cycles (~25 ms per row spill+restore).
  - `prompt_n=12`, `cache_n=1224`, zero spill/archive files.
  - Sanity (spec off, `N=9, R=8`): "2 + 2" context parked with its row spilled
    (1 spill, 1 restore) answers `"4\n\nWhat is the square"` (0.197 s).
  - Probe `tools/_row_spill_probe.py`, results
    `buildchain/row_spill_probe.json`, log `buildchain/row_spill_probe.log`.
- Note: `R` must be >= `n_parallel`; with fewer rows than concurrently active
  sequences the recurrent allocator reports `failed to find available cells`.
