# Unified best KVC kernel (2026-12-22)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


This is the single combined kernel deliverable requested after the kernel-version
audit: it keeps the radix/COW path to one pre-mapped cell-id indirection and
combines the best measured features from the standalone and server KVC lines.

Artifact: `buildchain/build-hip-kvc-opt/bin/llama-server.exe` (and
`ggml-hip.dll`) built from `buildchain/llama.cpp-kvc` by
`buildchain/build_kvc_opt.bat`.

## 1. Features combined in one kernel

`llama.cpp-kvc/ggml/src/ggml-cuda/kvc_attn_server.cuh` (gated by
`GGML_KVC_ATTN=1`) now contains:

- **Canonical single-token decode**: mode-3 FP16 mixed-dot GQA split-KV,
  32 splits, tile 8, non-aliased LDS, vectorized full-tile decode (one warp per
  cell pair), read-only flush methodology from `kvc_proto`/`kvc_final`.
- **Canonical K8V5 layout**: Q8_0 K (272 B/row) + Q5_1 V (192 B/row), 464 B/head,
  928 B/cell, 544/384 B server K/V cell strides; Hadamard rotation is done by
  the llama.cpp graph.
- **H8 multi-query for MTP verify**: templated NQ = 2/3/4 kernels share one
  decoded K/V tile across query tokens; batches >4 are chunked (NQ=9 -> 4+4+1).
  Multi-query is dispatched for the canonical Q5_1 V layout where it measured a
  win; Q8_0 V multi-query stays on the generic sparse tile path.
- **Minimal radix/paging indirection**: the kernel never walks the block table
  or page map. It consumes only a pre-mapped cell-id list (physical row ids from
  `kv_rows`, or a compacted sparse mask). Compaction writes the active count on
  device; each split reads that count directly, so splits are balanced over the
  real selected cells with no host sync and no work on padded tail ids.
- **Per-chunk QSA multi-query compaction**: for NQ>1 sparse attention each 1-4
  query chunk compacts the exact union of its own selected columns, instead of
  reusing an 8-query union for both chunks; per-query visibility is read from the
  original dense mask by cell id.
- **Q8_0 V single-token compatibility**: the single-query kernel also supports
  `q8_0/q8_0` server caches (V row 272 B, cell 544 B) so the default harness KV
  format can use the unified kernel too; K8V5 remains the canonical format.

Server fork/prefill changes in `llama.cpp-kvc/tools/server/server-context.cpp`:

- **Radix tail checkpoints**: when the radix/context API is in use (or
  `checkpoint_min_step <= 1024`), the final `4 + n_ubatch` prompt batch is split
  at radix tree block boundaries (64 tokens). Every radix prefix depth in the
  tail gets an exact recurrent checkpoint, so a radix fork evaluates only its
  novel suffix (zero shared-prefix prefill). `LLAMA_RADIX_TAIL_CKPT=0` disables.
- **Fork boundary checkpoint**: when a partial fork must replay from an earlier
  checkpoint, `fork_ckpt_tokens` splits the replay batch at the requested aligned
  boundary so the first fork captures an exact checkpoint there for every later
  fork at that prefix depth.
- Ordinary completion-only traffic with default checkpoint settings is unchanged
  (tail splitting is gated off unless the radix API is used or min-step <= 1024).

## 2. Measured evidence (RX 9060 XT 16 GB, Qwen4-35B-A3B IQ2_XXS)

All runs under `gpuq`, Q8_0 K / Q5_1 V unless noted, `--kv-unified`,
`--ctx-checkpoints 0` for MTP parity, `c=32768`.

### 2.1 MTP verify (multi-query path)

`buildchain/kvc_best_probe.json` (job `ddf8d1f2`), 9,653-token prompt, 128
generated tokens, `--spec-type draft-mtp --spec-draft-n-max 8`:

| Arm | Output | Decode tok/s |
|---|---|---:|
| `GGML_KVC_ATTN=0` | `The asset tag for module 3 is ALPHA-0003...` | 100.45 |
| `GGML_KVC_ATTN=1` | identical (weighted token-equal) | **106.23 (+5.75%)** |

On-arm dispatch log confirms multi-query paths:
`nq=9 n_ids_cap=9728/9984 mask_mode=2 compact=1 v=q5_1` and `nq=2`.

### 2.2 Single-token server parity

`buildchain/kvc_attn_server_check.json` (job `3d18b285`), 10,100-token
retrieval prompt, 16-token generation, K8V5:

- off: 56.77 tok/s decode, answers `Record 0003: asset tag ALPHA-0003`;
- on: **58.66 tok/s (+3.3%)**, answers `The asset tag for module 3 is
  ALPHA-0003.` Both are correct; the wording flip is the known greedy near-tie
  / arithmetic-order sensitivity (same first answer content, no echo/corruption).
- Gated path log: dense short `nq=2/10/4/1 mask_mode=1 compact=0`, QSA sparse
  long `nq=4/1 mask_mode=2/0 compact=1`.

### 2.3 Block-table radix path

`buildchain/kvc_best_bt_check.json` and `kvc_best_bt_check_q88_bt.json`
(jobs `aa214a54`, `6004be35`), 10,100-token retrieval prompt, 16 tokens,
`LLAMA_KV_BLOCK_TABLE=1`:

| Config | KVC off tok/s | KVC on tok/s | Answer |
|---|---:|---:|---|
| q8_0 K / q5_1 V | 56.27 | **58.15 (+3.3%)** | both `ALPHA-0003` |
| q8_0 K / q8_0 V | 56.53 | **57.75 (+2.2%)** | identical `ALPHA-0003` |

Physical row indirection works through the compacted sparse id list. The block
table itself remains opt-in (`LLAMA_KV_BLOCK_TABLE=1`); its prefill overhead on
long prompts is measurable (~860 vs ~1500 tok/s) and it is not needed for the
shared-cell radix path.

### 2.4 Branch prefill (radix fork)

`buildchain/kvc_best_probe.json`, 1,224-token prompt, shared prefix 1,088
tokens, `--ctx-checkpoints 32 --checkpoint-min-step 512`, 4 slots:

| Arm | Fork | Radix prefix | Share/checkpoint | Branch `prompt_n` | Fork log |
|---|---|---:|---:|---:|---|
| tail off | on1 (first) | 1088 | 964 | 260 | `checkpoint=964` |
| tail off | on2 (second) | 1088 | 1088 | **136** | `checkpoint=1088` (fork-boundary ckpt) |
| tail on (default) | on1 | 1088 | **1088** | **136** | `checkpoint=1088` |
| tail on (default) | on2 | 1088 | **1088** | **136** | `checkpoint=1088` |
| tail on + block table | on1/on2 | 1088 | **1088** | **136** | `checkpoint=1088`, 0 fork failures |

Full independent prefill is `prompt_n=1224` (~6.5 s first create); radix branches
evaluate only the 136 novel tokens (`prompt_n=136`, shared_tokens=1088, radix
`shared_tokens=2176`, `fork_failures=0`). Base prefill wall with tail checkpoints
adds ~0.17 s of checkpoint capture on the 1.2K prompt (4 checkpoints, 63 MiB
each); branch wall is ~0.26-0.27 s vs ~0.28 s for the 260-token replay arm
(124 replay tokens saved). `LLAMA_RADIX_TAIL_CKPT=0` keeps base batching at the
old behavior while the fork-boundary checkpoint still makes later forks exact.

## 3. Reproduce

```powershell
# rebuild
cmd /c Z:\ivy-harness\research\bench\whack-arch\buildchain\build_kvc_opt.bat

# unified probe (MTP + radix tail on/off + block table)
gpuq run --name kvc-best-probe --timeout 1500 -- ^
  Z:\ivy-harness\research\.venv314\Scripts\python.exe ^
  Z:\ivy-harness\research\bench\whack-arch\tools\_kvc_best_probe.py

# block-table parity (default args q8_0/q5_1; set KVC_BEST_CTK/CTV for q8_0/q8_0)
gpuq run --name kvc-best-bt --timeout 1200 -- ^
  Z:\ivy-harness\research\.venv314\Scripts\python.exe ^
  Z:\ivy-harness\research\bench\whack-arch\tools\_kvc_best_bt_check.py
```
