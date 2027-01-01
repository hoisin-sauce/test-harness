# Kernel project: QSA sparse attention (`flash_attn_ext` + `kv_rows`) on HIP

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


Status: plan, not started. Owner: this harness. Base: `buildchain/build-hip-9b2-bundle-mmq`
(our clang-24 ggml + b13077 ROCm runtime + `GGML_CUDA_FORCE_MMQ=ON`).

## 1. What is actually missing

Qwen4 uses **QSA** (query-sparse attention). Each query attends to a selected
list of KV cells instead of the whole cache. From the GGUF:

| Key | Value |
|---|---|
| `qwen4exp.attention.indexer.head_count` | 4 |
| `qwen4exp.attention.indexer.key_length` | 128 |
| `qwen4exp.attention.indexer.top_k` | **2048** |

The graph builds `ggml_flash_attn_ext_rows(q, k, v, mask, kv_rows, ...)` where
`kv_rows` is `[n_kv_sel, n_batch]` I32 — "each q slice attends to its own list
of K/V rows". There is a CPU implementation (`ggml-cpu/ops.cpp` ~9283) and a
Vulkan one, and **no CUDA/HIP implementation at all**.

Consequence on our backend (`src/llama-context.cpp:700`):

```
resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
  -> device_mismatch -> enabled = false
  -> "the fallback attends to the whole unified cache with a dense mask"
```

So today every attention layer runs **dense attention over the full cache**.
The indexer still computes the selection; the win it should buy is discarded.

Two gates on top of that: `fused_kv_rows` needs `kv_unified` (per-sequence
caches skip the path entirely), and the harness currently runs
`kv_unified = false`.

## 2. Why this is the right kernel project

The saving is `n_kv` vs `top_k = 2048`:

| Context | Dense attention work | Sparse work | Ceiling |
|---:|---:|---:|---:|
| 2,969 (probe) | 2,969² | 2,969 × 2,048 | 1.45× |
| 8K | 8,192² | 8,192 × 2,048 | 4× |
| 30K | 30,720² | 30,720 × 2,048 | 15× |
| 118K | 120,832² | 120,832 × 2,048 | 57× |

Our engine already shows this shape: the win over b13077 is **+11 % at 635
tokens but +26 % at 2,969**, i.e. it grows with context. Long prompts are also
where prefill dominates wall time, and they are exactly what the 240-file suite
hits on the big files.

This is also where the fork's reported ~1,884 tok/s at 30K comes from. Without
this kernel, no amount of MMQ tuning closes that gap.

## 3. Phase 0 — measure before building (0.5–1 day)

Cheap, and it decides whether the rest is worth it.

Two gates turned up while preparing this:

- `fused_kv_rows` requires `kv_unified` (`llama-graph.cpp:77`), and
  `auto_fkvr` is seeded from `kv_unified` (`llama-context.cpp:365`).
- `--kv-unified` is reported as **"default: enabled, requires cache-ram"**, and
  the production profile passes `--cache-ram 0`. So the verified 2,088 s
  profile very likely runs with per-sequence KV and never even reaches the
  rows path. That is a second, independent reason the selection is discarded.

Steps:

1. Baseline matrix on `bundle-mmq` and b13077 at 635 / 2,969 / 8K / 30K / 118K
   tokens (`tools/bench_parity.py`, `tools/bench_phase0.py`). Record prefill
   and decode.
2. Repeat at 8K/30K with `--kv-unified` + `--cache-ram 8192`, and read the
   `resolve_fused_ops` lines to see whether the rows path is enabled or falls
   back to dense.
3. A/B dense-GPU (today) vs whatever the unified path selects. If the rows
   path can only run on CPU, its cost is the number the kernel has to beat.

**Gate:** a concrete 30K prefill target, and confirmation that the rows path is
what changes it.

### Phase 0 result (2026-12-12): the attention hypothesis did not survive

| Config | ctx | Prompt tokens | Prefill | Decode |
|---|---:|---:|---:|---:|
| ours, dense | 16K | 7,890 | 411.2 | 63.4 |
| ours, `--kv-unified` | 16K | 7,890 | 423.6 | 66.3 |
| ours, dense | 40K | 29,215 | 398.8 | **39.4** |
| ours, `--kv-unified` | 40K | 29,215 | 421.6 | **32.7** |
| b13077, dense | 40K | 29,215 | 421.2 | 33.5 |
| b13077, `--kv-unified` | 40K | 29,215 | 421.2 | 36.4 |

Three conclusions, all against the plan's premise:

1. **Prefill is flat from 8K to 30K** (~400–420 tok/s). Dense attention is
   O(n²); if it dominated, 30K would be ~4× slower than 8K per token. It is
   not. Attention is a small share of prefill at these lengths, so QSA's 15×
   attention ceiling buys very little in wall time.
2. **No advantage over b13077 at 30K** (399 vs 421, base slightly ahead). The
   +26 % seen at 2,969 tokens does not generalise; that probe is now suspect
   (see below).
3. **`--kv-unified` is a wash**: +5 % prefill, −17 % decode at 30K. And the
   logs contain no `resolve_fused_ops` lines at all, so we cannot even confirm
   the rows path was taken — the 9b2 base does not log the probe result.

**Decision: do not write the sparse FA kernel yet.** The measured ceiling has
collapsed from ~6× to single digits, and Phase 1 costs 3–5 days.

### Revised bottleneck hunt

A 3B-active MoE at ~400 tok/s prefill is 4–5× slower than the card should do.
At 2,048 tokens per ubatch that is ~5 s per chunk, against ~0.4 s of GEMM work
at 30 TFLOPS. The missing ~4.5 s/chunk is the real target, and it is not
attention.

Leading hypothesis: **PLE page faults**. Each token gathers 16 rows from a
10.7 GiB table, and rows are ~38 bytes but page-granular, so every gather is a
4 KB page touch. 2,048 tokens × 16 = 32,768 touches per chunk; at ~100 µs of
random-read latency that is ~3.3 s — close to the missing time. The earlier
"≤2 %" estimate wrongly assumed 2 µs per 72-byte read and ignored page
granularity and cold pages.

Test in flight: `tools/bench_ple.py` at 30K, lazy reads vs `--lazy-mode off`
(whole table resident), three calls each, comparing calls 2–3.


## 4. Phase 1 — gather then FA (3–5 days) ← the pragmatic win

Do not write a fused kernel first. Materialise the selection and reuse the
existing, well-tuned FA kernel:

1. In `ggml/src/ggml-cuda/fattn.cu` dispatch: if `dst->src[5]` (kv_rows) is
   present, allocate a per-stream dense workspace and launch one gather kernel
   that copies the selected rows of K and V into it.
   - K layout `[D, H, n_kv, B]`, V transposed if needed.
   - Selection is `[2048, n_batch]` I32; output `[D, H, 2048, n_batch]`.
   - Workspace per layer, 1 stream: `2048 × (n_head_kv × head_dim) × 2 B × 2`
     ≈ a few MB. Reused across layers via the existing pool allocator.
2. Then call the ordinary FA kernel on the gathered tensors with the existing
   mask (`mask->ne[0] == n_kv_sel` already matches — see `ggml.c:5540`).
3. Advertise support in `ggml_backend_cuda_supports_op` for
   `GGML_OP_FLASH_ATTN_EXT` with `src[5] != nullptr`, guarded by the same shape
   checks as the dense path (`ggml_cuda_flash_attn_ext_supported`).
4. `src/llama-context.cpp` needs no change: once the op is supported on the
   same device as the layer, the probe enables it automatically.

Correctness oracle already exists: `tests/test-backend-ops.cpp:11150`,
`test_flash_attn_ext_kv_rows` (n_cells 2048, kv 512), which compares HIP against
the CPU reference. Run `test-backend-ops -o FLASH_ATTN_EXT`.

**Gate:** backend test green, 30K prefill improved ≥15 %, decode not worse,
T20 still 90/90.

## 5. Phase 2 — fused sparse FA (1–2 weeks, optional)

Only if Phase 1 hits a ceiling. Port the Vulkan shader logic into the
`fattn-*.cu` templates: instead of gathering, have the tile loop resolve K/V
rows through `kv_rows` and skip mask/row work for unselected cells. Keeps the
gather path as a fallback for shapes the fused kernel does not handle.

Expected extra gain over Phase 1: the gather writes ~4 MB per layer per call;
at 40 layers that is 160 MB of extra traffic per prefill pass — measurable but
not dominant. Phase 2 is an optimisation, not a prerequisite.

## 6. Phase 3 — quality and end-to-end (2 days)

Order matters; each step gates the next:

1. `test-backend-ops` + a fixed-prompt A/B against the CPU path (token-level
   equality on a 2K prompt, greedy sampling).
2. T3 (6/6), T20 (**90/90**, tokens within noise of 84,479/7,670).
3. One T240 seed: require **494/494, 0 cleanups, 0 fallbacks, 1,411 gate**,
   plus wall time and token counts vs the 2,088 s profile.
4. Only then consider the production alias.

## 7. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Row/mask off-by-one | silently wrong answers | backend test + greedy token equality |
| Per-sequence (`kv_unified`) semantics | wrong selection across slots | test with 1 slot first; we run 1 slot |
| Short-context regression | gather overhead on small prompts | gate at 635/2,969 as well as 30K |
| 2-bit model noise hides a real bug | misleading quality signal | compare tokens + logits, not just pass/fail |
| Runtime/driver instability on a new kernel | hangs | run under `gpuq`, keep b13077 as fallback |
| Workspace OOM at 118K × many streams | server refuses to start | cap gather workspace, fall back to dense |

## 8. Effort and what to do first

- Phase 0: half a day, no code.
- Phase 1: 3–5 days, ~300 lines of HIP + one support check.
- Phase 3: 2 days of gates.
- Phase 2 only if Phase 1 saturates.

Recommended first action: **Phase 0 measurement**, then decide. The single most
informative number is 30K prefill with `--kv-unified` (sparse on CPU) versus
without (dense on GPU). Everything else follows from that.
