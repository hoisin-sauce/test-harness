
> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.
﻿# KVC kernel -> llama-server integration notes

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


Date: 2026-12-22
Scope: bridge from the standalone KVC decode kernel (`kvc_proto/`,
`kvc_serverlayout/`) into the `llama.cpp-9b2` HIP flash-attention dispatch.
Status: design + standalone server-layout kernel built; a gated experimental
integration (`GGML_KVC_ATTN=1`) is now implemented in an isolated source copy
`llama.cpp-kvc/ggml/src/ggml-cuda/kvc_attn_server.cuh` (included by
`fattn.cu` before the generic vector-kernel fallback). The isolated build
`build_kvc_opt.bat` -> `build-hip-kvc-opt` completed (`BUILD_OK`), and the
off-vs-on parity check `tools/_kvc_attn_server_check.py` is queued as gpuq job
`job-08039a94` (`kvc-attn-server-check`, output `kvc_attn_server_check.json`)
completed. Log evidence:
`KVC_ATTN: gate Q[256,1,16,1] Qnb1=16384 Qnb2=1024 K[256,256,2,1] Knb1=544 Knb2=272 Vnb1=384 Vnb2=192 dst[256,16,1,1] dstnb1=1024 mask=1 kv_rows=0 n_kv_max=259`
and `KVC_ATTN: dispatched kvc_server_attn_kernel n_ids=256 mask=1 scale=0.062500`.
Both off and on arms produced coherent answers; the 10,100-token long prompt
gave exactly `Record 0003: asset tag ALPHA-0003` in both arms (`equal_by_prompt
long=true`), while the short 32-token continuation diverged after the correct
first sentence (`...7, and 11.\n\nFind the sum...` vs `...7, and 11. A prime
number is...`, normal arithmetic-ordering difference, not corruption/echo).
Timings were not a controlled benchmark (long decode ~54.9 vs 58.1 tok/s).
Also prepared `tools/run_kvc_radix_kvcopt_probe.bat` (gpuq job `job-8015d98a`,
output `kvc_radix_kvcopt_probe.json`) with `GGML_KVC_ATTN=1`, plus
`tools/run_kvc_q51_fixed_probe.bat` (gpuq job `job-e05a2612`, output
`kvc_q51_fixed_probe.json`) using the fixed generic path with `GGML_KVC_ATTN=0`.
A v2 server check (`job-49e137ba`) adds distinct n_ids/mask dispatch logging so
the long-prompt mask-compaction path (`n_ids=259 mask=0`) is directly visible.

The radix KVC-on probe (`job-8015d98a`, `kvc_radix_kvcopt_probe.json`) completed:
the gate matched q8_0/q5_1 and dispatched on the compacted QSA path
(`K[256,1792,2,1]`, `n_kv_max=1283`, `dispatched ... n_ids=1283 mask=0`), and
c0/fork were equal in both bt0 and bt1 COW arms with normal radix accounting.
The radix-prompt completions still echoed the suffix in the q5_1 arms, matching
the generic q5_1 behavior.

The v2 server check (`job-49e137ba`) completed with distinct dispatch signatures:
```
KVC_ATTN: gate Q[256,1,16,1] Qnb1=16384 Qnb2=1024 K[256,256,2,1] Knb1=544 Knb2=272 Vnb1=384 Vnb2=192 dst[256,16,1,1] dstnb1=1024 mask=1 kv_rows=0 n_kv_max=259
KVC_ATTN: dispatched kvc_server_attn_kernel n_ids=256 mask=1 scale=0.062500
KVC_ATTN: dispatched kvc_server_attn_kernel n_ids=2051 mask=0 scale=0.062500
```
So the short prompt used the dense mask (`n_ids=256 mask=1`) and the 10.1K-token
long prompt used QSA-compacted sparse dispatch (`n_ids=2051 mask=0`). Both arms
produced coherent outputs and the long answer was exactly equal
(`Record 0003: asset tag ALPHA-0003`); decode was 56.09 -> 58.47 tok/s on the
long prompt and 55.82 -> 56.45 tok/s on the short prompt (single runs, not a
controlled benchmark). The short continuation differs after the correct first
sentence (arithmetic ordering).

The fixed-generic radix probe (`job-e05a2612`, `kvc_q51_fixed_probe.json`)
completed: q8_0/q5_1 bt0 and bt1 COW arms both have c0 == c0_fork (deterministic),
normal COW page logs (`lp_src 12..19 -> lp_dst 72..79`, refs 4/2), and the same
radix-prompt suffix echo as the custom kernel arm. However re-examination shows
the q8_0/q8_0 baseline is also semantically wrong: c0 has TAIL(alpha) but outputs
`"Branch beta: this branch keeps its own constraints, notes and merge target."`
(c1's beta tail phrase). The probe's equality check therefore tested determinism,
not correctness; baseline contamination/state handling in the radix/context path
was a live suspect at that point. This was resolved by the fresh-server/state
byte-compare probes (see section 5 below): the outputs are prompt-copy loops and
aligned prefix reuse is byte-identical to full evaluation.

## 1. Actual server KV tensor layout (verified from llama.cpp-9b2)

For Qwen4 geometry (`head_dim=256`, `n_head_kv=2`, `n_head=16`, `v_trans=false`
with flash attention):

- `llama_kv_cache::get_k()` returns a 4-D view with `ne = [256, 2, n_kv, n_stream]`
  and strides:
  - `nb[1] = ggml_row_size(Q8_0, 256) = 272 B`
  - `nb[2] = ggml_row_size(Q8_0, 512) = 544 B`
  - `nb[3] = 544 * kv_rows`
  Thus a cell row is `[kv_head 0: 272 B][kv_head 1: 272 B]` (544 B/cell).
- `llama_kv_cache::get_v()` (non-transposed) is `[256, 2, n_kv, n_stream]`:
  - `nb[1] = ggml_row_size(Q5_1, 256) = 192 B`
  - `nb[2] = ggml_row_size(Q5_1, 512) = 384 B`
  Thus a cell row is `[kv_head 0: 192 B][kv_head 1: 192 B]` (384 B/cell).
- Total unique KV per cell = 544 + 384 = **928 B** (same as the KVC prototype's
  464 B per KV head), but the real server stores **separate K and V tensors**
  with both heads adjacent per cell, not `[kv_head][cell]` flat pools.

`buildchain/kvc_serverlayout/` now implements exactly this layout in the
standalone decode/append/floor/verify harness (`kKCellBytes=544`,
`kVCellBytes=384`). It completed `job-4d61bfce` with 0 K/V byte mismatches and
FP16 error <=4.14e-5; attention medians are 30.44/58.35/118.73 us at
n=512/2048/8192, so the server layout wins only at n=512 and is slower than the
canonical pooled layout at 2048/8192. The gated server port keeps the
server-layout correctness but may later tune pooled/paged layout.

## 2. Selected rows / radix mapping

- `llama_kv_cache::set_input_attn_mask()` translates logical selected rows to
  physical rows with `row_of()` when `LLAMA_KV_BLOCK_TABLE=1`
  (`src/llama-kv-cache.cpp`), and `llama-memory-hybrid-idx.cpp` does the same
  for the QSA indexer pool.
- The KVC decode kernel consumes physical cell ids directly; the radix probe
  measured only `+0.99 us` (+4.65%) for worst-case device-side logical->physical
  gather when this is not done ahead of time, so passing pre-mapped physical
  rows is the production path.
- `bt_page_chunks()` already copies 64-cell pages of `544 B * 64` K and
  `384 B * 64` V (59,392 B per layer for both heads), matching KVC pages.

## 3. Target dispatch point

- `llama.cpp-9b2/ggml/src/ggml-cuda/fattn-vec.cuh`:
  `ggml_cuda_flash_attn_ext_vec_case<256, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1>`
  calls `ggml_cuda_flash_attn_ext_vec_case_impl` -> generic
  `flash_attn_ext_vec`.
- `fattn.cu:ggml_cuda_get_best_fattn_kernel()` chooses `BEST_FATTN_KERNEL_VEC`
  for quantized K/V with `Q->ne[1] <= 2` (decode), and uses the `use_kv_rows`
  template when `dst->src[5]` (physical row list) is present.
- Integration plan:
  1. Keep the existing generic vector path as fallback.
  2. Add a HIP-only `kvc_attn_server.cuh` with the mode-3 GQA-fused split-KV
     kernel adapted to `K`/`V` pointers and strides `sK=544`, `sV=384`,
     head offsets `272*kvh`/`192*kvh`, `ids=kv_rows` (or compact mask rows).
  3. Map Q `[256, 16]` F32 and output `[256, 16]` F32; initially pass
     `q_scale=1` and `rotate=model.attn_rot` (Hadamard already wired for
     quantized KV); add KVC1 per-channel `q_scale`/`k_inv` sidecar afterward.
  4. Gate by env (`GGML_KVC_ATTN=1`) and keep the old path for A/B; verify
     output parity vs f16/generic on a small prompt before benchmarking.
- QSA sparse integration: the Qwen4 QSA graph currently calls
  `ggml_flash_attn_ext` with `kv_rows=nullptr`, a dense top-k mask, and
  `n_kv_max = top_k->ne[0]` (`build_attn_mha` + `build_top_k_mask`). The gated
  hook now mirrors the tile sparse path: when `kv_rows==nullptr`, mask is dense
  and `0 < n_kv_max < n_ids`, it calls
  `ggml_cuda_flash_attn_ext_compact_mask()` to build the selected-row index list
  and runs the KVC kernel over that list; negative padded ids are masked to
  `-inf` inside the kernel. Built `BUILD_OK`; parity check `job-08039a94` will
  exercise the latest binary.
- The gate prints once per process:
  `KVC_ATTN: gate Q[...] Qnb1=... Knb1=... Vnb1=... dst[...] mask=... kv_rows=... n_kv_max=...`
  and `KVC_ATTN: dispatched kvc_server_attn_kernel n_ids=... mask=...`, so
  `kvc_attn_server_check.log` will show exact shapes/strides or the rejection
  reason if the gate does not match the live graph.
- Main unresolved server gap: KVC1 per-channel scaling is not yet in the server
  graph, and QSA sparse integration needs parity/benchmark validation.
  `docs/plans/KVC_RADIX_ADAPTATION.md` tracks those gaps.

## 4. Immediate verification sequence once GPU frees

1. `kvc_serverlayout/bench.json` inspected: verified 0 byte mismatches but
   30.44/58.35/118.73 us -> integration reference only.
2. `kvc_q51_probe.json` inspected: native `q8_0-q5_1` makes fork outputs equal
   (bt0 and bt1 COW). The apparent q5_1 suffix echo was resolved as a greedy
   prompt-copy loop plus batch-split numeric sensitivity, not a q5_1 storage
   regression (section 5; aligned reuse state is byte-identical to full eval).
3. `kvc_attn_server_check` v2 (`job-49e137ba`) confirmed dense short dispatch
   (`n_ids=256 mask=1`) and compacted long dispatch (`n_ids=2051 mask=0`), with
   coherent outputs and exact-equal long answer. Fixed generic and KVC-on radix
   probes (`job-e05a2612`, `job-8015d98a`) both give c0 == fork with normal COW
   logs; their radix-prompt completions are prompt-sentence copy loops, not
   q5_1-specific corruption. Timings are not yet a controlled decode benchmark;
   only after quality gates pass should T20/T240 gates run.

## 5. Resolution of q5_1 / radix-prompt echo and remaining QSA fixes (2026-12-22)

Follow-up probes: `kvc_reuse_probe.json` (job-57eb0753),
`kvc_reuse_probe2.json` (job-cd7c9f13), `kvc_fork_probe3.json` (job-25ea1ac9),
`kvc_state_compare4.json` (job-502c551c).

- **Probe confound:** `--ctx-checkpoints` defaults to 32 (`checkpoint_min_step`
  8192), so omitting it still splits long prompts at `4 + n_ubatch` / `4`
  offsets (a 593-token prompt became batches `333, 256, 4`). Probe2 also omitted
  `--kv-unified`, giving per-slot context 32768 and `QSA_LOCAL=0`. True
  single-batch testing requires `--ctx-checkpoints 0`; layout parity requires
  `--kv-unified`.
- **Byte-exact state on aligned reuse:** with `--kv-unified --ctx-checkpoints 0`,
  slot state saved after full evaluation vs prefix reuse whose prefix cut is an
  ubatch-boundary multiple (so the remaining suffix forms the same final ubatch)
  is identical:
  - contrived 1236-token prompt, cut 1024, `q8_0/q5_1`: 81,056,048 bytes,
    SHA-256 `10833ab7...`, 0 differing bytes;
  - same prompt/cut `q8_0/q8_0`: 83,033,648 bytes, 0 diffs;
  - 1450-token retrieval prompt, cut 1280, `q8_0/q5_1`: 83,635,176 bytes, 0 diffs.
- **Unaligned reuse differs numerically:** same contrived prompt, cut 1224
  (prefix evaluated as `4x256 + 200` instead of sharing a 212-token final
  ubatch): 53,371,775 of 81,056,048 state bytes differ (first diff at 700,528).
  This is FP accumulation-order change from the batch split, not q5_1 storage
  corruption.
- **Repeated text:** greedy decoding on the contrived prompt copies the 12-token
  suffix and repeats its first 4 tokens at `n_predict=16`
  (`Answer with one short sentence: which branch is this?\n\nAnswer with one`),
  or copies another prompt line. The same prompt flips among these copy outputs
  for `q8_0/q8_0` too, and partial-fork `c1` gives
  `The beta reviewer only inspects...` while solo/full/reuse give the suffix
  echo; all are prompt-sentence copies, not semantic branch answers.
- **Probe2b output parity with rebuilt binary (`job-881923af`,
  `kvc_reuse_probe2b.json`, `--kv-unified --ctx-checkpoints 0`):** aligned
  prefix reuse matches full evaluation exactly:
  - 1450-token retrieval prompt, `q8_0/q5_1`: normal == aligned
    (`Answer: ALPHA-0003\n\nThe prompt asks for the asset`); unaligned cut 1430
    changes wording (`The answer is: ALPHA-0003...`) but still answers the tag
    correctly; `q8_0/q8_0` gives the exact sentence
    `The asset tag for module 3 is ALPHA-0003.` in all three modes.
  - contrived beta, `q8_0/q5_1`: normal == aligned == unaligned
    (`The beta reviewer only inspects...`); `q8_0/q8_0`: suffix echo in all.
  - contrived alpha, `q8_0/q5_1`: normal == aligned
    (`Question: which branch is this? ... naming alpha.`); unaligned cut 1216
    flips to suffix echo - again a copy attractor, not corruption.
  This validation ran against the rebuilt `build-hip-kvc-opt` binary containing
  the `qwen4exp.cpp` local-idx/can_reuse patch.
- **Rebuilt-binary server check (`job-3846f308`, `kvc_attn_server_check.json`):**
  `GGML_KVC_ATTN=0` vs `1` both returned the exact long answer
  `Record 0003: asset tag ALPHA-0003` (`equal_by_prompt long=true`); the gate
  dispatched dense short attention (`n_ids=256 mask=1`) and QSA-compacted sparse
  long attention (`n_ids=2051 mask=0`). The short 32-token continuation differs
  only after the correct first sentence (arithmetic ordering), and single-run
  decode was 56.67 -> 58.81 tok/s on the long prompt.
- **Previous-kernel / old-bundle A/B (`job-0859ba0f`,
  `kvc_prev_kernel_check.json`):** the copy-loop/suffix echo is present without
  the new KVC kernel and in the old production bundle. On the contrived beta
  prompt, `old_bundle_q51` and `new_generic_q8_0` both emitted the exact suffix
  echo `Answer with one short sentence: which branch is this?\n\nAnswer with one`;
  `old_bundle_q8_0` emitted the exact same echo on the contrived alpha prompt.
  `new_generic_q51` and `new_kvc_q51` emitted prompt-line copies on the contrived
  prompts (`Question: ... naming alpha.`, `The beta reviewer...`, `Branch beta...`).
  All five configs answered `ALPHA-0003` on the retrieval prompt with no suffix
  echo. The previous production/generic kernel therefore has the same
  prompt-attractor behavior; the new KVC kernel neither introduced nor removed it.
- **Pre-agent/upstream kernel check (`job-c8caf2e9`,
  `kvc_original_kernel_check.json`):** the exact suffix echo is also present in
  binaries built before this session's kernel changes: `build-hip-stock`
  (`llama.cpp-latest` tree) and `build-hip-9b2-bundle` with `q8_0/q5_1` emit
  `Answer with one short sentence: which branch is this?\n\nAnswer with one` on
  contrived beta; `9b2_bundle_q88` emits it on contrived alpha; the prebuilt
  `llama-b13077-rocm` (`q8_0/q5_1`) also emits it on contrived beta. All answer
  the retrieval prompt with `ALPHA-0003`. Note: the ~130 tok/s single-stream
  figure reported earlier was measured on `build-hip-moefuse-bundle` with MTP
  speculative decoding (draft depth 5/8, 7K prompt, 512-token generations,
  q8 KV), not on the stock/9b2/b13077 builds; the stock/b13077 plain decode
  baselines were ~70 tok/s (no MTP).
- **130 tok/s `build-hip-moefuse-bundle` check (`job-c344c65e`,
  `kvc_moefuse_echo_check.json`):** this build also shows the same greedy copy
  behavior on the contrived prompt: `moefuse_q51_nomtp` and
  `moefuse_q51_mtp8` emit the exact suffix echo on contrived beta, and
  `moefuse_q88_nomtp` emits it on contrived alpha. All three configs answer the
  retrieval prompt with `ALPHA-0003` and no echo. The echo is therefore present
  across stock/old/moefuse/new kernels and is not introduced by KVC.
- **QSA patches in `llama.cpp-kvc`:** `src/models/qwen4exp.cpp` now includes
  `local_idxs` in the non-fused QSA mask path (with `-1` sentinel liveness) and
  validates `local_idxs` shape in `can_reuse()`. The isolated build
  `build-hip-kvc-opt` was rebuilt after this edit (`BUILD_OK`); validation jobs
  are noted below. Known limitation: the experimental `QSA_WARMUP_D` path uses
  process-global `g_qsa_prompt_end`, so it must not be used with concurrent
  slots/contexts (default `QSA_WARMUP_D=0` is unaffected).
- **Partial fork probe3:** c0/c0_fork deterministic; c1 partial fork outputs a
  copied prompt sentence, while solo/full/reuse yield the suffix copy on the
  same fragile prompt. No evidence of semantic fork corruption beyond prompt
  copy-attractor sensitivity; cell-layout differences (c1 tail cells after
  shared prefix) can alter numerics like any batch split.

## 6. Unified best server kernel (2026-12-22)

`kvc_attn_server.cuh` was replaced by the combined kernel described in
`docs/plans/KVC_UNIFIED_BEST.md`: canonical K8V5 single-token decode, H8 multi-query
MTP-verify chunks for Q5_1 V, per-chunk QSA compaction with GPU counts, minimal
pre-mapped-id radix path, and Q8_0 V single-token compatibility. Validation on
`build-hip-kvc-opt` under `gpuq`:

- MTP K8V5 (9,653 prompt, 128 out, draft-mtp depth 8, `--ctx-checkpoints 0`):
  off 100.45 -> on **106.23 tok/s (+5.75%)**, output identical; dispatch log
  shows `nq=9` multi-query chunks.
- Single-token K8V5 (10,100 prompt, 16 out, `kvc_attn_server_check.json`):
  off 56.77 -> on **58.66 tok/s (+3.3%)**; both answer `ALPHA-0003` (wording
  differs only by greedy arithmetic order).
- Block-table radix (`LLAMA_KV_BLOCK_TABLE=1`, 10,100 prompt): K8V5 off 56.27
  -> on **58.15 (+3.3%)**, q8_0/q8_0 off 56.53 -> on **57.75 (+2.2%)**; identical
  `ALPHA-0003` output.
- Radix branch prefill (`kvc_best_probe.json`): tail checkpoints + fork-boundary
  checkpoint give `checkpoint=1088`, `prompt_n=136` for both branches from a
  1,224-token prompt with 1,088 shared prefix (was `checkpoint=964`,
  `prompt_n=260` on the first fork), 0 fork failures, also under block table.
