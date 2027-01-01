# TurboQuant + radix KV cache: harness A/B evaluation (2026-12-28)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

Scope: decide whether adding a TurboQuant-style low-bit KV quantizer on top of
our existing radix/shared-prefix cache would produce a measurable harness gain,
and validate with real harness prompts. No harness core code or production server
config was changed; all new experiment scripts/data are under
`research/bench/whack-arch/buildchain/turboquant_eval/`.

## TL;DR

- **No measurable harness gain for the current default workload.** Under a
  matched A/B on real LS3 harness prompts (3 phases x 2 rounds x 3 concurrent
  branches, 1,400-token edit replies), a 4-bit rotated KV cache (`q4_0/q4_0`,
  the same 576 B/cell byte budget as 4-bit TurboQuant with per-32 scale) was
  **slightly slower** than the existing K8V5 KVC build: wall 470.93 s vs 464.52 s
  (+1.4%), with 16/18 vs 18/18 applicable edit replies and two q4 branches
  producing no parseable edit reply (likely truncated/malformed JSON at the
  1,400-token cap).
- The only clear benefit is **VRAM capacity**: K/V cache drops from 1,500 MiB to
  900 MiB at 131,072 cells (600 MiB saved; KVC attention KV 1,160 -> 720 MiB,
  QSA indexer K cache 340 -> 180 MiB). Dedicated GPU memory after load dropped
  by the same 601 MB, but Windows WDDM shared usage was identical (2,868 vs
  2,866 MB after the run) and there were no context purges/errors in either arm,
  so the saved memory did not convert into throughput.
- Attention is a small share of harness decode/prefill: existing timing shows
  `FLASH_ATTN_EXT` at 1.85% of op time; canonical KVC decode is 34.65/51.06/
  107.16 us at 512/2048/8192 selected cells vs ~17 ms/token of non-attention
  work. Even a perfect 1.61x byte reduction in attention buys only ~1-2% of
  full decode and <1% of harness wall time.
- TurboQuant's extra machinery over what we already run is not free: llama.cpp
  already applies Hadamard rotation to quantized KV (`n_rot_k=256`, `n_rot_v=64`;
  KVC custom path also applies FWHT; KVC1 scaling exists in the standalone
  prototype but is not in the server graph). TurboQuant would need a full
  rotation + Lloyd-Max/QJL codebook, a new KV type and page-chunk layout, append
  and multi-query decode kernels, and indexer/page/checkpoint handling. The
  4-bit simulation already gives normalized relative MSE ~0.0094 for uniform
  per-block quantization vs 0.00073 for K8V5 (~13x), while 3-bit Lloyd-Max is
  ~0.035 (~48x) and 2-bit ~0.117 (~160x); our existing synthetic proxy does not
  even show Lloyd-Max 4-bit beating uniform 4-bit unless carefully normalized.
- **Recommendation:** do not add TurboQuant for the current 131K harness profile.
  If the strategic goal is larger contexts or more long-lived concurrent
  contexts, prototype only a 4-bit attention-KV format (keep the QSA indexer
  higher precision), with a KVC-style split-KV/multi-query kernel so it does not
  fall back to the slower generic `q4_0` vec kernel, then gate on harness prompt
  validity/QA before considering it. Re-evaluate 3-bit/2-bit only with strong
  model-quality evidence; they are likely too lossy for exact code-edit work.

## 1. What already exists in our custom kernels / radix cache

- `buildchain/kvc_proto/` + `kvc_attn.hip`: standalone KVC1 + FWHT-256 +
  asymmetric rotated K8V5 (K=Q8_0 272 B/row, V=Q5_1 192 B/row, 464 B per
  cell/KV head, 928 B/cell for 2 KV heads). Includes fused append, GQA
  split-KV sparse decode, H8 multi-query for MTP verify (1.42-2.23x for NQ=2/4),
  and a radix/COW mapped-id probe (+0.99 us worst-case id gather).
- `buildchain/llama.cpp-kvc/` + `kvc_attn_server.cuh`: gated server integration
  (`GGML_KVC_ATTN=1`) consuming pre-mapped physical rows/compacted sparse masks;
  `--kv-unified` radix forks share cells; opt-in block-table 64-cell pages,
  COW forks, host archive/paged state, radix tail checkpoints (see
  `docs/plans/KVC_UNIFIED_BEST.md`, `docs/plans/RADIX_PREFIX_CACHE.md`, `docs/plans/KVC_SERVER_INTEGRATION.md`,
  `docs/plans/KVC_RADIX_ADAPTATION.md`).
- Canonical K8V5 decode is at the practical random-scatter floor for 464 B rows:
  memory-only floor 14.30/30.13/59.81 us; no exact K8V5 variant reaches 2x.
  A hypothetical 3-bit 480 B/cell floor probe measured 11.73/16.57/30.25 us,
  but that is a byte-format change with ~50x synthetic MSE and no model quality
  validation (H5 in `docs/plans/MODERN_OPT_RESEARCH.md`).
- Attention rotation is already in the llama.cpp server KV path: logs report
  `n_rot_k = 256` and `n_rot_v = 64` for quantized KV, with FWHT/rotation
  matrices initialized as GPU tensors. The cache also uses 64-token radix nodes
  (`server_tokens::hash_block_size = 64`) and KVC cells align with 64-cell pages.

## 2. Byte/quality accounting for TurboQuant

At Qwen4 geometry (10 full-attention layers, 2 KV heads, head_dim 256) and
131,072 cells:

| KV format | Attention KV | Indexer K pool | Target total | Draft (unchanged) | per 64-cell page (10 layers) |
|---|---:|---:|---:|---:|---:|
| K8V5 K q8_0 / V q5_1 | 1,160 MiB | 340 MiB | 1,500 MiB | 150 MiB | 768,000 B (593,920 attn + 174,080 idx) |
| q4_0 / q4_0 (4-bit proxy) | 720 MiB | 180 MiB | 900 MiB | 150 MiB | 460,800 B (368,640 + 92,160) |

Per-(cell, KV head) for K+V (512 values): K8V5 464 B = 7.25 bits/value; 4-bit
with 2 B/32 scale 288 B = 4.5 bits/value (1.61x smaller); 3-bit 224 B = 3.5
bits/value (2.07x); 2-bit 160 B = 2.5 bits/value (2.90x).

Synthetic rotated-channel relative MSE (`kvc_merge/kv_quant_sim.py`):

| | K8V5 | uniform4 (q4_0-like) | LM4 | LM3 | LM2 |
|---|---:|---:|---:|---:|---:|
| Gaussian | 0.00073 | 0.00940 | 0.01193 | 0.03482 | 0.11729 |
| outlier channels | 0.00051 | 0.00858 | 0.01910 | 0.04459 | 0.13023 |

This is only a distortion proxy, not Qwen4 accuracy. It is consistent with the
prior H5 note: 4-bit is the only plausible low-bit step; 3-bit is already ~48x
baseline MSE and 2-bit ~160x. The q4_0 proxy is also conservative on quality
because the server uses the same KV type for the QSA indexer cache; a targeted
TurboQuant implementation could leave the indexer at q8/f16, but main attention
KV still carries 4-bit quantization error.

## 3. Matched A/B on real harness prompts

Scripts: `buildchain/turboquant_eval/tq_prompt_probe.py` (prompt builder
`EXECUTOR_SYS + build_common_context + phase_contract_text + live_files_for_phase`
from the harness; 3 LS3 phases x 2 rounds x 3 concurrent branches; shared base
prime + slot forks; survey 400 tokens; edit turn 1,400 tokens; validates JSON
edit replies, expected target file, template echoes, bad paths, errors).
Both arms use the same production benchmark flags (`HARNESS_CTX=131072`,
`np=10`, MTP depth 6, unified KV, `-b 16384`, draft KV q8_0/q5_1, draft ubatch
64, request queue, `LLAMA_MTP_SHARE_COMPUTE=1`):

- **baseline**: `ctk=q8_0, ctv=q5_1`, `GGML_KVC_ATTN=1`
- **4-bit proxy**: `ctk=q4_0, ctv=q4_0`, `GGML_KVC_ATTN=0` (KVC gate rejects
  q4_0, so llama.cpp generic vec attention path is used)

| Metric | K8V5 KVC | q4_0 / q4_0 | Delta |
|---|---:|---:|---:|
| Wall (s) | 464.52 | 470.93 | +1.4% slower |
| Sum of round walls (s) | 740 | 752 | +1.6% slower |
| Mean edit-turn wall/branch (s) | 47.53 | 46.76 | -1.6% (within noise) |
| Total generated tokens | 17,142 | 16,040 | -6.4% |
| Predicted tokens/s over edit-turn wall | 20.04 | 19.06 | -4.9% |
| Valid applicable edit rows | 18/18 | 16/18 | -2 rows |
| Expected target file hit | 18/18 | 16/18 | -2 rows |
| Template-echo rows / bad-path rows / request errors | 0 / 0 / 0 | 0 / 0 / 0 | same |
| Prime prefill (phase1/2/3) tok/s | 714.7 / 857.2 / 878.7 | 761.8 / 863.6 / 881.8 | same within noise |
| VRAM dedicated after load (MB) | 15,383.9 | 14,782.9 | -601.0 MB |
| VRAM dedicated after run (MB) | 15,796.0 | 15,194.7 | -601.3 MB |
| VRAM shared after run (MB) | 2,865.9 | 2,868.0 | +2.1 MB (no spill relief) |
| Logical KV cells used at end | 58,408 / 131,072 | 57,361 / 131,072 | same |

Full JSON: `tq_prompt_probe.py` outputs `probe_prod_base_q8_0_q5_1_kvc1.json`
and `probe_prod_q4_0_q4_0_kvc0.json` in this directory; raw server logs
`server_probe_prod_*`. Summary helper: `summarize_probe.py`.

Observations:
- **Sharing modes active in both arms:** `--kv-unified` was on (`kv_unified=true`)
  and MTP target/draft compute-buffer aliasing was on (`LLAMA_MTP_SHARE_COMPUTE=1`;
  both server logs print `MTP context will share target compute buffers` and the
  same 1,012.53 MiB compute buffer size). That sharing is a llama.cpp
  scheduler/allocator change (`ctx_compute_share` / `ggml_backend_sched_set_shared_compute`),
  not a modification to Windows WDDM. It removes the duplicate draft compute
  buffer equally in both arms; q4_0 only changes KV storage bytes, not the
  sharing policy. The `shared` VRAM counter that stayed flat is WDDM's
  system-RAM/mapped pool (which includes host-mapped PLE/driver buffers), not an
  indicator that compute-buffer or radix sharing is inactive.
- q4_0 saved the predicted 600 MiB of target KV+indexer capacity at 131K, but
  shared WDDM usage stayed identical and the 131K context never hit high-water
  LRU / purges. The saved headroom was not converted to throughput.
- q4_0 did not speed decode/prefill in this matched run; the generic q4_0 vec
  attention path has no KVC split-KV/multi-query kernel and runs at or below
  K8V5 speed despite 1.61x fewer bytes. A custom TurboQuant kernel would need to
  recover at least that gap, then can only benefit from the attention-share
  ceiling (~1-2% of decode, <1% of harness wall).
- Quality: two q4_0 branches returned edit replies that began as JSON but parsed
  to zero applicable edits (both at the 1,400-token cap), while baseline had
  18/18 valid rows. No template echoes or bad paths in either arm. Survey-turn
  output format also drifted under both matched runs (strict `unknowns` JSON
  match 0/18 baseline vs 3/18 q4), so survey schema is not a clean quality
  signal. The loss of two edit replies is a real quality-risk flag, not a proven
  causal TurboQuant result; Lloyd-Max/QJL/indexer-precision choices would need
  direct A/B validation before production use.

## 4. Full LS3 e2e attempt

Script `buildchain/turboquant_eval/tq_ls3_e2e.py` was queued for a matched
baseline vs q4_0 full LS3 e2e A/B, but the baseline arm exceeded 11.6 minutes
without finishing phase 2 repair attempts under the tuned server flags (the
harness repair trajectory dominates wall time and adds model-drift noise). Both
jobs were cancelled rather than monopolize the shared GPU; the controlled real
harness prompt-probe A/B above already exercises the same harness prompt
builders, concurrent branch forks, 1,400-token edit turns and reply validation
across all three LS3 phases and showed no gain. Full e2e is useful later only as
a final quality gate for a specific TurboQuant implementation, not as a
TurboQuant-vs-baseline speed test.

## 5. Bottom line

For the harness's current 131K-context, 10-agent work profile, TurboQuant on
top of radix cache is **memory capacity headroom, not a speed or quality win**:
radix cache already eliminates duplicated prompt-prefix cells and K8V5 is
already 2.2x smaller than FP16; another 1.61x KV reduction saves 600 MiB but
does not reduce shared spill or harness wall time, while adding a new KV format,
rotation/codebook kernel, page/COW/serialization plumbing, and measurable
quality risk. Do not implement it for current defaults. If memory capacity for
longer contexts/concurrency becomes the binding product constraint, prototype
4-bit attention-only KV with a KVC-style split-KV kernel and keep the indexer
cache at higher precision; require the harness prompt-probe and full e2e quality
gates before accepting it.
