# Qwen4 IQ2 quant variants - functional harness benchmark (2026-12-23)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** benchmark evidence; any harness code/prompt/repair
> changes derived from findings follow `AGENTS.md` / `docs/CODE_QUALITY.md`
> (generic-only core, compatibility/CLI/env/result contracts preserved,
> regression tests for every failure, no new broad exception handlers; keep
> `tools/run_cpu_checks.py`, purity, ratchet, task lint, and relevant
> audit/probe/GUI suites green; use `gpuq` for live GPU/model runs).

Functional comparison of Qwen4-35B-A3B `UD-IQ2_XXS`, `UD-IQ2_XS`, and
`UD-IQ2_S` on the real LS3 harness act prompts plus a real-code Q&A suite,
using the unified KVC build at static context caps `131072` and `65536`.
This replaces earlier synthetic repeated-prefix throughput sweeps, which
overstated usable throughput and did not check output validity.

All paths below are relative to `research/bench/whack-arch/` unless noted.

## TL;DR

- **At `ctx=131072`, IQ2_XXS is the only variant that fits comfortably enough
  to avoid heavy spill; it is also the fastest.** IQ2_XS loses ~20-25% decode
  and IQ2_S loses ~50% decode relative to IQ2_XXS at the same cap, because
  their larger trunk weights push more of the working set into Windows WDDM
  shared GPU memory (system-RAM-backed spill).
- **At `ctx=65536`, IQ2_XS and IQ2_S recover to IQ2_XXS-class speed**:
  - IQ2_XS mean decode 55.3 / 66.2 tok/s (phase 1 / phase 2), up from
    54.4 / 53.1 at 131072.
  - IQ2_S mean decode 64.4 / 66.2 tok/s, up from 34.7 / 36.5 at 131072.
  - QA prefix prefill recovers from 756 -> 993 tok/s for XS and from
    390 -> 961 tok/s for S.
- **All three variants are functionally usable in this test**: valid JSON edit
  replies, expected target files, 0 template echoes, 0 bad paths, 0 syntax
  errors, and 4/4 prefix reuse on QA. Real-code QA correct answers: IQ2_XS 4/4,
  IQ2_S 4/4, IQ2_XXS 3/4 (one file-header echo on `base_ua`).
- **Recommendation:** keep `HARNESS_CTX=131072` with IQ2_XXS for maximum
  speed; if IQ2_XS or IQ2_S quality is preferred, run them at
  `HARNESS_CTX=65536` where both are viable and roughly match IQ2_XXS@131K
  decode speed. For IQ2_S the best tuned arm was `HARNESS_DRAFT_N=8`,
  `-np 10` (section 6), giving ~105.6 avg aggregate decode tok/s, within
  ~2% of IQ2_XXS@131K (107.5). `32768` was not benchmarked.

## 1. Tested build, models, and configuration

Hardware: AMD Radeon RX 9060 XT, 16 GB (15.9 GiB usable), Windows WDDM.
`dedicated` memory is real VRAM; `shared` is the WDDM system-RAM spill pool
exposed to the GPU.

Server binary: `buildchain/build-hip-kvc-opt/bin/llama-server.exe`.

Fixed run configuration (`tools/_quant_harness_bench.py`):

| Setting | Value |
|---|---|
| Kernel | KVC ON (`GGML_KVC_ATTN=1`) |
| KV format | K `q8_0` / V `q5_1` (K8V5, 928 B/cell, 59,392 B per 64-cell page) |
| KV allocation | unified (`--kv-unified`) |
| Context cap | `131072` default; `65536` for the follow-up XS/S run |
| Parallel slots | `-np 10` |
| Speculative | MTP draft, `--spec-type draft-mtp`, `--spec-draft-n-max 6` |
| Request queue | ON (`HARNESS_REQUEST_QUEUE=1`) |
| Block table | OFF (`HARNESS_BLOCK_TABLE=0`) |
| Other | `--cache-ram 0`, `--slot-prompt-similarity 0.5`, backend sampling OFF, `HARNESS_LIVE_EVICT_PAGES=0` |

Model files (trunk + PLE shard; all three share the same hardlinked PLE shard
`SHA256 419b9385...`):

| Variant | Trunk file | Trunk size | PLE shard | Note |
|---|---|---:|---:|---|
| `iq2_xxs` | `UD-IQ2_XXS/...-00001-of-00002.gguf` | 11,876,524,128 B (11.06 GiB) | 11,520,258,240 B (10.73 GiB) | baseline |
| `iq2_xs` | `UD-IQ2_XS/...-00001-of-00002.gguf` | 12,954,108,000 B (12.06 GiB) | same hardlink | shard1 SHA256 `790e2aa9...` |
| `iq2_s` | `UD-IQ2_S/...-00001-of-00002.gguf` | 14,020,075,616 B (13.06 GiB) | same hardlink | shard1 SHA256 `b3564a92...` |

Shared MTP draft: `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` (1,578,429,920 B).
Model load wall time ranged from 29.25 s (XXS) to 35.37 s (S).

## 2. Methodology

Benchmark script: `tools/_quant_harness_bench.py` (env knobs: `QBENCH_CTX`,
`QBENCH_VARIANTS`, `QBENCH_OUT`, `QBENCH_QA_ONLY`, `QBENCH_NP`, `QBENCH_DRAFT`).

### 2.1 Harness act suite (decode/prefill benchmark)

- Uses the actual LS3 harness act prompts, not a repeated-prefix synthetic
  prompt.
- Two phases, 3 concurrent branch slots per phase, **1,400 generated tokens
  per branch** (4,200 predicted tokens per phase).
- Phase 1 primes a 9,298-token shared common context; phase 2 reuses that
  prime (`prime_n=4`) and forks branch slots with ~5,479 / 5,473 prompt
  tokens.
- Each branch reply is parsed as harness edit JSON and validated:
  valid applicable edits, expected target file hit, template echoes, bad
  paths, edits applied to a scratch workspace copy, syntax check of changed
  files, and real visible LS3 tests.
- **Decode metrics:** mean decode tok/s = arithmetic mean of per-branch decode
  rates; aggregate decode tok/s = total predicted tokens / summed decode time
  for branches with timings. **Prefill metrics:** mean prompt tok/s.
- Phase 1 prime prefill rate and QA 13K-prefix prefill rate are the cleanest
  prefill comparisons; phase 2 per-branch prefill means can be skewed by
  concurrency/scheduling and are shown separately.

### 2.2 Real-code Q&A suite (functional + prefix reuse check)

- Builds a **13,295-token shared prefix** from four real `whack26/research`
  source files (`cache.py`, `pipeline.py`, `base.py`, `catalog.py`).
- Asks four exact short-answer questions on fresh QA slots, one per question:
  `api_cache`, `20`, `cache_key`, `DEFAULT_USER_AGENT`.
- Checks exact expected answer on the first non-empty line, no prompt echo,
  and 4/4 prefix reuse (subsequent questions evaluate only 34-43 prompt
  tokens).
- The clean QA results come from the QA-only rerun (`QBENCH_QA_ONLY=1`). The
  QA numbers in the original v2 JSON were affected by a too-aggressive
  single-`\n` stop sequence that returned empty/1-token answers; that bug was
  fixed (stop removed, first non-empty line parsed) before the QA-only rerun.
  The harness_act results in v2 are unaffected.

### 2.3 Artifacts and jobs

| Artifact | `gpuq` job | What |
|---|---|---|
| `buildchain/quant_harness_bench/quant_harness_bench_20261223_v2.json` | `job-2d6754b4` | Full 131072 run, XXS/XS/S: harness_act + QA (QA superseded) |
| `buildchain/quant_harness_bench/quant_qa_only_131k.json` | `job-27a2a1ae` | Clean QA-only rerun at 131072, XXS/XS/S |
| `buildchain/quant_harness_bench/quant_harness_bench_ctx65536_xs_s.json` | `job-7d473d33` | Full 65536 run, XS/S: harness_act + clean QA |
| `buildchain/vram_kv_headroom_probe/result.json` | earlier probe | XXS 131K VRAM headroom / concurrency probe |

Reproduce:

```powershell
# full 131072 run, all variants
$env:QBENCH_VARIANTS="iq2_xxs,iq2_xs,iq2_s"
python tools/_quant_harness_bench.py

# QA-only at 131072
$env:QBENCH_QA_ONLY="1"; $env:QBENCH_OUT="quant_qa_only_131k.json"
python tools/_quant_harness_bench.py

# full 65536 run, XS/S
$env:QBENCH_CTX="65536"; $env:QBENCH_VARIANTS="iq2_xs,iq2_s"
$env:QBENCH_OUT="quant_harness_bench_ctx65536_xs_s.json"
python tools/_quant_harness_bench.py
```

Wrap GPU runs in `gpuq submit --notify --cwd research/bench/whack-arch ...`
as usual.

## 3. Results

### 3.1 Full 131072 run (harness_act + clean QA)

Metric note: in this section and section 6, `aggregate_decode_tok_s` is
computed as total predicted tokens / branch phase wall, so it **includes the
branch prompt-prefill time** as well as decode. Section 7 reports the
decode-only aggregate separately (from per-request decode timings) and sweeps
concurrent stream count.

| Variant | Load s | Phase | Mean decode tok/s | Aggregate decode tok/s | Mean prompt tok/s | Valid edit rows | Applied edits | Visible tests passed* |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| IQ2_XXS | 29.26 | 1 | **72.09** | **112.33** | 375.34 | 3/3 | 9 | 0 |
| | | 2 | **63.50** | **102.71** | 495.67 | 3/3 | 11 | 3 |
| IQ2_XS | 33.83 | 1 | 54.35 | 93.02 | 335.57 | 2/3 | 6 | 0 |
| | | 2 | 53.06 | 88.24 | 301.40 | 3/3 | 5 | 2 |
| IQ2_S | 35.37 | 1 | 34.65 | 47.50 | 121.73 | 3/3 | 9 | 3 |
| | | 2 | 36.50 | 47.99 | 181.95 | 3/3 | 8 | 3 |

\* `visible_test_passed_total` summed over branches; each branch runs 3
visible tests. Failures were the API-semantics tests
(`test_constructor_schema_isolates_instances`,
`test_prefix_invalidation_removes_source_rows`), not infrastructure or parse
failures. The only invalid row was IQ2_XS phase 1 branch 0, whose 1,400-token
reply began with `{"edits": [...]` but was truncated/incomplete JSON
(`has_edits_key=false`), so no edits were parsed; the same branch failed the
same way at 65536, so it was not context/VRAM related.

Per-branch decode tok/s at 131072:

| Variant | Phase 1 (b0/b1/b2) | Phase 2 (b0/b1/b2) |
|---|---|---|
| IQ2_XXS | 72.97 / 71.34 / 71.95 | 63.06 / 65.28 / 62.15 |
| IQ2_XS | 52.54 / 51.81 / 58.71 | 56.64 / 50.65 / 51.90 |
| IQ2_S | 34.75 / 33.60 / 35.59 | 37.31 / 35.61 / 36.57 |

Clean QA-only rerun at 131072:

| Variant | QA correct | Prompt echoes | Prefix reuse | 13,295-token prime prefill |
|---|---:|---:|---:|---:|
| IQ2_XXS | 3/4 (`base_ua` echoed file header) | 1 | 4/4 | 16.311 s, 815.3 tok/s |
| IQ2_XS | 4/4 | 0 | 4/4 | 17.589 s, 756.1 tok/s |
| IQ2_S | 4/4 | 0 | 4/4 | 34.067 s, 390.3 tok/s |

QA decode rates (16 tokens per question) are dominated by fixed overhead and
are not meaningful throughput measurements.

### 3.2 Full 65536 run (XS/S)

| Variant | Load s | Phase | Mean decode tok/s | Aggregate decode tok/s | Mean prompt tok/s | Valid edit rows | Applied edits | Visible tests passed* |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| IQ2_XS | 33.89 | 1 | 55.30 | 98.57 | 382.35 | 2/3 | 6 | 0 |
| | | 2 | 66.19 | 104.64 | 591.41 | 3/3 | 12 | 3 |
| IQ2_S | 33.90 | 1 | 64.42 | 107.12 | 525.57 | 3/3 | 10 | 0 |
| | | 2 | 66.21 | 105.34 | 327.05 | 3/3 | 10 | 3 |

\* Same truncated JSON on XS phase 1 branch 0 as at 131072. One XS phase 2
branch reported `prompt_n=14,771`, `predicted_n=1,285`, no per-row timing
(while its elapsed 38.14 s matched the other branches); it was excluded from
mean/aggregate rate calculations, so that phase's `total_predicted_n` was
4,085 instead of 4,200. All three branches produced valid edits (4 each).
Phase 2 mean prompt tok/s is noisy (841.6 and 341.3 on the two timed
branches); phase 1 prefilling and QA prime prefill are the steadier prefill
comparisons.

Per-branch decode tok/s at 65536:

| Variant | Phase 1 (b0/b1/b2) | Phase 2 (b0/b1/b2) |
|---|---|---|
| IQ2_XS | 53.49 / 52.74 / 59.66 | n/a (1,285 pred) / 66.18 / 66.21 |
| IQ2_S | 66.86 / 62.57 / 63.82 | 65.86 / 65.35 / 67.44 |

QA at 65536:

| Variant | QA correct | Prompt echoes | Prefix reuse | 13,295-token prime prefill |
|---|---:|---:|---:|---:|
| IQ2_XS | 4/4 | 0 | 4/4 | 13.390 s, 993.3 tok/s |
| IQ2_S | 4/4 | 0 | 4/4 | 13.842 s, 960.9 tok/s |

### 3.3 131072 vs 65536 comparison

| Variant | Mean decode (ph1/ph2) | Aggregate decode (ph1/ph2) | Mean prefill (ph1/ph2) | QA prime prefill |
|---|---|---|---|---:|
| IQ2_XXS @ 131K | 72.09 / 63.50 | 112.33 / 102.71 | 375.3 / 495.7 | 815.3 tok/s |
| IQ2_XS @ 131K | 54.35 / 53.06 | 93.02 / 88.24 | 335.6 / 301.4 | 756.1 tok/s |
| **IQ2_XS @ 65K** | **55.30 / 66.19** | **98.57 / 104.64** | **382.4 / 591.4** | **993.3 tok/s** |
| IQ2_S @ 131K | 34.65 / 36.50 | 47.50 / 47.99 | 121.7 / 182.0 | 390.3 tok/s |
| **IQ2_S @ 65K** | **64.42 / 66.21** | **107.12 / 105.34** | **525.6 / 327.1** | **960.9 tok/s** |

Summary deltas from lowering the cap to 65536:

- **IQ2_XS:** mean decode +13% (avg 53.7 -> 60.8 tok/s), aggregate decode
  +12%, phase-1 prefill +14%, QA prime prefill +31%.
- **IQ2_S:** mean decode +84% (avg 35.6 -> 65.3 tok/s), aggregate decode
  +123%, phase-1 prefill +332% (121.7 -> 525.6 tok/s), phase-2 prefill +80%,
  QA prime prefill +146% (390.3 -> 960.9 tok/s).
- At 65536, both XS and S are at or slightly above IQ2_XXS@131K decode speed,
  with IQ2_S phase-1 prefill the fastest measured prefill (525.6 tok/s).

### 3.4 VRAM evidence (Windows GPU adapter memory counters)

Values are `adapter_dedicated_mb / adapter_shared_mb` from the Windows
`GPU Adapter Memory(*)` counters (process counters showed the same trend).
The card's dedicated VRAM counter sits near the 16 GB cap under load;
**growth in `adapter_shared_mb` is the WDDM spill signal**, not an on-chip
shared-memory figure. The absolute shared value also includes host-mapped
buffers such as PLE, so compare changes between variants/caps.

| Variant @ ctx | After load | After harness phases | After QA |
|---|---:|---:|---:|
| IQ2_XXS @ 131072 | 15,686.3 / 2,000.8 | 16,105.9 / 3,758.3 | 16,105.9 / 3,771.1 |
| IQ2_XS @ 131072 | 16,203.7 / 2,513.1 | 16,325.0 / 4,568.9 | 16,325.0 / 4,581.7 |
| IQ2_S @ 131072 | 16,209.8 / 3,525.6 | 16,321.5 / 5,590.9 | 16,322.6 / 6,131.4 |
| IQ2_XS @ 65536 | 15,827.2 / 623.0 | 16,247.3 / 2,380.5 | 16,249.4 / 3,458.5 |
| IQ2_S @ 65536 | 15,814.1 / 1,654.7 | 16,235.2 / 3,938.8 | 16,236.3 / 4,484.0 |

At 131072, adapter shared memory grows from XXS ~3.76 GB (after phases) to
XS ~4.57 GB (+0.81 GB) to S ~5.59 GB (+1.83 GB), tracking the larger trunk
files and the measured slowdown. Lowering to 65536 cuts after-phase shared
memory to 2.38 GB for XS (-2.19 GB) and 3.94 GB for S (-1.65 GB), which
matches the speed recovery.

Earlier XXS headroom probe at `-c 131072` (`buildchain/vram_kv_headroom_probe/result.json`)
showed the same baseline: idle after start 15,557.7 MB dedicated / 1,978.5 MB
shared; after a sequential slot 15,976.7 / 3,215 (adapter); after 2 concurrent
slots 15,977.7 / 3,744.6; after 4 concurrent slots 15,978.7 / 4,274.1; final
idle 15,978.7 / 4,274.1. IQ2_XXS already has essentially no VRAM headroom at
131072 even before XS/S's larger trunks.

## 4. Findings and recommendations

1. **The KVC kernel is not the cause of the low IQ2_XS/IQ2_S numbers at
   131072.** All variants run the same KVC build, K8V5 format, and flags. The
   slowdown matches WDDM shared-memory growth from the larger quantized trunk
   weights once the 16 GB card is saturated.
2. **At 131072 use IQ2_XXS** for the best measured decode and prefill speed. It
   fits only barely (dedicated counter pinned near the cap, ~3.8 GB adapter
   shared during work), so there is little headroom.
3. **If IQ2_XS or IQ2_S is preferred, lower `HARNESS_CTX` to 65536.** Both
   recover to IQ2_XXS-class decode speed there; S's prefill recovers by
   ~2.5-3.3x. A 32768 cap was not measured and may reduce S's shared spill
   further, but would shrink the usable context budget.
4. **Functional validity is comparable across the three variants in this
   suite:** 0 template echoes, 0 bad paths, 0 syntax errors, 100% expected
   file hit on valid rows; only one XS branch per run hit a 1,400-token JSON
   truncation. QA is 4/4 for XS/S and 3/4 for XXS (one prompt-header echo),
   but four questions are too few to rank quant quality. Use perplexity or a
   larger task suite for a quality decision; these numbers only establish
   functionality and speed/VRAM fit.
5. **Do not plan a mid-run model swap expecting KV reuse across quants.**
   IQ2_XXS/IQ2_XS/IQ2_S share architecture, tokenizer, KVC layout, and PLE
   shard, but their KV states are produced by different weights and are not
   interchangeable. Research approaches for cross-model KV reuse (ridge
   mappers, selective layer recomputation such as DroidSpeak, adapter-aware
   reuse) require explicit calibration/transfer support and quality
   validation; none is implemented in this harness. The practical choice is
   to pick the variant and context cap up front.

## 5. Caveats

- Single run per variant/config; no repeated trials or error bars. Decode
  rates under 3 concurrent branches have normal scheduling variance; phase 2
  prefill means are especially noisy (e.g. IQ2_XXS phase 2 branch 2 at
  821 tok/s vs ~333 for the others).
- QA decode throughput is not a benchmark (16 tokens per question, four
  questions). QA is useful for exact-answer/prefix-reuse/echo checks only.
- Visible test totals are low across all variants because generated edits
  only partially satisfy the API semantics; this benchmark does not claim a
  fresh `success_verified` harness e2e run. See `docs/plans/HARNESS_KVC_VALIDATION.md`
  for the separate 131K cap/LRU validation and its model-output caveats.
- The v2 full-run QA scores are superseded by the QA-only rerun due to the
  stop-sequence parsing bug described in section 2.2.
- One IQ2_XS@65536 phase-2 branch reported a 14,771-token `prompt_n` and
  1,285 predicted tokens with no timing fields; it was excluded from the
  mean/aggregate rate math, and its three branches still produced 4 valid
  edits each.
- Windows shared-memory counters include host-mapped PLE and other GPU
  buffers, not only KV pages; compare the trend between variants/caps rather
  than treating the absolute shared number as pure KV spill.
- Only `HARNESS_CTX=131072` and `65536` were tested for these variants;
  `32768` remains untested.

## 6. IQ2_S parameter sweep at 65536 (2026-12-23)

Job `job-b49de49d` ran five arms with `tools/_quant_param_sweep.py`, each in
a fresh `_quant_harness_bench.py` process at `ctx=65536`, variant `iq2_s`,
K8V5, MTP ON, queue ON, block table OFF, `b=16384`, `ub=256`. The benchmark
was fixed first so `QBENCH_DRAFT` reaches both the harness-act requests
(previously hardcoded to `draft_n=6`) and QA requests. Load times in this
sweep were 6.5-8.1 s because the model files were warm in the OS cache; cold
loads in the main runs were 29-35 s. Outputs:
`buildchain/quant_harness_bench/quant_params_s_ctx65k_<arm>.json`.

| Arm (`draft`, `np`) | Phase 1 agg | Phase 2 agg | Avg agg decode | Avg mean decode | Phase wall sum | Act total incl. prime | QA | QA prime prefill | Valid edit rows | Rejected edits | Visible tests passed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d6, np10` | 104.97 | 103.50 | 104.24 | 64.04 | 80.60 s | 93.33 s | 4/4 | 952.9 tok/s | 6/6 | 1 | 5 |
| `d3, np10` | 99.79 | 100.19 | 99.99 | 59.79 | 84.01 s | 97.80 s | 3/4 | 956.8 tok/s | 6/6 | 2 | 5 |
| `d4, np10` | 103.22 | 103.12 | 103.17 | 62.08 | 81.42 s | 94.25 s | 4/4 | 953.2 tok/s | 5/6 | 0 | 3 |
| **`d8, np10`** | **107.22** | **103.91** | **105.56** | **64.40** | **79.59 s** | **93.61 s** | **4/4** | **957.9 tok/s** | **6/6** | **0** | **6** |
| `d8, np8` | 94.69* | 103.91 | — | — | 77.70 s* | 90.44 s* | 4/4 | 948.2 tok/s | 6/6 | 1 | 3 |

\* `d8, np8` is not a valid win: phase 1 branch 1 reported `prompt_n=14,839`,
only `predicted_n=730`, no timings, `valid_applicable_edits=1`,
`applied=0`, `rejected=1`; total predicted was 3,530 instead of 4,200. Its
phase-2 aggregate (103.91) was identical to `d8, np10`, so `np8` gave no
reliable speedup and correlated with a degraded branch. Keep `np=10`.

All arms had 0 template-echo rows, 0 bad-path rows, and 0 syntax-error rows.
`d8, np10` is the best tuned IQ2_S arm: best average aggregate decode, lowest
phase wall sum, clean 6/6 edits with 0 rejected, QA 4/4 with 0 echoes, and
6 visible tests passed (sum across branches) versus 5 for `d6`. The gain over
`d6` is only ~1-2% on aggregate decode and inside this bench's usual
run-to-run noise (~1.5 tok/s mean decode), so `d8` and `d6` are effectively
tied; `d3` (suggested by an external RTX 5060 Ti IQ2_S setup with q4_0 KV and
`np1`) is clearly slower here. Draft acceptance at `d8` was roughly 80-85%
(about 1,205-1,218 accepted out of 1,440-1,547 draft tokens per branch);
`d6` accepted about 1,149-1,191 of 1,250-1,496.

### 6.1 IQ2_S@65K (tuned `d8, np10`) vs IQ2_XXS@131K

Both use the same 2-phase × 3-branch × 1,400-token harness-act prompts.
"Phase agg" is total predicted tokens / phase wall for the concurrent
branches; "Act total incl. prime" adds the shared-base prime wall time.
Prime lengths differed slightly (IQ2_S 9,360 tokens vs IQ2_XXS 9,298 tokens),
so compare rates as well as wall times.

| Metric | IQ2_XXS @ 131072 | IQ2_S @ 65536 (`d8, np10`) | Delta |
|---|---:|---:|---:|
| Phase 1 aggregate decode | 112.33 tok/s | 107.22 tok/s | XXS +4.8% |
| Phase 2 aggregate decode | 102.71 tok/s | 103.91 tok/s | S +1.2% |
| Avg per-phase aggregate decode | 107.52 tok/s | 105.56 tok/s | XXS +1.9% |
| Avg per-branch mean decode | 67.80 tok/s | 64.40 tok/s | XXS +5.3% |
| Phase wall sum (2 phases) | 78.28 s | 79.59 s | S +1.7% wall |
| Act total incl. shared prime | 91.83 s | 93.61 s | S +1.9% wall |
| Combined phase-only throughput (8,400 tokens) | 107.31 tok/s | 105.54 tok/s | XXS +1.7% |
| Combined act throughput incl. prime | 91.48 tok/s | 89.73 tok/s | XXS +1.9% |
| QA exact answers | 3/4 (one file-header echo) | 4/4 (0 echoes) | S cleaner |
| QA 13K-prefix prefill | 815.3 tok/s (clean QA-only run) | 957.9 tok/s | S +17.5% (indicative) |
| After-phase adapter VRAM (ded / shared) | 16,105.9 / 3,758.3 MB | 16,268.9 / 3,953.1 MB | similar, both near 16 GB cap |

**Bottom line:** on aggregate execution speed IQ2_S@65K with tuned draft
depth 8 and `np=10` is essentially tied with IQ2_XXS@131K — about 1-2% slower
on aggregate decode and total act-suite wall time, with phase 2 slightly
faster and QA prefix prefill faster, and slightly cleaner QA/rejection counts.
The tradeoff is context capacity: IQ2_S uses half the context cap (65,536 vs
131,072) and the same near-16-GB VRAM footprint. Full LS3 e2e wall time has
not yet been measured for IQ2_S; the existing 131K e2e walls for IQ2_XXS
(421.8-549.4 s across four runs) are repair/output-trajectory dominated and
not directly comparable without a paired IQ2_S e2e run.

## 7. Concurrency sweep: optimal stream count for generation speed (2026-12-23)

Job `job-424e2eb0` ran `tools/_quant_concurrency_sweep.py`: one real LS3
harness-act phase per arm, `QBENCH_ACT_N=600` generated tokens per branch,
draft depth 8, `np=10`, K8V5, MTP on, queue on, block table off, all slots
erased/re-primed between arms. `k` is the number of concurrent branch
streams; k=10 uses all `-np 10` slots simultaneously.

Two different throughput definitions are shown:

- **Pure decode aggregate** = total predicted tokens / slowest branch decode
  time, derived from each request's `predicted_per_second` (excludes prompt
  prefill). This is the true generation-speed aggregate.
- **Incl-prefill phase aggregate** = total predicted tokens / full branch
  phase wall (includes the ~5,479-token branch prompt prefill). This is the
  same definition as `aggregate_decode_tok_s` in sections 3-6.

### 7.1 IQ2_XXS @ 131072

| k streams | Phase wall | Total pred | Pure decode agg | Incl-prefill agg | Mean per-stream decode | Mean prefill | After-phase adapter VRAM (ded/shared MB) | Errors |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.93 s | 600 | 96.0 tok/s | 54.9 tok/s | 96.0 | 1168 | 16,138 / 3,215 | 0 |
| 2 | 19.56 s | 1,200 | 181.4 tok/s | 61.4 tok/s | 90.8 | 778 | 16,140 / 3,752 | 0 |
| 3 | 25.60 s | 1,800 | 213.9 tok/s | 70.3 tok/s | 72.5 | 530 | 16,142 / 4,828 | 0 |
| 4 | 35.02 s | 2,400 | 177.2* tok/s | 68.5 tok/s | 52.8 | 254 | 16,106 / 4,674 | 0 |
| 5 | 42.44 s | 3,000 | 261.7 tok/s | **70.7 tok/s** | 53.1 | 242 | 16,106 / 4,707 | 0 |
| 6 | 53.61 s | 3,600 | 263.2 tok/s | 67.2 tok/s | 44.5 | 195 | 16,112 / 4,741 | 0 |
| **8** | 71.14 s | 4,800 | **272.6 tok/s** | 67.5 tok/s | 36.7 | 161 | 16,126 / 4,818 | 0 |
| **10** | 88.21 s | 6,000 | **272.8 tok/s** | 68.0 tok/s | 29.1 | 128 | 16,136 / 4,904 | 0 |

\* k=4 showed an unexplained slow branch (44.3 vs ~55 tok/s) and is below the
k=3/k=5 trend; treat it as run variance rather than a real optimum.

- **Pure generation throughput saturates at k=8-10**: ~273 tok/s, only ~0.1%
  difference between k=8 and k=10, and ~4% above k=5-6. Going k=10 lengthens
  per-request time to ~87 s for 600 tokens and costs ~86 MB more shared
  memory, so **k=8 is the practical sweet spot**; all 10 slots concurrently
  works but does not improve aggregate generation speed.
- **Throughput including branch prefill is flat at k=3-10** (67-71 tok/s),
  peaking at k=5; adding streams beyond ~5 mostly increases total work/wall
  time linearly because each stream pays its own ~5,479-token prefill.

### 7.2 IQ2_S @ 65536

| k streams | Phase wall | Total pred | Pure decode agg | Incl-prefill agg | Mean per-stream decode | Mean prefill | After-phase adapter VRAM (ded/shared MB) | Errors |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.03 s | 600 | 97.1 tok/s | 54.4 tok/s | 97.1 | 1129 | 16,267 / 2,869 | 0 |
| 2 | 19.36 s | 1,200 | 169.3 tok/s | 62.0 tok/s | 85.4 | 755 | 16,268 / 3,406 | 0 |
| 3 | 27.26 s | 1,800 | 184.6 tok/s | 66.0 tok/s | 65.0 | 451 | 16,269 / 3,953 | 0 |
| 4 | 36.79 s | 2,400 | 165.0 tok/s | 65.2 tok/s | 47.8 | 379 | 16,234 / 4,327 | 0 |
| 5 | 44.72 s | 3,000 | 205.4 tok/s | **67.1 tok/s** | 45.7 | 238 | 16,235 / 4,360 | 0 |
| 6 | 57.75 s | 3,600 | 172.7 tok/s | 62.3 tok/s | 32.5 | 192 | 16,240 / 4,394 | 0 |
| **8** | 72.79 s | 4,800 | **235.9 tok/s** | 65.9 tok/s | 33.4 | 163 | 16,255 / 4,472 | 0 |
| 10 | 82.95 s | 4,562 | 205.6 tok/s | 55.0 tok/s | 30.7 | 102 | 16,264 / 4,558 | 3 |

- **k=8 is the stable optimum for IQ2_S@65K** in this test: 235.9 tok/s pure
  decode aggregate, 4,800/4,800 tokens, 0 request errors. It is ~14% lower
  than IQ2_XXS@131K at k=8.
- **k=10 exceeds the 65,536 context budget and fails.** The server log shows
  high-water LRU evicting idle slots at 55,739/65,536 (85.1%), then
  `failed to find a memory slot for batch of size 90`, fallback to
  `n_batch=64`, and three branches throwing
  `speculative batch index 64/72/81 is not inside the current sub-batch
  [0,64)` (HTTP 500); those branches generated only 118-124 tokens, and total
  predicted fell to 4,562/6,000. The 10-stream configuration is not viable for
  IQ2_S at 65K with these prompt sizes.
- Pure decode has the same saturation shape: k=5-8 range, with k=8 best and
  k=10 failing; incl-prefill throughput is roughly flat ~65-67 tok/s for
  k=3-8 and drops at k=10.

### 7.3 1,400-token validation (job `fefe02d9`)

Re-ran k=6,7,8 with the standard 1,400 generated tokens per branch
(`quant_concurrency_validate_1400.json`):

| Variant @ ctx | k | Phase wall | Total pred | Pure decode agg | Incl-prefill agg | Mean per-stream decode | Valid rows / notes |
|---|---:|---:|---:|---:|---:|---:|---|
| IQ2_XXS @ 131K | 6 | 69.43 s | 8,400 | 229.2 tok/s | 121.0 tok/s | 40.4 | 5/6, 0 errors |
| IQ2_XXS @ 131K | 7 | 85.04 s | 9,800 | 265.0 tok/s | 115.2 tok/s | 38.9 | 7/7, 0 errors |
| **IQ2_XXS @ 131K** | **8** | 97.22 s | 11,200 | **287.9 tok/s** | 115.2 tok/s | 37.1 | **8/8, 0 errors** |
| IQ2_S @ 65K | 6 | 78.48 s | 8,400 | 183.0 tok/s | 107.0 tok/s | 32.9 | 4/6, 0 errors |
| **IQ2_S @ 65K** | **7** | 92.99 s | 9,800 | **220.8 tok/s** | 105.4 tok/s | 33.3 | **6/7, 0 errors** |
| IQ2_S @ 65K | 8 | 95.45 s | 8,637/11,200 | 204.0* tok/s | 90.5 tok/s | 31.2 | **degraded: context/LRU purges** |

\* k=8 IQ2_S total is incomplete (8,637/11,200 tokens); its rate is not a
clean aggregate. Server log shows high-water LRU purging slots 9 (9,325
tokens), then slots 1 and 0 (~14,849 / 14,998 tokens) during decode; two
branches ended at only 194 and 43 predicted tokens, `valid_edit_rows=3/8`,
one bad path, and the next phase had to re-prefill the 9,325-token common
base. At 600 tokens k=8 had fit (4,800/4,800), but at 1,400 tokens its
context exceeds 65,536 and is not viable.

### 7.4 Concurrency conclusion

- **IQ2_XXS@131K:** **k=8 validated at 1,400 tokens**: 287.9 tok/s pure
  decode aggregate, 11,200/11,200 tokens, 8/8 valid rows, 0 errors. At 600
  tokens, k=10 tied k=8 (272.8 vs 272.6 tok/s) but added latency/VRAM; k=8 is
  the recommended setting. For end-to-end throughput including prefill,
  k=5-8 are all ~115-121 tok/s at 1,400 tokens, with k=6 slightly highest
  (121.0) and k=5 the 600-token peak (70.7).
- **IQ2_S@65K:** **k=7 is the maximum reliable/fastest tested setting at
  1,400 tokens** (220.8 tok/s pure decode, 9,800/9,800 tokens, 0 errors).
  k=8 works only at shorter 600-token generations and degrades badly at
  1,400 tokens due to context/LRU purges; k=10 fails in both. For
  multi-phase/full harness usage with retained slots/checkpoints, k=6 may be
  safer if 65K capacity is shared.
- **Caveat:** valid_edit_rows at 1,400 tokens vary by model output (some
  branches emitted invalid JSON), so these tables measure speed and
  context/latency behavior, not quality. Also, real harness runs may not have
  8-10 independent branch requests available at once; the optimal stream
  count only helps when enough parallel phases/attempts exist to fill slots.

## 8. MTP ablation at k=3 and k=8 (600 tokens, job `2499150c`)

MTP-off control (`QCONC_MTP=0`, no draft context, `speculative.n_max` omitted)
against the matching 600-token sweep arms. Same one-phase harness-act prompt,
K8V5, `draft=8` when MTP on, `np=10`.

| Variant @ ctx | k | MTP off pure decode agg | MTP on pure decode agg | Pure decode speedup | MTP off mean/stream | MTP on mean/stream | MTP off incl-prefill / wall | MTP on incl-prefill / wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ2_XXS @ 131K | 3 | 129.7 tok/s | 213.9 tok/s | **1.65×** | 43.3 | 72.5 | 60.8 tok/s / 29.60 s | 70.3 tok/s / 25.60 s (1.16× faster) |
| IQ2_XXS @ 131K | 8 | 186.6 tok/s | 272.6 tok/s | **1.46×** | 23.7 | 36.7 | 67.6 tok/s / 70.97 s | 67.5 tok/s / 71.14 s (~same) |
| IQ2_S @ 65K | 3 | 128.7 tok/s | 184.6 tok/s | **1.43×** | 43.0 | 65.0 | 58.1 tok/s / 30.96 s | 66.0 tok/s / 27.26 s (1.14× faster) |
| IQ2_S @ 65K | 8 | 174.2 tok/s | 235.9 tok/s | **1.35×** | 21.9 | 33.4 | 66.7 tok/s / 71.99 s | 65.9 tok/s / 72.79 s (~same) |

- MTP improves **pure decode** by **1.65× at k=3** and **1.46× at k=8** for
  IQ2_XXS@131K; **1.43×** and **1.35×** for IQ2_S@65K. Per-stream mean decode
  improves ~1.5-1.7×. This is smaller than the earlier single-stream
  harness-context A/B (~2.0-2.3×), because larger concurrent verify batches
  reduce MTP efficiency.
- Draft acceptance on the MTP-on sweep was ~84-88% of drafted tokens for
  IQ2_XXS and ~76-80% for IQ2_S (~0.86-0.87 accepted per generated token).
- **End-to-end phase throughput including prefill is essentially unchanged at
  k=8** (67.6 vs 67.5 tok/s XXS; 66.7 vs 65.9 S) because prompt prefill
  dominates when all 8 streams are active; MTP still helps wall time at k=3
  by ~14-16%.
- MTP also costs VRAM: after-phase adapter memory was ~14.55 GB dedicated /
  0.70 GB shared (XXS MTP off) vs ~16.13 GB / 4.82 GB (MTP on); similar for
  IQ2_S (15.35 GB / 0.51 GB off vs 16.26 GB / 4.47 GB on). MTP's draft
  context is a major part of the 131K/65K WDDM pressure.

## References

- Benchmark script: `tools/_quant_harness_bench.py`
- Concurrency sweep: `tools/_quant_concurrency_sweep.py`,
  `buildchain/quant_harness_bench/quant_concurrency_sweep.json`
- Results: `buildchain/quant_harness_bench/`
- KVC cap/LRU validation: `docs/plans/HARNESS_KVC_VALIDATION.md`
- Cross-model KV reuse research (context for section 4, item 5):
  - NVIDIA closed-form linear KV mapper, arXiv:2608.03893 -
    https://arxiv.org/abs/2608.03893
  - CacheBridge serving system, arXiv:2609.00891 -
    https://arxiv.org/abs/2609.00891
  - Universal context-reuse layer, arXiv:2608.30963 -
    https://arxiv.org/abs/2608.30963
  - DroidSpeak selective layer recompute, arXiv:2411.02820 -
    https://arxiv.org/abs/2411.02820
  - Cross-quant KV handoff experiments:
    https://okuvshynov.github.io/articles/kv-cache-transfer-gemma4.html
