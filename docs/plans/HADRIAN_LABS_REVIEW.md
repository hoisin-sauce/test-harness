# Hadrian Labs online review: usable ideas for our kernel and harness

> **Status:** historical external research review, not onboarding or current
> operating rules. Start with `docs/ONBOARDING.md`, `AGENTS.md`, and
> `docs/CODE_QUALITY.md`. Any harness/code change follows those standards
> (generic-only core, compatibility preservation, regression tests, no new
> broad exception handlers, green CPU/purity/ratchet/task-lint gates; `gpuq`
> for live GPU/model runs).

Date: 2026-12-22
Scope: public output from `hadrian-labs` (New Zealand AI lab; GitHub/Hugging Face/hadrianlabs.ai). A different company, Hadrian Security (`hadrian.io` / `hadriansecurity`), is noted separately at the end.

## 1. What Hadrian Labs publishes

| Output | URL | License | What it contains |
|---|---|---|---|
| **Aether** inference engine | https://github.com/hadrian-labs/aether | MIT (C++/CUDA) | Blackwell-only (`sm_120`/`sm_121`, CUDA 13+) local MoE inference engine: mixed per-expert NVFP4+MXFP8, fused Block-16 Walsh-Hadamard, warp-parallel split plan, CUDA Graph+PDL, per-head Q/K scaling (`KVC1`), elastic KV, expert tiering/pinning, OpenAI/Anthropic API + Web Console |
| **Evals** evaluation/throughput harness | https://github.com/hadrian-labs/evals | MIT (Python) | Engine-agnostic OpenAI-compatible evaluation + speed harness, resumable JSONL, Wilson CIs + exact paired McNemar, deterministic suites, selftest |
| **Models** catalog | https://github.com/hadrian-labs/models | MIT (catalog) | `.aether` and universal `.gguf` releases with benchmark ledgers and launch commands |
| **Aether kernel benchmarks** | `aether/docs/kernel-benchmarks.md`, `src/program/kernel_bench.cpp` | MIT | Standalone synthetic MoE microbenchmark: L2 flush before every decode iteration, median over iterations, roofline % of peak, bit-exact `--verify`, JSON and profiler modes, stack/register gates |
| **Model releases (HF)** | https://huggingface.co/HadrianLabs | Apache-2.0 weights (Qwen4 derivatives) | `Qwen4-35B-A3B-Hadrian-Compact-IQ4-GGUF` (29.91 GiB, universal GGUF), `.aether` Qwen4/Inkling packs (Blackwell-only) |
| **Website** | https://hadrianlabs.ai | — | Minimal landing page (NZ lab: LLM memory systems, Blackwell inference, quantization, evals) |

There are also two upstream llama.cpp forks (`hadrian-labs/ik_llama.cpp`, `hadrian-labs/llama.cpp`) with no unique code of their own visible, and one upstream workaround for a CUDA 13.2 `cicc` miscompile in `IQ{1..3}_S` kernels.

## 2. Direct compatibility with our box

Our setup: AMD RX 9060 XT 16 GB (`ROCm/HIP`), 32 GB RAM, llama.cpp HIP builds, Qwen4-35B-A3B UD-IQ2_XXS (11.06 GiB weights + 10.73 GiB PLE/Engram table), 8-slot 262K unified-KV llama-server, long-scope harness in `tools/`.

| Hadrian artifact | Can we run/use it directly? | Verdict |
|---|---|---|
| **Aether binary / `.aether` packs / CUDA kernels** | **No.** Blackwell `sm_120`/`sm_121` + CUDA 13 only; no ROCm/HIP, no AMD support | Concepts and methodology only |
| **`evals/eval.py` + graders** | **Yes.** Pure Python, OpenAI-compatible HTTP (`/v1/chat/completions`), MIT | **Highest-value direct adoption** |
| **Qwen4 Compact-IQ4 GGUF** (`29.91 GiB`) | Technically `llama.cpp`/ROCm-compatible; 29.91 GiB is large for 16 GB VRAM + 32 GB RAM (CPU MoE + VRAM cache only) | Possible benchmark, not priority over current IQ2_XXS |
| **Aether kernel-bench methodology** | Portable (CUDAN specifics swapped for HIP/rocprof) | **High-value methodology adoption** |
| **Elastic KV / mapped pinned table / expert-tier design** | Portable design ideas for llama.cpp/our harness; code is CUDA | Medium/high-effort ideas, some quick experiments |
| **Hybrid quantizer insights** (per-expert bit rates, KVC1 scaling, fused FWHT) | Algorithms portable; kernels not | Medium-effort quant experiments |

Key hardware note: Hadrian's own docs describe their `Qwen4-35B-A3B-Single-GPU-Aether` as 27.38 GiB with 100% of experts in VRAM on a 16 GB RTX 5060 Ti (Blackwell). Our RX 9060 XT is a different vendor entirely; there is no drop-in binary path.

## 3. Highest-value thing to use: `hadrian-labs/evals`

The repo is a clean, MIT-licensed, OpenAI-compatible evaluation and speed harness that already works against `llama-server` endpoints. Relevant implementation details from `eval.py`:

- **Deterministic defaults:** `temperature=0.0`, `seed=42`, `thinking=off`, `cache_prompt=False`; optional reasoning mode with `<think>` stripping.
- **Resumable per-item JSONL logs** keyed by item ID, skipping completed IDs; `--retry-errors` purges and re-scores transient HTTP/server-error rows so final summaries report `server_errors`.
- **Statistical reporting:** exact 95% Wilson confidence intervals, two-sided exact paired McNemar p-values (`compare`), per-domain/per-level breakdowns, median decode throughput.
- **Honest speed measurement:** 3-rep median over decode fixtures and prefill depths; **injects a fresh UUID nonce every prefill repetition** so prefix-caching cannot inflate prefill speed; records `cached_tokens` from server response and reports it (verifies ~0% cached); parses llama-server `timings` fields including `prompt_ms`, `prompt_per_second`, `predicted_per_second`, `cache_n`, `draft_n`, `draft_n_accepted`.
- **Offline selftest:** verifies all deterministic graders without a running server (`python eval.py selftest`).
- **Suites:** GPQA Diamond, HumanEval/HumanEval+, MBPP+, MATH-500, IFEval (all 25 checkers), MMLU-Pro (stratified 700 default), NIAH multi-needle 4K–128K, JSON schema + tool calling.
- **Code-execution safety:** `--allow-code-exec` gate, `[sys.executable, "-I", "-B", ...]` isolated mode, per-item timeouts.

### What we should adopt in our harness

1. **Vendor/adapt `evals`** under `tools/` (keep MIT license/attribution) or wrap it for our local server. Immediately gives us apples-to-apples model/quant/kernel comparisons with CIs and McNemar instead of ad-hoc probe numbers.
2. **Add nonce + `cached_tokens` verification to our prefill benchmarks.** Our `tools/bench_prefill.py` sends a fixed `PROMPT` once; `tools/bench_ple.py` appends `# run i` but does not verify server cache behavior. Hadrian's random nonce per repetition and cached-token reporting should be copied into `bench_*.py` / `bench_harness_primed.py`.
3. **Adopt resumable JSONL + `--retry-errors` for long benchmark runs** (`bench_qwen4.py`, `ls_e2e_bench.py`-style result ledgers) so an interrupted server/GPU run does not lose completed cases and transient HTTP rows are not counted as model failures.
4. **Use Wilson CI + paired McNemar** in `docs/plans/RESULTS.md` tables where we compare seeds/quant builds (we currently report raw 5/5 or pass counts; a single mention of McNemar exists in `docs/plans/MODELS.md`, but it is not systematic).
5. **Use their eval ledger fields** (temperature, seed, thinking mode, server_errors, Wilson CI, median throughput, hardware label, launch config) as the schema for our own eval reports, matching the provenance work already started in the hardening plan.

## 4. Kernel microbenchmark methodology (portable from Aether)

`src/program/kernel_bench.cpp` is a self-contained synthetic kernel benchmark; the *method*, not the CUDA code, is useful for our HIP kernel work (`docs/plans/KERNEL_PLAN.md`, QSA/MoE/quant probes):

- **Realistic fixed geometry:** Qwen4 MoE `H=2048, F=512, E=256, K=8`, with deterministic routing seeds and preallocated weight blobs (no model file required).
- **Cold-DRAM discipline:** 64 MiB L2-flush buffer overwritten before **every** timed decode iteration (2x physical L2), so reads cannot be hidden by cache residency.
- **Statistics:** warmup then median of 30 iterations; compute achieved GB/s vs theoretical peak (from memory clock × bus width) and TFLOP/s.
- **Independent correctness oracle:** `--verify` compares fused kernels and the warp-parallel split plan against exact CPU references; reports `0` bit mismatches across `T=1,4,8,12,64`.
- **Resource gates:** compile-time stack gate + `cuobjdump -res-usage` register/spill audit (fused Hadamard uses fewer registers and zero spill).
- **JSON output and single-shot profiling mode** (`--json`, `--breakdown`, `--ncu <case>`) for automated reports and Nsight Compute capture.

Our current probes mostly measure end-to-end server tok/s; we should add a standalone HIP microbenchmark pattern with L2 flushing, median/reps, roofline %, JSON output, and a bit-exact correctness mode before trusting kernel speedups. On ROCm, `rocprofv3`/`roc-obj`/`llvm-objdump --resource-usage` are the analogues of `ncu`/`cuobjdump`.

## 5. Specific kernel/serving ideas worth testing

### 5.1 PLE/Engram table placement and page-fault reduction (high relevance)

Our `docs/plans/KERNEL_PLAN.md` revised bottleneck hypotheses point at **PLE page faults**: the 10.73 GiB per-layer token embedding/N-gram table is gathered 16 rows/token with page-granular random touches (~3.3 s/chunk estimate). Hadrian's Aether Qwen4 design takes the table seriously:

- Aether's `--ple-io ram` pins the ~10.7 GiB N-gram table in host RAM; default `--ple-io direct` streams rows from NVMe; `--resident-experts` keeps CPU-side experts in RAM instead of disk.
- `include/aether/core/mapped_table.hpp` allocates the device-readable table in mapped page-locked host memory (`cudaHostAllocMapped`) and falls back to VRAM if pinning fails; `conversation_prefault.hpp` pre-touches pages in segments on a worker before they are used.
- Their Compact-IQ4 GGUF model card recommends `-ot "per_layer_token_embd.*=CPU"` to keep the 10.73 GiB table in system RAM and `-lm none` to avoid `mmap` overhead with CPU-offloaded tensors (claiming +13 tok/s).

Our current `tools/bench_ple.py` already compared lazy vs eager (`--lazy-mode off`) PLE; `bench_prefill.py` tried `--load-mode mlock`. Still untested from Hadrian's playbook:

1. `-lm none` / equivalent load mode (no mmap) combined with CPU placement of the Engram/PLE tensor, versus default/mmap/mlock;
2. explicitly pinning/pre-faulting the PLE/Engram table pages (or staging rows into a pinned/mapped buffer) so gathers do not pay per-page fault penalty;
3. if our fork exposes per-tensor placement syntax (`-ot`/backend regex), placing `per_layer_token_embd`/Engram on CPU with q8 KV and `-fa on`.

This is a cheap experiment (flag/config matrix using existing `bench_*` with nonce/cached-token verification) that directly tests the leading remaining prefill hypothesis.

### 5.2 Per-head Q/K channel scaling (`KVC1`) to make lower-bit KV viable (high relevance)

Our `docs/plans/DECODE_LEVERS.md` measured **q8 KV costing ~37 ms/token at 99K even with QSA**, versus 21.8 ms/token for f16 KV under dense; q8 was kept only because context fits. Hadrian's Aether does:

- KV cache modes `fp16 | fp8 | int8 | nvfp4 | q4_0 | k8v4`;
- **KVC1**: optional `kv_scales` pack section applies reciprocal post-RoPE scaling to Q and K per head/channel, a technique for absorbing per-channel outliers in quantized KV.

Portable experiment for us: calibrate per-head/per-channel reciprocal scales on Qwen4 using calibration prompts, apply them before KV quantization, and test whether `q4_0` / `k8v4` / `fp8` / `int8` KV at 99K retains long-context recall/quality (NIAH/multi-needle and hidden-longscope tasks) while cutting the 37 ms/token KV cost. This targets a measured bottleneck without needing NVIDIA hardware; implementation is a llama.cpp KV-quant metadata + apply-scales change, medium effort.

### 5.3 Elastic KV growth (medium-high relevance for our fixed 262K pool)

Aether's `elastic_kv.hpp` documents sessions backing 32K cells at start (4K per slot), borrowing extra VRAM from the expert cache when a request grows and returning it afterward, with a reported ceiling line. Our harness currently reserves `-c 262144` across slots and saves/restores 386 MB slot files; `docs/plans/RADIX_CONTEXT_PLAN.md` already uses unified KV/fork to share prefixes.

Borrowable idea: grow KV allocation per active session/slot on demand from shared/pooled VRAM instead of statically reserving the full max context per the pool, and report a ceiling at startup. This is a design/implementation change in our llama.cpp KV pool (medium-high effort), potentially allowing more slots/longer context on 16 GB.

### 5.4 Mixed-precision per-expert quantization (medium effort, quality-first)

Aether supports per-expert formats/sizes: mixed `NVFP4 + MXFP8` (`v8`, e.g. 80/20 split chosen per expert), and the Single-GPU Qwen4 pack uses **STQ-PAIR1 v8** assigning each expert a bit-rate between 2.50 and 4.00 bpw, reaching 81.09% combined (n=862) at 3.10 bpw and beating/tying 4-bit builds on 7/8 benchmarks. The `expert_tier.hpp` design uses multi-class VRAM slots sized to per-expert blob sizes.

Portable idea: for our GGUF/Qwen4 quantization pipeline, select sensitive experts for higher precision (e.g. Q4/Q5/IQ3) using offline KL/Top-1/OOD calibration, keep insensitive experts at IQ2, and measure with Hadrian-style evals. We cannot use `.aether` directly and ggml mixed per-expert tensor support may need format work, but the *sensitivity-driven per-expert bit allocation* is independent of CUDA. Note their own `kernel-benchmarks.md` shows mixed v8 decode has overhead at small T (34.1% peak at T=1 vs 57.6% NVFP4), so validate on our hardware before investing in runtime kernels.

### 5.5 Fused Block-16 Walsh-Hadamard (`H_16/4`) and warp-parallel plan splitting (lower priority)

- Aether fuses a normalized Block-16 Walsh-Hadamard transform directly into register paths for NVFP4 prefill quantization and decode TMA tiles, adding <1% prefill time and zero extra global-memory round trips, while using fewer registers.
- It uses a 256-thread warp-scan `split_tile_plan` kernel (2.7–2.9 us inside CUDA Graph, down from 17.9–40.9 us standalone) and CUDA Graph + Programmatic Dependent Launch to overlap mixed-expert sub-plans.
- Relevance: if we implement Hadamard-rotated low-bit quant on HIP, fuse the 16-block transform into the existing quantization/dequant register loop (portable math, normalize /4). Warp-parallel split planning matters only if we build a mixed-expert runtime. Our `docs/plans/DECODE_LEVERS.md` measured the expert path at only ~2.4% of decode at 99K, so launch-fusion/split-plan kernel work is low priority for our current workload; decode gains would be small.

### 5.6 CUDA 13.2 `cicc` note

Aether documents a workaround for a CUDA 13.2 `cicc` miscompilation in `IQ{1..3}_S` kernels using explicit shift-and-mask byte extraction (`packed_byte`). We build ROCm/HIP, so this is not directly applicable; keep it in mind only if we add an NVIDIA/CUDA build or see a similar compiler issue in our HIP byte-packing kernels (the explicit shift/mask pattern is safe and cheap).

## 6. Suggested action order (what I would actually do)

| Priority | Action | Effort | Expected value |
|---|---|---|---|
| 1 | Vendor/adapt `hadrian-labs/evals` (MIT) for local `llama-server`: selftest, resumable JSONL, Wilson/McNemar, nonce cold-prefill, cached-token reporting | S–M | High: trustworthy model/quant/kernel A/B comparisons; reusable suite |
| 2 | Add nonce + `cached_tokens` verification and multi-rep medians to our existing `bench_*.py` probes | S | High: stops false prefill/speed wins and quantifies variance |
| 3 | Run flag matrix on Qwen4/ROCm: load-mode `none`/mmap/mlock, CPU placement and prefault/pinning of PLE/Engram table, `--moe-cache-mib`/`--cpu-moe` analogues, `-ctk/-ctv q8_0` | S | High: tests our PLE page-fault bottleneck directly |
| 4 | Build/borrow a standalone HIP kernel microbench harness with L2 flush, median/reps, roofline %, bit-exact verify, JSON/profiler modes | S–M | High for kernel credibility (QSA/MoE/quant changes) |
| 5 | KVC1-style per-head Q/K scaling calibration + lower-bit KV trial at 99K (NIAH/recall + decode timing) | M | High: targets measured 37 ms/token KV cost |
| 6 | Mixed per-expert precision QT/quant sensitivity study using evals; if ggml supports it, mixed GGUF quant | M–L | Medium-high: quality at lower bpw without kernel port |
| 7 | Evaluate elastic KV / demand-grown KV pool for our 262K unified-KV slots | M–L | Medium: VRAM/context/slot flexibility |
| 8 | Fused H16/4 in HIP quant path; warp-parallel split plan / HIP graph fusion | M–L | Low–medium: only if quant/runtime changes justify it |
| — | Do not port Aether binary/CUDA kernels or `.aether` packs; do not expect NVFP4/TMA/PDL to run on RX 9060 XT | — | Avoid dead end |

## 7. Secondary note: Hadrian Security `OpenHack` (different company)

If "Hadrian Labs" was meant broadly as Hadrian's security arm (`hadrian.io`, `github.com/hadriansecurity`, MIT), their open-source **OpenHack** is a file-based, checkpointed agent workflow for white-box security review. Its harness patterns are relevant to `longscope_twoagent.py`:

- explicit durable run state as plain files (`runs/` artifacts: recon items, router scenarios, expert results, triage decisions, findings, logs) advanced by CLI recorder commands;
- **independent triage**: the agent that proposes a finding is not the agent that admits it, and candidates must be validated by a separate stage before becoming findings;
- human-in-the-loop approval per phase transition.

Our harness already has artifact logs, planner/executor separation, oracle/hidden gates, and a design critic; the useful borrowable pieces are (a) making run state resumable/durable at phase boundaries and (b) formalizing an independent verifier/triage role for proposed edits/findings (aligns with our WP1/WP4 review goals). This is a different organization from `hadrian-labs` and has no kernel code.

## 8. Sources consulted

- https://github.com/hadrian-labs (org README/repos; API repo listing: aether, evals, models, llama.cpp forks)
- https://github.com/hadrian-labs/aether (README, docs/kernel-benchmarks.md, docs/flags.md, docs/quick-start.md, `src/program/kernel_bench.cpp`, headers `elastic_kv.hpp`, `mapped_table.hpp`, `expert_tier.hpp`, `conversation_prefault.hpp`)
- https://github.com/hadrian-labs/evals (README + raw `eval.py` v2.1)
- https://github.com/hadrian-labs/models (catalog README)
- https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Hadrian-Compact-IQ4-GGUF and `Qwen4-35B-A3B-Single-GPU-Aether` model cards
- https://hadrianlabs.ai
- Secondary: https://github.com/hadriansecurity/OpenHack and https://hadrian.io/blog/openhack-giving-defenders-the-ai-workflow-for-vulnerability-discovery

Local references used for fit assessment: `README.md`, `docs/plans/MODELS.md`, `docs/plans/KERNEL_PLAN.md`, `docs/plans/DECODE_LEVERS.md`, `docs/plans/RADIX_CONTEXT_PLAN.md`, `tools/bench_prefill.py`, `tools/bench_ple.py`, `tools/bench_harness_primed.py`.
