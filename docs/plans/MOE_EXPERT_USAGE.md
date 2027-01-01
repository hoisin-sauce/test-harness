# MoE expert access during harness use (Qwen4-35B-A3B)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


## What was measured

Model: `Qwen4-35B-A3B-UD-IQ2_XXS` (GGUF architecture `qwen4exp`).

| property | value |
|---|---|
| blocks | 41 (40 routed MoE layers observed in the trace, layers 0-39) |
| experts per layer | 256 |
| routed experts per token per layer (top-k) | 8 |
| shared expert | present (`expert_shared_feed_forward_length = 512`), always active, not in the 256 routed pool |
| **routed active fraction per token per layer** | **8 / 256 = 3.125 %** |

The trace was collected with the fork's existing `params.cb_eval` scheduler hook
(`ggml_backend_sched_eval_callback`) on `ffn_moe_topk-<layer>` tensors, which are
the selected expert ids `[8, n_tokens]` (a strided view of the argsort output;
stride-aware reading is required).  The instrumented example is
`buildchain/llama.cpp-9b2/examples/eval-callback/eval-callback.cpp` (original
saved as `buildchain/orig-eval-callback.cpp`), built into
`buildchain/build-hip-9b2-mmq/bin/llama-eval-callback.exe` with
`buildchain/build_eval_probe.bat`.  Runner: `buildchain/moe_probe/run_probe.py`;
analysis: `buildchain/moe_probe/analyze_trace.py`; raw counts:
`buildchain/moe_probe/trace_*.json`; summary:
`buildchain/moe_probe/expert_summary_final.json`.

Three representative harness requests (temperature 0, greedy generation):

1. **Phase prompt** (executor cached prefix + manifest + API index + task +
   survey): 9,893 prompt tokens, 512 generated tokens.
2. **Design prompt** (D2 test design: spec + requirements + API index + visible
   test names): 6,246 prompt tokens, 256 generated tokens.
3. **Suffix prompt** (small cached-prefix delta): 140 prompt tokens,
   512 generated tokens.

Layer 39 is the final block: during prefill its FFN is evaluated only for the
output row(s) (1-2 tokens in the trace), so prompt-phase coverage is reported
over layers 0-38 (39 layers); generation covers all 40 layers.

## Results

### Prompt (prefill) tokens - per layer, layers 0-38

| request | prompt tokens | unique experts min/median/mean/max | % of 256 accessed | effective experts | top-8 share | top-32 share |
|---|---:|---|---:|---:|---:|---:|
| phase | 9,893 | 236 / 250 / 248.1 / 256 | **96.9 %** | 112.0 | 25.3 % | 56.8 % |
| design | 6,246 | 216 / 235 / 232.5 / 246 | **90.8 %** | 64.0 | 40.3 % | 74.4 % |
| suffix | 140 | 85 / 119 / 120.7 / 187 | **47.2 %** | 65.4 | 34.2 % | 71.2 % |

### Generated (decode) tokens - per layer, all 40 layers

| request | generated tokens | unique experts min/median/mean/max | % of 256 accessed | effective experts | top-8 share | top-32 share |
|---|---:|---|---:|---:|---:|---:|
| phase | 512 | 182 / 209 / 210.4 / 234 | **82.2 %** | 116.7 | 22.2 % | 52.5 % |
| design | 256 | 144 / 174 / 172.2 / 206 | **67.3 %** | 97.9 | 24.9 % | 57.2 % |
| suffix | 512 | 110 / 177 / 175.4 / 223 | **68.5 %** | 85.1 | 29.5 % | 63.1 % |

### Union over the three requests (16,279 prompt + 1,280 generated tokens)

Per-layer distinct experts accessed across all five phases: **min 241, median
252, mean 251.0, max 256 of 256 = 98.0 %**; 5 of 40 layers hit all 256
(`effective experts` averaged 106.7 under the combined counts).

## Interpretation

- **Per token, routing is sparse but the working set over a run is almost the
  whole layer.** Each token activates 8 of 256 routed experts (3.125 %; plus
  the shared expert).  Over a single 256-512-token generation 67-82 % of
  experts per layer are touched; a 140-token request touches 47 %; a 6-10K
  prompt touches 91-97 %; the union of just three harness requests touches 98 %
  of all 256 experts in every layer (10,040 of 10,240 expert slots).
- **Routing is skewed, not uniform.** Effective experts (perplexity of the
  routing distribution) are 64-117 out of 256; the top 8 experts take 22-40 %
  of selections and the top 32 take 53-74 %.  Greedy generation concentrates
  further than prompt prefill.
- **Implication for caching/pruning/hardware:** a cache sized for "hot" experts
  at a fraction of 256 would capture most traffic (top-32 ~ 53-74 %), but
  coverage-based eviction must serve nearly all experts over a full run; the
  decode expert traffic is not concentrated enough to drop experts without a
  measured quality loss.  This is consistent with the earlier k-slope finding
  that expert work is bounded by per-token k, not by reuse across tokens.

## Caveats

- Measurements use greedy (temperature 0) generation, matching the harness's
  request settings, on three reconstructed ls3 prompts.  Different tasks and
  longer generations will shift the exact percentages, not the per-token
  k/256 ratio or the qualitative coverage/concentration picture.
- The probe ran the `build-hip-9b2-mmq` build with qsa-bundle ROCm runtime;
  routing is the same model computation.  Traces were written cleanly
  (exit 0 after the stride and cleanup fixes).
