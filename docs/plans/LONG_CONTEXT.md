# Long-context profile for planning (prepared, not enabled)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** research/implementation evidence note. Any
> harness/code change motivated by it follows `AGENTS.md` /
> `docs/CODE_QUALITY.md`: generic-only core code/prompts/comments/defaults/
> heuristics (task data under `buildchain/longscope/<task>/`), preserved
> compatibility facades/CLI/env/result contracts, regression tests for every
> failure, no new broad exception handlers (ratchet), green
> `tools/run_cpu_checks.py` + purity + ratchet + task lint + relevant
> audit/probe/GUI suites, and `gpuq` for live GPU/model runs.


Status: groundwork + measurements. Nothing here changes the production
24-file/240-file profile, which runs at `-c 32768`.

## Adopted profile (measured, 2026-12-12)

```
-ctk f16 -ctv f16 -ub 256 -b 512 -c 65536 (or 131072) --cache-ram 4096
--spec-type draft-mtp --spec-draft-n-max 3
```

| Setting | Why |
|---|---|
| **f16 KV** | q8 KV costs 2.4× prefill and 1.75× decode at 57K (951.3 vs 390.2 / 49.66 vs 28.43); at 3K the ranking reverses, so q8 stays for the 32K production profile |
| **`-b 512`** | decode **+14 % at 29K** (81.9 vs 71.8), prefill flat at 29K; production stays `-b 8192` because it is prefill-bound |
| **`--cache-ram`** | prompt reuse is what makes a repeated large context affordable (48.7K → 259 tokens, 139 s → 1.7 s) |
| 64K default | 96K comfortable, 115K measured working, 128K borderline with f16 KV |

## Why it exists

A planning stage ("read the whole repo, propose a change set") pushes prompts
well past 32K. Current measurements at `-ub 256`, MTP on:

| Context | Prefill | Decode | Wall (prefill+64 tok) |
|---:|---:|---:|---:|
| 7,844 | 1,077 tok/s | 99.8 | 8.6 s |
| 29,284 | 1,208 | 81.1 | 25.9 s |
| 57,453 | 390 | 28.4 | 149.5 s |
| 114,931 | 292 | **13.8** | 397.5 s |

The cliff is real and it is attention: prefill drops 4x and decode 6x between
29K and 115K. Inside 32K everything is cheap; past ~32K the O(n²) term takes
over.

## Options, cheapest first

1. **Stay under 32K (default).** The harness already does retrieval +
   compact targets. A planner that receives *selected* files rather than the
   whole repo avoids the cliff entirely. Zero cost, and the measured 1,208
   tok/s at 29K is the best operating point on this hardware.
2. **`-c 65536`.** Fits comfortably (KV ≈ 0.7 GiB at q8). Accepts ~2x the
   working set at ~390 tok/s prefill and ~28 tok/s decode. Good for a
   single-shot plan over a subsystem.
3. **q4 KV cache** at long context. Halves KV bytes; decode at 115K is
   KV-bound, so this is the cheapest decode lever. **Measured: no gain.**
   115K decode 13.92 (q4) vs 13.76 (q8); 57K 28.96 vs 28.43. Prefill
   unchanged (299 vs 292 / 388 vs 390). The bottleneck at long context is
   attention compute, not KV bytes. **Rejected** — quality risk for nothing.
4. **Prefix reuse across planner calls.** **Measured at 50K: works, and it is
   the answer.**

   | Call | Prompt tokens processed | Wall |
   |---|---:|---:|
   | prefix + task A | 48,762 | 138.8 s |
   | prefix + task B (same prefix) | **259** | **1.7 s** |
   | task A alone (control) | 12 | 0.6 s |

   **98.8% of the prefill work disappears** when the prefix is unchanged —
   139 s once, then ~1.7 s per subsequent call. This is what makes a planner
   with a large stable context affordable, and it costs nothing.

   Design consequence: the prompt must be ordered **stable content first**
   (system prompt, repo/context block), variable content last (the task).
   Note that the existing T20 harness saw no benefit from `cache_prompt`
   (143.4 s vs 146.5 s) because its prompts do not share a long stable
   prefix — different files, different early content.
5. **QSA sparse attention on HIP.** The model has `indexer.top_k = 2048`, i.e.
   attention over 2,048 selected cells instead of the whole cache: 57x less
   attention work at 115K. **Blocked**: `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` has
   no HIP implementation, so the graph falls back to dense over the full
   cache. Enabling it needs the gather-then-FA kernel from
   `docs/plans/KERNEL_PLAN.md` Phase 1 (3–5 days). This is the only option that changes
   the asymptote rather than shaving it.
6. **Planner on the smaller model.** The 9B prefills at ~1,190 tok/s (server)
   / 2,243 tok/s (llama-bench pp512) and is hybrid (1 full-attention layer in
   4), so it degrades less at long context. Viable if plan quality holds.

## What is prepared here

- `results/longctx-matrix.json` configs and the `bench_model.py` harness
  (supports `ctx`, `chars`, `ub`, `ctk`/`ctv`, `spec`, `topk`, `threads`).
- `tools/prefix_probe.py` for the planner cache question.
- The QSA blocker is documented above with the exact op name and the CPU
  fallback line in `llama-context.cpp:700`.

## Decision gates before enabling a planner

1. Planner prompt size distribution measured (p50/p95). If p95 < 30K, option 1
   wins and none of this is needed.
2. If p95 lands 30–60K: use `-c 65536`, accept ~28 tok/s decode, and verify
   plan quality with the existing T20/T240 gates.
3. If p95 > 60K: measure q4 KV and prefix reuse; only if both are insufficient
   does QSA become worth 3–5 days.
4. Any new profile must still pass 494/494 and the 1,411 suite before it is
   used for anything that writes code.
