# Maximum aggregate tokens/s by context-length boundary (2026-12-22)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** harness implications/probe changes related to this
> measurement follow `AGENTS.md` / `docs/CODE_QUALITY.md` (generic core code/prompts,
> no task-specific special cases; preserve compatibility/CLI/env/result
> contracts; add regression tests; no new broad exception handlers; keep
> `tools/run_cpu_checks.py`, purity, ratchet, task lint, and relevant
> audit/probe suites green; use `gpuq` for GPU/model probes and record
> provenance/evidence honestly).

Question: what is the highest aggregate multi-agent decode throughput at each
context-length boundary, and which configuration achieves it?

Method: one unified best-kernel server (`build-hip-kvc-opt/bin/llama-server.exe`,
`GGML_KVC_ATTN=1`, K=Q8_0 / V=Q5_1 canonical K8V5, throughput profile
`-b 16384 --kv-unified`, MTP draft-mtp, block table OFF, backend sampling OFF,
`--ctx-checkpoints 0`).  A named base context is primed once per boundary; K
branch contexts are forked from it; concurrent suffix completions are sent via
`/completion {context_id, suffix}`.  Arms vary K (concurrent slots), MTP draft
depth, and request-broker queueing.

Metrics:
- **aggregate decode tok/s** = `sum(predicted_n) / max(per-agent decode time)`
  (the harness `aggregate_decode_tok_s` definition; excludes suffix prefill);
- **aggregate wall tok/s** = `sum(predicted_n) / generation wall`
  (includes suffix prefill and scheduling).

## Summary table (max observed per configured context boundary)

| Configured ctx | Prompt tokens | Decode/agent | Best config | Aggregate decode tok/s | Aggregate wall tok/s | Prime prefill tok/s |
|---:|---:|---:|---|---:|---:|---:|
| 4,096 | 2,307 | 128 | K=9, draft=6, queue ON | **475.67** | 431.98 | 321.7 |
| 8,192 | 4,744 | 256 | K=8, draft=6, queue ON | **476.95** | 460.53 | 544.3 |
| 16,384 | 13,131 | 256 | K=9, draft=7, queue ON | **412.77** | 397.85 | 937.0 |
| 32,768 | 29,181 | 256 | K=9, draft=6, queue ON | **322.46** | 320.08 | 1112.2 |
| 65,536 | 60,691 | 256 | K=9, draft=6, queue ON | **250.53** | 241.49 | 1061.6 |
| 131,072 | 126,288 | 256 | K=8, draft=7, queue ON | **125.14** | 124.62 | 758.3 |
| 262,144 | 257,041 | 256 | K=8, draft=7, queue ON | **26.88** | 24.53 | 161.3 |

**IMPORTANT OUTPUT CAVEAT (verified 2026-12-22):** the synthetic repeated-prefix
prompt used for the sweep produces prompt-copy/repetition output, not functional
answers (7/8 rows in `output_check_ctx8192_kvc1.synthetic.json` contain prompt
echo markers; the same happens with `GGML_KVC_ATTN=0`).  The high draft
acceptance (~91-96%) and the ~477 tok/s maxima therefore describe degenerate
copy-mode decode, **not functional harness throughput**.  Use the table as a
relative kernel/config upper bound only; see "Output verification and harness
implications" below.

Overall maximum observed: **~477 aggregate decode tok/s** (461 aggregate wall
tok/s) at the 8K boundary, with the 4K boundary essentially tied at **475.7
decode / 432.0 wall tok/s**.  Prompt tokens are the measured `prompt_n` after
leaving capacity for the K concurrent branches; 4K uses 128-token generations so
9 branches fit; all other boundaries use 256-token generations.  The 32K row was
measured with `np=12`; the same K=9/draft=6 arm at `np=10` measured 320.53 tok/s.

Repeat note: the 4K winner was stable across 2 reps (473.85, 475.67; mean 474.76,
sd 1.29).  The 8K winner was re-run in a separate repeat job and varied
359-381 tok/s (earlier 476.95); run-to-run spread is from MTP batch grouping /
GPU state, so treat 8K as ~360-477 with max 476.95.  Single-rep values at
16K-256K are likewise max-observed, not confidence-bounded medians.

## Winning levers

1. **Request queue/broker ON (8 ms window) is the largest end-to-end lever.**
   It aligns simultaneous suffix requests so the server batches the slots
   together instead of starting them in staggered decode rounds.  At 8K,
   K=7/draft=8: queue OFF 262.78 -> queue ON 422.95 aggregate decode tok/s
   (**1.61x**).
2. **Unified KVC kernel ON with canonical K8V5 (`q8_0/q5_1`)**: at 8K
   K=8/draft=6, `GGML_KVC_ATTN=0` measured 350.72 vs ON up to 476.95 tok/s.
3. **K=8-9 concurrent branches**, not K<=7: K=9 wins at 4K/16K/32K/64K; K=8
   wins at 8K/128K/256K.  K=10/11 (with `np=12`) were lower at 8K
   (333.18 / 423.25) and 32K (286.98 / 302.09).
4. **Draft depth 5-7, usually 6**: depth 8 adds verify work without enough
   acceptance gain (8K K7/draft8 393 vs K7/draft6 434; K8/draft8 435 vs
   K8/draft6 477).  Depth 7 wins at 16K/128K/256K; depth 6 wins at 4K/8K/32K/64K.
5. **K=Q8_0 / V=Q5_1 beats Q8_0/Q8_0**: at 8K K=8/draft=6, q8_0/q8_0 measured
   297.96 vs q5_1 up to 476.95 tok/s.  Q8_0 V also lacks the KVC multi-query
   verify path.
6. **Block table OFF beats ON for aggregate decode**: at 8K K=8/draft=6,
   `LLAMA_KV_BLOCK_TABLE=1` measured 361.50 vs 476.95 tok/s with it off.  The
   shared-cell context fork path is sufficient for full-prefix fan-out here.
7. **Context scaling**: before the QSA local-window threshold (<80K configured
   ctx) throughput falls slowly with prompt length; at >=80K the auto local
   window (1024 cells) plus wider selection/mask scanning drops aggregate to
   125 tok/s at 128K and 27 tok/s at 256K.  Prefill also slows with context
   length (1.1K tok/s at 64K -> 161 tok/s at 256K), and prefix capacity limits
   the 4K/8K fill level when K branches need room for their generated tokens.

## Evidence files (all under `buildchain/agents_aggregate_probe/`)

- `summary.json`: machine-readable summary table and lever checks.
- `refine_ctx4k2.json` (job `1d1ebd8c`), `refine_ctx8k.json` (job `05e123d0`),
  `repeat_ctx8k.json` (job `676352b8`), `sweep_ctx16k.json` (job `91012daf`),
  `sweep_ctx32k_np12.json` / `sweep_ctx32k.json` (jobs `f53bbae0`,
  `3ff1bf1d`), `sweep_ctx64k.json` (job `42dcb2d9`), `sweep_ctx128k.json` (job
  `78b9df4c`), `sweep_ctx256k.json` (job `32f4ab9c`).
- Lever A/B at 8K: `ab_8k_kvc0.json` (`2fd38bbc`), `ab_8k_q88.json`
  (`bfedc43f`), `ab_8k_bt1.json` (`c8ecfdaa`), `pilot_ctx8k.json` (queue
  off/on comparison).

Reproduce probe: `tools/_agents_aggregate_probe.py` (uses context-handle suffix
requests so the prefix is not retokenized or merged with the suffix at the
tokenizer boundary).

## Large context cap with little actual context (2026-12-22)

Same 4,689-token functional retrieval prompt, K=8, draft=6, queue ON, 256
tokens/agent, changing only configured `-c` (`HARNESS_CTX`):

| Configured cap | QSA local window | Prompt prefill ms | Aggregate decode tok/s | Aggregate wall tok/s |
|---:|---|---:|---:|---:|
| 8,192 | 0 cells | 8,817 | 297.38 | 287.38 |
| 16,384 | 0 cells | 8,916 | **492.03** | 473.57 |
| 32,768 | 0 cells | 8,651 | 484.51 | 466.47 |
| 65,536 | 0 cells | 9,635 | 472.83 | 452.23 |
| 131,072 | 1024 cells | 8,819 | 465.88 | 447.25 |
| 262,144 | 1024 cells | 14,716 | **241.60** | 234.27 |
| 262,144 (repeat) | 1024 cells | 14,841 | **237.70** | 230.59 |

- A 256K cap with only 4.7K actual tokens is still ~2x slower in decode and
  ~1.6x slower in prefill than a 16K-64K cap; repeat at 256K was stable
  (241.6 / 237.7 tok/s).
- **Why:** the cap is not just an allocation limit.  The KV/allocation extent is
  used for capacity-sized per-batch bookkeeping and masking paths in the current
  code (`get_alloc_rows()`/`cells.size()` loops such as `set_input_k_shift`,
  graph reserve/input sizing, capacity-bound cell and attention-mask handling;
  plus QSA_LOCAL auto-enabling at >=80K cap adds 1024 local cells).  Attention
  itself still reads the actual ~4.7K cells/k-pool (KVC dispatch width 4,864 is
  identical across caps).  Single-stream isolation shows the split: at K=1,
  262K vs 131K cap was prefill **14.55s vs 8.69s** (+67%) but decode only
  **116.8 vs 127.4 tok/s** (~8% slower); at K=8 the multi-slot batching turns
  that cap-sized per-batch metadata/bookkeeping into a ~2x decode hit
  (241.6 vs 465.9 tok/s).
- Do not squeeze the cap too close to the working set either: 8K cap was slower
  (297 tok/s) because prompt+suffix+8 concurrent decodes approached capacity.
- All caps returned the correct `ALPHA-0003` on all 8 branches with 0 prompt
  echo (`output_check_ctx*_short.json`); 256-token greedy output repeated the
  correct answer 27 times in all rows, regardless of cap (model repetition, not
  cap/KVC corruption).
- **Prompt meaningfulness:** this cap comparison used the same structured 4.7K
  retrieval/needle prompt (records + a question), not the earlier repetitive
  "quick brown fox" synthetic prefix that produced prompt-copy garbage.  It is
  functionally verifiable (all 8 branches answer `ALPHA-0003`, zero prompt
  echo, KVC on/off match), and the cap A/B is controlled because only `-c`
  changed.  It is still a repetitive needle prompt, not a real code task; its
  ~95% MTP acceptance and 27x repeated answer make absolute tok/s optimistic.
  A naive ls1 real-code probe at ctx262144 still degenerated into prompt-copy
  repetition (92 tok/s), so real-task functional harness throughput still needs
  a quality-gated benchmark with the harness's actual system/user prompts and
  stop sequences.
- Harness takeaway: pick a cap with ~1.5-2x headroom over expected active
  tokens; for ls-like 10-16K prompts plus K7-8 worker decodes, 131072 is the
  practical harness default (64K was too tight for multi-slot cached state;
  256K pays the ~2x capacity penalty).  Reserve 262144 only for genuinely long
  contexts.

## Output verification and harness implications (2026-12-22)

`tools/_agents_aggregate_output_check.py` re-ran the winning-context path and
captured raw content (`buildchain/agents_aggregate_probe/output_check_*.json`):

- **Synthetic benchmark prompt: garbage/prompt-copy.**  At 8K K=8 draft=6
  queue ON, 7/8 rows contain prompt echo (`"BRANCH ... Agent ... Reply with ONE
  short sentence"`), with 3/8 rows having repeated 4-grams >=4.  KVC ON and
  KVC OFF produce the same copy-loop content (`output_check_ctx8192_kvc1/kvc0.synthetic.json`).
  This is the known greedy prompt-copy attractor, not KVC corruption; it also
  explains why synthetic MTP acceptance is ~95-99% and why those throughput
  numbers are inflated.
- **Real ls1 code prompt at ctx262144 (K7 draft6 queue ON, 128 tokens):**
  7/7 rows also degenerate into repeated prompt fragments (`Current file:
  whack26/research/registry.py` repeated, etc.), aggregate decode 92.14 tok/s.
  Throughput-only code benchmarks are therefore not proof of functional harness
  throughput.
- **Functional retrieval check:** at 8K cap, K8/draft6/queue ON, all 8 branches
  returned the correct `ALPHA-0003` answer with 0 prompt-echo markers
  (`output_check_ctx8192_ret256.json`, aggregate decode 297.38 tok/s, though
  long greedy 256-token continuations repeat the answer in 6/8 rows).  At 32K
  with a short clean suffix and 32 tokens (`output_check_ctx32768_ret32.json`),
  all 8 rows contained `ALPHA-0003`, 0 prompt echoes, 0 repeated-4gram>=4
  (171.06 aggregate decode tok/s).  KVC ON and OFF samples match on the
  functional prompt; a 256-token greedy degeneration row appears identically ON
  and OFF (`output_check_ctx32768_ret256*`), so it is model/prompt sensitivity,
  not the kernel.
- **Harness guidance:**
  1. Keep KVC ON with canonical K8V5 (`HARNESS_CTK=q8_0`,
     `HARNESS_CTV=q5_1`); outputs match generic/KVC-off on functional checks
     and the kernel adds decode speed.
  2. Turn `HARNESS_REQUEST_QUEUE=1` on for synchronized multi-agent waves
     (8 ms window); this is the largest aggregate lever (~1.6x at 8K).
  3. Use draft depth ~6 (not 8) and K≈7-8 workers on `np=10` (leave a slot for
     planner/parent); block table off for the full-fork shared-cell path.
  4. Use a static **131072** total context cap for the full multi-slot harness:
     `HARNESS_CTX=262144` triggers wide capacity-sized bookkeeping and QSA local
     window work and is ~2x slower in aggregate decode for the same prompt;
     `HARNESS_CTX=65536` is too tight when several slots retain 10-28K cached
     prompts (the ls3 e2e hit 18 emergency slot purges).  `131072` keeps the
     64K-class speed for short prompts while leaving headroom for multi-slot
     cached state.  Reserve 262144 only for genuinely long-context tasks
     (aggregate drops to ~125 tok/s at 128K and ~27 tok/s near 256K on the
     synthetic sweep).
  5. Pair the 131K cap with explicit LRU eviction instead of relying on the
     emergency allocator retry: the server now purges the least-recently-used
     idle slot/checkpoints when unified KV crosses its high-water mark (85% ->
     70%, `LLAMA_SRV_CTX_HIGH_WATER_PCT` / `LLAMA_SRV_CTX_LOW_WATER_PCT`), and
     the harness calls `SharedRuntime.lru_evict_idle_slots` before branch
     fan-out (80% -> 65%, `HARNESS_LRU_HIGH_WATER` / `HARNESS_LRU_LOW_WATER`),
     pinning active/leased/parent slots.  Named-context LRU (`LLAMA_CTX_MAX_IDLE`,
     default 16) and radix LRU eviction now delete idle owner contexts too, and
     trimmed checkpoints (`LLAMA_CTX_CHECKPOINT_KEEP`, default 4) avoid keeping
     32 x 63 MiB checkpoints per parked context.
  6. Do not use repetitive synthetic prompts to judge functional throughput;
     use real task prompts with stop sequences/quality checks.  Expect lower
     functional acceptance/throughput than the copy-mode maxima above, and
     re-run the harness quality gates on the new build.
