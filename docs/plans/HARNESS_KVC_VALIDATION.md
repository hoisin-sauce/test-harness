# Unified KVC build - harness-prompt durability/effectiveness validation (2026-12-22)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** validation probes are evidence logs; any harness
> code change they motivate follows `AGENTS.md` / `docs/CODE_QUALITY.md` (generic-only
> core, compatibility contracts preserved, regression tests for failures, no
> new broad exception handlers; green `tools/run_cpu_checks.py`, purity, ratchet,
> task lint, and relevant audit/probe/GUI suites; `gpuq` for live GPU/model
> runs; record provenance honestly).

Tested build/config: `build-hip-kvc-opt/bin/llama-server.exe`,
`GGML_KVC_ATTN=1`, K=Q8_0 / V=Q5_1 (K8V5), `HARNESS_NP=10`,
`HARNESS_DRAFT_N=6`, `HARNESS_REQUEST_QUEUE=1`, `HARNESS_BLOCK_TABLE=0`,
`HARNESS_SKELETON=auto`.  The initial probe/e2e runs below used
`HARNESS_CTX=65536`; section 3 re-runs with the new static `HARNESS_CTX=131072`
cap and explicit LRU eviction policy.

## 1. Actual harness prompt probe (`tools/_harness_prompt_probe.py`)

Built the real ls3 prompt shapes: `EXECUTOR_SYS` + `build_common_context`
(repo pack/skeleton) + phase header/contract/live files + survey and edit JSON
instructions. Primed each shared base, forked 3 branch slots, ran concurrent
survey + edit turns via the request broker.

KVC ON (`harness_prompt_probe_ls3_ctx65536_kvc1.json`, job `6b8b8c5a`):
- 2 rounds x 3 phases x 3 branches = **18/18 edit replies valid**, all hitting
  the expected target file, **0 template-echo edits, 0 bad paths, 0 errors**.
- Prefix reuse worked: prime 9,322 tokens; phase 2/3 primes reused with
  `prompt_n=4`; survey `prompt_n=23-27`; edit `prompt_n=5,482-5,485`.
- Server log confirmed seamless KVC dispatch (`nq=7/4/14` etc) with no errors.
- Survey JSON issue (not KVC): only 1/18 survey turns parsed as
  `{"unknowns":[...]}` because most hit the 400-token survey cap or returned
  edit JSON instead. Same class of behavior on KVC OFF (2/9); planner continues
  with empty unknowns.
- KVC OFF (`harness_prompt_probe_ls3_ctx65536_kvc0.json`, job `3fa40bea`):
  9/9 valid edits, 0 echoes/bad paths/errors; wall 148.53 s vs KVC ON 142.99 s
  (**~3.7% faster with KVC ON**). Greedy outputs differ slightly (near-tie
  arithmetic), but validity is identical.

## 2. Full ls3 end-to-end harness run (`tools/_ls3_e2e_best.py`)

- Run 1 (default `HARNESS_MUTATION=1`, job `e8f7049a`): all 4 phases resolved;
  visible/hidden gates exit 0; `oracle_ok`, `corpus_ok`, `integrity_ok`,
  `plan_valid` all true. Outcome failed **only** on the mutation check:
  mutation-strengthening reply echoed the prompt template
  (`def test_agent_phase2(): ...`, `applied=0 rejected=0`).
- Run 2 (`HARNESS_MUTATION=0`, matching the earlier `success_mut0` baseline,
  job `d0d9b200`): **rc=0, outcome=success_verified**, elapsed 946.6 s,
  agent wall 790.7 s, 4/4 phases resolved, visible/hidden exit 0,
  oracle/corpus/integrity green, L1/L2 true. Repair attempts per phase:
  `[1, 0, 0, 4]`. Timings: repair 548.8 s, act 60.2 s, tests 44.7 s.

Durability findings:
- No server crash/hang/transport errors in prompt probe or e2e; task survived
  all repair loops and completed with gates green.
- **Cap pressure caveat:** `ctx=65536` was too tight for multi-slot harness
  state during the e2e run: server logged **18 "failed to find a memory slot"
  / slot-purge retries** (e.g. purging cached 734/608-token slots) during the
  repair phase. It recovered, but caused cache loss and likely contributed to
  the long repair time (548.8 s vs earlier 175-218 s on the old bundle).
  Use **>=131072 or 262144** for full multi-slot harness/e2e workloads;
  65536 is fine for single shared-prefix fan-out with short prompts, not when
  multiple slots retain long cached prompts/checkpoints.
- Performance is mixed: prompt-level KVC ON is ~4% faster than KVC OFF; full
  ls3 e2e wall 949 s is slower than earlier old-bundle successes (749-893 s),
  largely due different repair trajectory / context purges, not a kernel fault.
- Mutation-strengthening prompt echo is a model/prompt issue (same greedy
  prompt-template echo seen elsewhere); use `HARNESS_MUTATION=0` for stable
  verified runs or harden that prompt/validator. Survey prompts at 400 tokens
  frequently truncate/return edits; consider raising `HARNESS_SURVEY_N`.

Verdict: **Effective and durable on actual harness prompts** — 18/18 valid
structure-preserving edit replies in the prompt probe, full ls3 gates/oracle/
corpus passed (`success_verified` with mutation disabled), no kernel/server
errors. Main harness caveats are prompt-level (survey/mutation-strengthening
formatting) and keeping enough context cap for multi-slot cached state.

## 3. Static 131072 cap + explicit high-water LRU policy (2026-12-22)

Changes:
- **Server occupancy accounting:** `llama_memory_used_cells()` counts used KV
  cells across streams (hybrid attention cache; max with the QSA indexer cache);
  `/contexts` `context_pool` reports `kv_used_cells` and `kv_capacity_cells`;
  the server keeps an atomic snapshot refreshed on decode/task updates.
- **Server slot LRU:** `lru_evict_idle_slot()` picks the idle slot with the
  oldest `slot.t_last_used` (now exposed in `/slots`) and clears its tokens/KV
  and checkpoints.  `enforce_ctx_high_water_lru()` runs before each decode batch
  and evicts LRU idle slots when unified KV crosses 85% of `-c` down to 70%
  (`LLAMA_SRV_CTX_HIGH_WATER_PCT` / `LLAMA_SRV_CTX_LOW_WATER_PCT`, 0 disables).
- **Radix/context/checkpoint LRU:** `radix_enforce_budget_locked()` evicts the
  least-recently-used leaf radix path and queues idle owner contexts for
  deletion (`flush_pending_context_drops`), freeing parked KV, archived host
  memory and spill files; `choose_context_slot()` unregisters a parked/archived/
  spilled context's radix path and `ensure_context_slot()` re-registers on
  attach/unarchive/restore; `context_lru_enforce_idle_limit_locked()` bounds
  non-live context handles (`LLAMA_CTX_MAX_IDLE`, default 16) by LRU eviction;
  parked/archived prompts trim checkpoints to `LLAMA_CTX_CHECKPOINT_KEEP`
  (default 4; Qwen4 checkpoints measured ~63 MiB each).
- **Harness:** `DEFAULT_CTX=131072` and GUI default 131072; e2e wrappers set
  `HARNESS_CTX=131072`.  `SharedRuntime.lru_evict_idle_slots()` /
  `lru_evict_idle_slots()` read `/contexts` occupancy and `/slots` recency, and
  erase LRU idle slots above `HARNESS_LRU_HIGH_WATER` (0.80) down to
  `HARNESS_LRU_LOW_WATER` (0.65), pinning active/leased/parent/wave slots; it is
  called before branch fan-out and parent priming.

Prompt probe rerun (`tools/_harness_prompt_probe.py`, `AGG_CTX=131072`, job
`ee48014f`, output `agents_aggregate_probe/harness_prompt_probe_ls3_ctx131072_kvc1_lru.json`):
18 requests, **17/18 valid applicable edit replies** (one branch produced 0
edits in phase 3 round 0), expected file hit 17/18, 0 template echoes, 0 bad
paths, 0 errors, wall 300.9 s (~16.7 s/request, matching the ~15.9 s/request at
65536).  Prefix reuse: prime 9,322 tokens, later phases `prompt_n=4`; survey
`prompt_n=23-27`; act `prompt_n=5,482-5,485`.  Server log had **zero**
`failed to find a memory slot`/`failed to find free space` warnings and zero
high-water/LRU purges (context stayed well under 131K).

## 4. Full ls3 e2e reruns at 131072 + LRU (2026-12-22)

All four runs used `build-hip-kvc-opt/bin/llama-server.exe`, `HARNESS_CTX=131072`,
KVC ON K8V5, `np=10`, `draft=6`, queue ON, block table OFF, `HARNESS_MUTATION=0`.
Every server log had **zero** `failed to find a memory slot`, `failed to find free
space`, `purging slot`, `high-water LRU`, or LRU context-eviction lines: the
131K cap + LRU policy completely removed the 18 emergency slot purges seen at
65536, and wall time fell from 949 s (65536 baseline) to 424-552 s.

- Job `83ae2c2b` (default script): wall 482.7 s; failed phase 1 repair budget
  because model repair replies echoed template placeholders (`src/module.py`)
  and bad paths; no context pressure/errors.
- Job `92175de4` (`HARNESS_DETERMINISTIC_FIXERS=1`): wall 552.1 s; phase 1
  resolved; phase 2 unresolved after repair budget with the same model
  template-echo / no-op repair replies; no context pressure/errors.
- Job `0be9bfd2` (`HARNESS_DETERMINISTIC_FIXERS=1`, `HARNESS_REPAIR_PREFETCH=0`,
  `HARNESS_PARALLEL_REPAIR=0`): wall 446.7 s; **4/4 phases resolved**, gates
  completed, corpus/integrity/L2 green; final visible/hidden gates failed
  (`visible=1 hidden=1`, `oracle_ok=false`) because the model implemented
  `ResearchCache.invalidate(prefix)` against the hashed `cache_key` prefix
  instead of the stored `source` column, failing the hidden source-prefix
  relations; no context pressure/errors.
- Job `9fa43314` (same + `QSA_LOCAL=0`): wall 424.2 s; same 4/4 phases
  resolved and same final `invalidate` source-prefix oracle/gate failure.

The cap/LRU objective is verified: zero emergency purges, no server errors, and
~2x faster e2e.  A fresh `success_verified` outcome was not reproduced in these
runs because of model output drift (repair template-echo replies, and on the
4-phase runs an incorrect `invalidate` implementation); this is a model/prompt
quality issue rather than context-capacity/LRU failure.  Failure evidence is
saved as `ls3_e2e_best/summary_failed_*.json` and `ls3_e2e_best/ls3_failed_*.json`.

## 5. Quant variant VRAM fit at 131072 vs 65536 (2026-12-23)

Functional harness benchmark of `UD-IQ2_XXS`, `UD-IQ2_XS`, and `UD-IQ2_S` on
the same KVC build/K8V5 format shows the 131072 cap is only comfortable for
IQ2_XXS: IQ2_XS spills ~0.8 GB extra to Windows WDDM shared GPU memory and
loses ~20-25% decode, while IQ2_S spills ~1.8 GB extra and loses ~50% decode.
Lowering `HARNESS_CTX` to 65536 recovers both XS and S to IQ2_XXS-class
decode speed (IQ2_S mean decode 34.7/36.5 -> 64.4/66.2 tok/s; QA 13K-prefix
prefill 390 -> 961 tok/s) while keeping 4/4 QA answers and valid harness
edits.  Until the 16 GB card is upgraded, choose IQ2_XXS at 131072 or run
IQ2_XS/IQ2_S at 65536; do not assume KV caches can be swapped mid-run between
quant variants.  Full details, tables, VRAM counters, and caveats:
`docs/plans/QUANT_HARNESS_BENCH.md`.
