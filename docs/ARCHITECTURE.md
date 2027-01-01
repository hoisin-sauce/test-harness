# Local model architecture for whack-26-scale work

Status: MVP measured on the RX 9060 XT. Local-only: no cloud LLM or embedding
calls. The product's `LLMClient` seam now has a local llama.cpp adapter and
local `model2vec` embeddings; the coding-agent path is a separate harness.

> **Current harness architecture:** this file describes the earlier local-model
> product architecture. Start new-agent work with `docs/ONBOARDING.md`, `AGENTS.md`,
> and `docs/CODE_QUALITY.md`; run/restore tasks with
> `tools/run_tasks.py` (see `docs/TASK_RUN_CLI.md`). The maintained harness code lives
> under repository-root `harness/` (`config`, `context`, `compat`, `runtime/`,
> `prompting/`, `analysis`, `editing`, `repair/`, `phase/`, `runner/`, `gui/`,
> `design/`, `invariant/`) with legacy facades in `tools/` (`longscope_twoagent.py`
> / `longscope_task.py` / `design*.py` / `invariant_tests.py`). Treat the rest
> of this document as background/provenance only.

## 0. Engineering quality requirements (all agents)

New agents must read `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` before
changing code or docs. In particular:

- core `harness/` and maintained `tools/` code, prompts, comments, defaults,
  and docstrings stay generic; task data stays under
  `buildchain/longscope/<task>/`;
- preserve compatibility facades, CLI/env/result formats, and monkeypatch
  behavior; add regression tests for every failure;
- no new broad exception handlers; keep `harness/quality_ratchet.py`, purity,
  task lint, and `tools/run_cpu_checks.py` green;
- new code belongs in `harness/<area>/` or `tools/contract_repair/`
  (fixer metadata/order in `contract_repair/registry.py`), with config/state
  passed through `HarnessConfig`/`RunContext`/`PhaseContext`;
- update the relevant docs (including `docs/HARNESS_MISTAKES.md` for lessons) in the
  same change and report verification evidence.

## 1. Roles and measured routing

| Role | Primary | Why | Measured |
|---|---|---|---|
| Router | rules + Qwen3-0.6B LoRA | resident, cheap; rules cover exact symbol/command cases | 68.1% held-out (base 0.0), 0.71 s/query, 120 s train |
| Planner | Qwen3.6-35B-A3B IQ2, 32K | best agentic/coding scores that fit; 3B active | 80 tok/s c1; T3 6/6, 5 seeds 3/5 |
| Coder / patcher | Qwen3.6-35B-A3B IQ2, ub1024 | multi-file, exact patches | T1 5/5 (8.8 s warm); T3 3/5 seeds |
| Coder (cheap) | Qwen3.5-9B UD-Q4_K_XL | 6.8 GiB, 45 tok/s; single-file/test | T1 5/5 (13-23 s warm); T3 3/5 seeds |
| Single-function patcher | Qwen3-4B LoRA Q4_K_M | 5.8 GiB, 73 tok/s; exact replacement | held-out 81->88%; T1 5/5; T3 0/5 |\n| Test writer | Qwen3.5-9B → 35B escalation | fast, strong instruction following | HumanEval 100% low / 95% medium on the earlier slice |
| Reviewer | gpt-oss-20b + 35B | independent second opinion; long context | gpt-oss 85 tok/s, 32K |
| Repo QA | Qwen3.5-9B + targeted symbol retriever | exact symbols from index, model selects | **12/12 in 10.8 s** |
| Summarizer | 9B / 0.6B | cheap state cards | 0.7 s router; 45 tok/s 9B |
| Embeddings | model2vec potion-base-8M, 256d | fully local, no quota | 0.5 s for a batch; doctor PASS |

Do **not** use Qwen3.8-27B Q2 as a coder on this box: measured c1 5.36 tok/s
(samples 19.8/5.4/3.1), long 22.1; it fits but is too slow for the patch loop.
Keep it as an offline quality reviewer only if its quality is proven.

## 2. Context strategy: retrieve, never ingest

- 322 files / 76K lines; no 32K model holds it.
- **Implemented:** `agent/repo_index.py` builds a SQLite + tree-sitter index
  (**4,492 symbols**) with file, symbol, kind, line range, signature, doc and
  imports; ranks by query terms, prefers `whack26/` sources over tests, and
  returns exact current snippets. Wired into the patcher as deterministic
  `index_first`; 9B-full open-ended T8 improved 12/32 → 14/32.
- Repo map: personalized PageRank over the import graph seeded by task terms,
  rendered as signatures + line ranges (~3-5K tokens). Aider's approach.
- Retrieval: exact grep/FTS for symbols and tracebacks; graph for callers;
  embeddings last.
- Context pack: failing test last, target function + imports, acceptance
  criteria, 3–5K repo map, state card. Never send `stats_engine.py` whole.
- Patch protocol: `replace_text`/structured diff for ≤5 files; full file blocks
  only for new/small files. Verify exact old text; reject test/config edits.
- Test output: `pytest -q --tb=short -x` parsed into failure cards, 4K cap.

## 2b. Multi-file step DAG (T8)

Free-form tool loops do not scale to 8 files on a 32K local model: the 35B
spent 40 turns reading and never edited. The working protocol is a
retrieve→pack→patch DAG:

1. A task file lists the target files, a per-file focus, and 12 ordered
   implementation steps.
2. For each step, send only a targeted excerpt of the file (imports + windows
   around the spec's symbols, ~18K chars max), the spec, and the step.
3. The model returns JSON exact-anchor `old_text`/`new_text` edits, or a full
   `create` for a new file. The harness applies edits transactionally:
   syntax check, **module import check**, rollback on failure.
4. A second self-check call asks for any missing parts of the step, or
   `{"done": true}`.
5. After all steps, run the visible tests and repair only files mapped from
   failing test names. Tests are read-only and hidden tests grade.

Measured on the 8-file research-source allowlist: **13–14 of 22 hidden
contracts** pass for the 35B with one repair round; the 4B adapter and
gpt-oss are lower (6–14/32 in the TDD variant). This is the current
multi-file boundary: 2-file T3 passes 6/6, 8-file T8 is partial.

## 3. Execution and verification

- Git worktree per task; base SHA recorded.
- Apply patch → AST/compile → targeted pytest → impacted tests → full suite.
- Repair budget: 3 attempts per failure cluster, 2 outer cycles; same failure
  twice → change model/strategy.
- Tests and `conftest.py`/`pyproject.toml` are read-only; hash-pin public tests;
  hidden tests stay outside the agent context; new tests must fail on base and
  pass on patch.
- Anti-hacking: AST scan for new skip/xfail/deleted asserts, no target mocking,
  coverage must not drop.

## 4. Orchestration and model swapping

State machine: `INTAKE → TRIAGE → PLAN → RETRIEVE → PATCH → TEST → REPAIR →
REVIEW → HUMAN → MERGE/DONE`.

- Batch by model: plan 10 tasks → code 10 → review 10. Loading a 35B costs
  **27–34 s idle** (78.9 s under CPU load); 9B **14–18 s**. Never swap inside a
  repair loop.
- Memory: 35B IQ2 ~12 GiB; 9B ~6.8 GiB; 0.6B router ~1.5 GiB. 9B + router can
  co-reside; 35B runs alone. 27B fits but is too slow.
- Fallback: 35B → 9B → gpt-oss; invalid tool JSON twice → plain-text patch;
  three tool errors → human.
- Prompt registry: YAML per role/version with SHA-256, schema, sampler; record
  prompt hash, quant, seed, tokens, swap time in JSONL.

## 5. Fine-tuning per role

Measured: Qwen3-0.6B LoRA router, 1,320 examples / 329 steps / 120 s, 0→68.1%
held-out role accuracy, 0.71 s/query, adapter 5.0M trainable params.

Measured: Qwen3-4B patcher LoRA, 967 train rows from 1,192 verified mutations,
121 optimizer steps / **1,025 s**, bf16 LoRA r16, **11.35 GiB peak**, adapter
33.0M params. Held-out execution **81% → 88%** (100 rows, McNemar p=0.21);
T1 **5/5 seeds**, T3 **0/5**; Q4_K_M 2.33 GiB, 72.85 tok/s c1. It is a
single-function specialist, not a multi-file agent.

Measured: **Qwen2.5-Coder-7B QLoRA** (4-bit NF4, r16), 963 rows, **121 steps /
3,324 s (55.4 min)**, **11.35 GiB peak**, adapter 40.4M params. T1 **5/5**
both base and adapter; T3 **0/4 vs 0/5**; T6 **3/5 vs 2/5**; T8 exact-patch
**0/5 vs 4/5**. The adapter is a real larger-role win on exact multi-file
patching, at the cost of more fallbacks (10.4 vs 6.0 of 29) and a T6
regression. It does not fix the open-ended tool loop.

Measured: **Qwen3.5-9B QLoRA** (4-bit NF4, r16), 610 rows at max_len 512,
**153 steps / 3,986.9 s (66.4 min)**, **13.72 GiB peak**. Served as a 55.5 MB
GGUF LoRA on the base 9B Q4. T1 **5/5**; T3 **3/5 → 5/5**; T6 **5/5** (slightly
faster); T8 exact-patch **3/5 → 4/5** and 1,025 s → 634 s. This is the
strongest larger-role adapter: it fixes the two-file tool loop and improves
8-file exact execution, though T1 becomes much more verbose (430 → 2,021
tokens) and slower (50 → 114 s).

**Hardware block for weight tuning 35B/gpt-oss:** 35B-A3B 4-bit weights are
**16.30 GiB alone**, before embeddings, LoRA state or activations; scaled from
the measured 9B activation basis the total is 50+ GiB. gpt-oss-20b is 4-bit
9.78 GiB + 1.08 embeddings + ~18.4 activation = **30+ GiB**, and the
Unsloth/gfx1200 kernels are unstable on this ROCm stack. The 9B QLoRA at
13.72 GiB is the practical ceiling; calculation in
`finetune/memory_budget.py`, output `results/hardware_block.txt`.

Feasible next on 16 GB:
- 7B QLoRA: **done** (Qwen2.5-Coder-7B, 4-bit NF4, 11.35 GiB, 55 min).
- 9B QLoRA: **done** (Qwen3.5-9B, 4-bit NF4, 13.7 GiB, 66 min).
- 20B gpt-oss and 35B-A3B: **not trainable on 16 GB**; their role tuning is
  inference-side (quant, context, reasoning effort, prompts). MTP is absent in
  the 35B GGUF; EAGLE-3 on gpt-oss exceeded 16 GB.

## 6. Measured recipe

**Qwen3.6-35B-A3B UD-IQ2_M, 32K q8 KV, FA on, `--fit off`, `-ub 1024 -b 4096`:**

| Metric | Value |
|---|---:|
| c1 decode | 79.96 tok/s |
| Prefill 4K / 16K | 1,862 / 2,048 tok/s |
| 4K needle decode | 58.22 tok/s, 3/3 |
| Peak | 11.98 GiB |

Alternatives measured: base 77.81; ngram-mod 53.88 (draft acceptance 6–9%);
FA auto 8.78; MTP failed (no MTP layers). 9B Q4: 44.54 c1, 6.79 GiB. gpt-oss:
85.14 c1, 12.04 GiB.

## 7. What is realistic

- **Scoped tickets (1–6 files, clear spec, tests):** good. T1 **5/5 seeds** for
  35B, 9B, and the 4B adapter; T3 **3/5** for 35B, **5/5** for the full 9B
  adapter, and **0/5** for the 4B/7B adapters. The 6-file T6 stack feature is
  resolved **5/5**
  seeds by all four models with the exact-anchor step DAG. With fallbacks
  disabled, gpt-oss T6 is **2/5**, the honest autonomous rate. Autonomy with
  fallbacks differs sharply: mean fallbacks per seed of 21 steps are
  **gpt-oss 1.2, 35B 4.4, 9B 12.0, 4B adapter 19.0**.
- **Repo QA:** targeted symbol retriever + 9B: **12/12 in 10.8 s**;
  naive map/retrieval was 7/12. Exact symbols remain index-driven.
- **Eight-file, exact-reference patch plan:** **gpt-oss 5/5 resolved** on T8
  (32/32 each, mean 371 s) with **0.6 fallbacks of 29 integration edits**; the
  model authors 28.4/29 edits. **35B 4/5** (mean 473 s, 10.6 fallbacks),
  **9B 3/5** (mean 1,025 s, 20.8 fallbacks), and the **4B adapter 5/5**
  (mean 696 s) also resolve it. The 4B used **27.2/29 fallbacks**, so its pass
  rate is harness-driven; low-fallback 8-file autonomy is currently
  gpt-oss-only, with 35B second.
- **Twenty-file repo-scale sweep:** the t20_logging task adds module logging to
  **20 existing modules** with no exact anchors, index retrieval and TDD
  repair. **35B 5/5** (264 s mean) and **9B full 5/5** (378 s mean), **42/42
  tests** per seed, 93 regression tests, **no fallbacks**. This is the largest
  demonstrated open-ended change; it is cross-cutting/mechanical, not a
  322-file feature.
- **Forty-file semantic behavior:** `t40_errors` adds `MODULE_ID` +
  `module_error` to **40 existing modules** across research, scrape, critic,
  final_judge, hierarchy and pitfalls. With model-authored plans, the symbol
  index, full-file TDD, an insertion contract, and an **AST node-preservation
  gate**, the 5-seed result is **35B 5/5 (1,049 s mean)** and **9B full 4/5
  (1,137 s mean; seed 4 misses only `pitfalls/extract`)**, 106/106 per
  resolved seed, **zero fallbacks**. Fresh resolving seeds for both models pass
  the **1,411** gate.
- **Full source tree (T100):** the same protocol scaled to **99 modules /
  100 files** (every importable non-`__init__` module under `whack26/`), 234
  visible+hidden contracts. After the marker-completion pass, the 5-seed
  rerun is **35B 5/5** (completion counts 0,1,1,1,1; 99.2% model-authored) and
  **9B 5/5** (0,0,0,0,0; 100% model-authored), 234/234 each. Fresh seed-4
  workspaces for both pass the **1,411** gate. The 40-file matrix remains the
  zero-completion result (35B 5/5, 9B 4/5).
- **322-file provenance sweep (T322):** markers across 311 existing text-safe
  tracked files (including all 139 test files, the schema and the manifest)
  plus 11 new docs, 325 contracts, full 1,411 gate. The 9B-full resolved
  **650/650** in 3.36 h (4.17M/135K tokens): 286/322 markers model-authored,
  36 deterministic fallback markers (11.2%). The 9 CSV fixtures and 3 PNG
  assets are excluded as non-text-safe. This is the largest demonstrated
  surface; 35B was not re-run at 322 files.
- **240-file semantic typed-error integration (T240):** 99 source modules +
  all 139 tracked test files + the artifact schema, 239 model steps, 247
  hidden/visible contracts. Fixture validation: before **246 failed / 1
  passed**, after **247 passed**, visible+hidden **494 passed**, split gate
  **1,411**, exact 240-file hash audit. Source modules expose executable
  `module_error` behavior, six adapters are tested on synthesized
  503/404/connect/value failures, and `artifact_json_schema()` must emit the
  checked-in `$comment`. 9B-full seed 0 reached **452/494** (226/247 unique,
  91.5% model-authored) in 6,439.5 s; 21 duplicate/eager marker nodes were
  removed with one dedupe pass, then **247/247** and the **1,411** gate. The
  35B resolved **494/494 with only 2 duplicate-marker cleanups and zero
  fallbacks** in **4,545.8 s / 2.20M tokens**, also gated at **1,411**.
  Qwen4-35B-A3B IQ2_XXS also resolved **494/494 with zero cleanups and zero
  fallbacks** in 5,497.8 s. The **Qwen4 async fast profile** (compact
  targets, no plans, skip plan/index for tests, exact targeted tests,
  `ub2048`, async verification) then resolved **494/494 with zero
  cleanups/fallbacks/async failures in 2,088.0 s**, **722,263/50,442
  tokens**, gated at **1,411** — **2.63× faster** than the baseline, with
  the model busy **93.6%** of wall. This is the first resolving semantic
  task above 200 files, not an additive provenance sweep; 322 remains the
  next scale target.
- **Twenty-one-file real behavior task:** t20_errors adds a typed
  source-error taxonomy across 20 adapters + a new `errors.py`; reference
  full suite **1,411 passed**. Exact-plan execution is **5/5 for 35B and 9B
  full** (102/102 each); open-ended best is **38/102**.
- **Twenty-file open-ended behavior (simplified):** `t20_errors_simple` gives
  each adapter `SOURCE_NAME` + `source_error(exc)`. With a model-authored
  per-file plan, symbol index, and full-file deep TDD repair, it resolves
  **5/5 for 35B (372 s mean) and 9B full (625 s mean)**, 90/90 tests each,
  **no exact anchors and no fallbacks**. A resolving 35B workspace passes the
  full **1,411** gate (split to avoid the Windows loopback flake). The 20-file
  logging sweep remains the fully model-authored 5/5 result.
- **Open-ended 8-file / long-horizon:** partial. Without exact anchors the T8
  task scores **13–14 of 22–32 contracts** for the 35B, 6/22 for gpt-oss, and
  0 edits in a free-form tool loop. Model-authored anchors plus TDD yield
  **12/32**; adding the SQLite/tree-sitter index raises both 9B-full and 35B
  to **14/32**, still unresolved. The failing cluster is consistent:
  config env/validation, CLI pass-through, pipeline allowlist/warnings,
  artifact `sources_requested`, and `run_pipeline` override.
- **Human gates:** multi-file plans, schema/API changes, test changes, UI.

## 8. Next experiments

1. Wire the SQLite/tree-sitter index into repo QA (currently heuristic QA
   retrieval); use the same index for symbol lookup.
2. Train a 7B/9B QLoRA reviewer/QA adapter when the Windows ROCm QLoRA path is
   stable; 20B/35B stay inference-tuned.
3. Improve the 8-file step DAG: per-step acceptance checks, more repair rounds,
   and a higher-fidelity 35B quant (Q3/Q4) to test whether the gap is quant or
   orchestration.
4. Add the 0.6B router to the live loop with rule fallback; measure end-to-end
   latency and routing accuracy.
5. Add a 10-file task and a git-worktree DAG with parallel reads/serial writes.
