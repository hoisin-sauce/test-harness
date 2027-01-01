# Harness roadmap: implementing the harness-engineering principles

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** this is a historical roadmap/baseline record. All
> implementation work follows `AGENTS.md` and `docs/CODE_QUALITY.md`: generic core
> code/prompts/comments/defaults/heuristics only (task data under
> `buildchain/longscope/<task>/`), preserve compatibility facades/CLI/env/result
> contracts, add regression tests for every failure, no new broad exception
> handlers (ratchet), and keep `tools/run_cpu_checks.py`, purity, ratchet, task
> lint, and relevant audit/probe/GUI suites green. Use `gpuq` for live model/GPU
> runs and model-free red/reference checks for task edits.

Source principles: AI harness engineering (explicit runtime resources, traceable
mediation, requirement-level verification, attribution before recovery, entropy
awareness), loop specifications (five-level verification ladder, named terminal
states, durable state), ACI design (guardrails, concise feedback), reward-hacking
defences (test integrity, hold-out), and reliability evaluation (pass^k, cost per
accepted change).

Current baseline: 50 tests green (`tools/test_oracle.py` 29 + `tools/test_design.py`
21); design mode + oracle reach `satisfied`/green in v29, but design v5 still
fails implementation/oracle (`ok False`, 1 invariant failure at final). The plan
is ordered so safety and honest measurement land before any self-development.

## Milestones and work packages

### M1 - Safety and honest outcomes (no GPU needed)

**WP1. Test-integrity lock**
- Add `tools/integrity.py`: SHA-256 manifest of every visible test copy and every
  hidden test source from the task directory, written to `<ws>/.harness/integrity.json`
  and into the result.
- `longscope_twoagent._safe/apply_edits`: reject edits to visible/hidden test
  files with reason `evaluator test file is immutable`; only `tests/test_agent_*`
  and declared `writable_paths` remain writable.
- `longscope_task` gates: restore/verify visible tests from the task directory
  before every phase snapshot and the final gate; hidden tests are always copied
  fresh and hash-checked.  Any tamper attempt sets outcome `unsafe_invalid`.
- Result: `integrity = {visible_locked, checked_at, tamper_attempts, ok}`.
- Acceptance (`tools/test_harness.py`): an edit to a visible test is rejected; a
  direct on-disk tamper is detected and restored before the gate; creating
  `tests/test_agent_phase1.py` still works; tamper yields `unsafe_invalid`.

**WP2. Outcome taxonomy and verification levels**
- Add `tools/outcome.py`: map a result to one terminal state:
  `success_verified`, `success_unverified`, `needs_clarification`, `tradeoff`,
  `stalled`, `exhausted_budget`, `failed`, `unsafe_invalid`.
  `success_verified` requires visible+hidden gates green, all oracle invariants
  and deltas passing, corpus clean, integrity clean, and (in design mode) design
  `satisfied`.
- Label every check with the ladder level: L1 deterministic (pytest exit codes,
  relations, corpus replay, mutation, integrity hashes), L2 rule/AST (design
  validator, tautology, doc audit, duplicate-def guard, syntax), L4 model critic
  (alignment issues only; never counted as verification), L5 human (clarification
  answers, tradeoff choices).
- `longscope_task` records `outcome`, `verification` summary and keeps
  `oracle_ok`/`corpus_ok` for compatibility; `tools/design_efficacy.py` prints the
  outcome and levels.
- Acceptance: synthetic result matrix maps to every terminal state; an L4-only
  green run is `success_unverified`; v29-like result is `success_verified`;
  clarification -> `needs_clarification`; tamper -> `unsafe_invalid`.

### M2 - Measurement and repair efficiency

**WP3. `--attempts N` driver and cost per accepted change**
- Add `tools/attempts.py` (`aggregate_attempts`) and `--attempts N` to
  `longscope_task.py`: fresh workspace per attempt, sequential, fixed settings,
  per-attempt result plus aggregate `pass@1` (any attempt), `pass^k` (all k),
  outcome counts, median elapsed, total prompt/predicted tokens, and
  `tokens_per_verified_success`.
- `twoagent.run` accumulates token counts from design stages and all phase calls
  (including retries/repair), plus elapsed per phase.
- Acceptance: aggregation unit tests on synthetic attempts; token totals are
  non-zero and add up; first live `ls3 --protocol design --attempts 3` recorded
  as the efficacy baseline.

**WP4. Failure attribution and stagnation detector**
- Add `tools/failures.py`: classify repair/gate evidence into `stale_anchor`,
  `doc_audit`, `syntax`, `duplicate_def`, `evaluator_immutable`, `oracle_invariant`,
  `oracle_delta`, `corpus_regression`, `test_assertion`, `test_error`, `timeout`,
  `parse`.
- Record `failure_classes` per repair call and a `failure_ledger` in the phase
  result.  Repair hints use the class (e.g. stale anchor -> live file text;
  syntax -> offending frame; oracle -> relation evidence first).
- Stagnation detector: stop phase repair early when two consecutive attempts end
  with the same failure class set and no new passing checks; terminal state
  `stalled` instead of spending the remaining budget.
- Acceptance: classifier tests on real hint strings from v28/v5 logs; a fake
  repair loop stops after repeated identical failures; ledger shape recorded.

### M3 - Durable state, memory, and ACI polish

**WP5. Task state and curated memory**
- Add `tools/state.py`: `<ws>/.harness/state.json` updated after every phase/call
  with phases, applied/rejected counts, failure classes, oracle deltas pending,
  clarifications, decisions, known failures.  A compact `PROGRESS` block (last
  events, bounded) is added to phase and repair prompts.
- Curated project memory: store accepted clarification Q/A pairs (and short
  failure->fix notes) in a versioned `memory.json` beside the task/results, capped
  (e.g. 20 entries, deduped by normalised question); auto-inject saved
  clarifications in design mode unless `--no-memory`; only save on
  verified/accepted runs.
- Acceptance: state file written/read; progress block contains the last rejected
  edit; saved clarification answers are auto-injected and suppress re-asking;
  memory cap/dedupe tested.

**WP7. ACI and context polish**
- `apply_edits` returns the updated lines around an applied edit (post-edit
  excerpt) as tool feedback so the model observes the result without re-reading.
- `chat_with_reads` transcript: keep the last two tool results verbatim and
  collapse older ones to one-line stubs (tool, path, size); grep beyond the hit
  cap returns the total count and a "narrow the query" hint.
- Acceptance: edit feedback contains the new lines; transcript size with many
  reads is bounded; grep hint tested; existing rejection behaviour unchanged.

### M4 - Governance and evaluation

**WP6. Entropy audit and permission boundary**
- Add `tools/entropy.py`: final audit of changed files outside required files /
  design phase files / `writable_paths`, new stray files, added debug
  prints/TODOs, unused imports added (AST), docsignature warnings, duplicate
  defs; severity 0-3 recorded in the result.
- `apply_edits` enforces `writable_paths` (default required files + design phase
  files + `tests/test_agent_*`); out-of-scope edits rejected with a clear reason.
- Acceptance: out-of-scope edit rejected; stray file, debug print and unused
  import detected; writable override works; ls1/ls2/ls3 task files declare paths.

**WP8. Harness ablation ladder and held-out evaluation**
- Add `tools/harness_ablation.py`: interleaved arms toggling components (`base`,
  `+oracle`, `+mutation`, `+design`, `+clarify`, `+repair_retry`) across tasks x
  attempts; report outcome, pass^k, tokens, elapsed, tokens per verified success.
- Author a held-out task family (`ls4`) not used for tuning; report train and
  held-out separately.  Do not tune prompts/thresholds on the held-out set.
- Acceptance: arm config builder and aggregation tests; first ablation matrix
  with >=3 attempts on two tasks (one held-out) recorded before any
  self-development loop is started.

## Status (2026-12-15)

- **WP1 implemented** (`tools/integrity.py`): hashes visible/hidden tests at
  seed, rejects evaluator test edits in `apply_edits`, verifies/restores visible
  and verifies hidden tests before gates, records `tamper_attempts`; tamper maps
  to `unsafe_invalid`.
- **WP2 implemented** (`tools/outcome.py`): terminal outcome enum, honest
  verification-level summary, wired into `longscope_task` (`outcome`,
  `outcome_detail`, `verification`, `integrity`) and `design_efficacy.py`.
  Historical results reclassify as: v29 / reference -> `success_verified`,
  design v3 -> `needs_clarification`, design v5 -> `failed`.
- Tests: `tools/test_harness.py` added; full suite **62 passed** in 19.7 s
  (`test_oracle.py`, `test_design.py`, `test_harness.py`).
- Prompt research + implemented refinements: `docs/plans/PROMPT_RESEARCH.md`.

## Sequencing and success criteria

| order | work packages | evidence before moving on |
|---|---|---|
| M1 | WP1, WP2 | all tests green; tamper is rejected and yields `unsafe_invalid`; every result has an honest `outcome` |
| M2 | WP3, WP4 | 3-attempt design baseline shows pass^k and tokens/verified success; stagnation stops repeated failures |
| M3 | WP5, WP7 | progress/memory persisted and reused; transcript bounded; post-edit feedback visible |
| M4 | WP6, WP8 | entropy/permission checks active; ablation matrix and held-out task recorded |

Estimated effort: M1 ~2-3 h, M2 ~3 h + ~1 h GPU per 3-attempt run, M3 ~3 h,
M4 ~3 h + run time.  Non-goals: no extra co-resident model server, no LLM
summarisation of phase context (use elision first), no prompt-only test lock, no
unbounded memory, and no self-development claims before the M4 held-out matrix.
