# Harness improvement workflow

How harness defects are classified, reproduced, fixed, and verified without
GPU/model reruns as the primary proof.

> **Start here:** `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` are
> canonical for every change. This document is the
> failure-classification/replay workflow companion to the generic-harness rule
> in `docs/HARNESS_DECOUPLING.md`; use `docs/TASK_RUN_CLI.md` to run live tasks or restore
> historical checkpoints.

## 1. Classify the failure

Inspect the journal, events, gate tail, and preflight errors and record which
class the failure belongs to:

- **harness defect** — preflight, gate wrapper, oracle, journal/resume,
  deterministic fixer, integrity, or harness observability bug.
- **model edit quality** — syntax errors, drifted module-local names, missing
  public API symbols, duplicate definitions.
- **task/spec ambiguity** — visible tests/spec disagree or a contract is
  unexpressed.
- **infrastructure** — shared GPU queue, model server startup, timeout.

Only harness defects change core `harness/`/maintained `tools/` behavior.
Model-quality failures get generic, evidence-driven deterministic repair or
stronger generic tests, never task-specific branches or plugins. Near-specific
heuristics/literals/defaults in generic-named code, prompt examples, or
docstrings are also harness defects: derive specifics from
AST/SQL/visible-test/oracle evidence and prove the fix with non-scenario-name
regression tests. Task data stays under `buildchain/longscope/<task>/`.

## 2. Record a replayable failure fixture

Every real failure is added under `tools/failure_fixtures/<name>.json` with:

- `targets` — visible/phase test files;
- `preflight_files` — files edited by the failing trajectory (optional);
- `files` — baseline/edited workspace files needed to reproduce;
- expected post-repair result is validated by the replay runner.

Run it offline on CPU:

```powershell
python tools/failure_replay.py --all
python tools/failure_replay.py --workspace <failed-workspace> \
    --targets tests/<visible_test>.py --phase 1 --hidden-targets tests/<hidden>.py \
    --result-out <out.json>
python tools/failure_replay.py --journal <run.journal.jsonl> \
    --stop-after <action-seq> --task-id <task> --phase 1 --result-out <out.json>
```

`--workspace` replays a failed workspace copy; `--journal` restores the
recorded checkpoint via `replay_journal.replay` (exact action replay) and then
applies the same offline repair pipeline. The replay runs
`ast_contract_preflight` + `apply_preflight_import_fixes`, then
`converge_gate_deterministic_fixes` until the phase gate is green or no fix
applies, then any supplied hidden/held-out targets (or task
`phase_hidden_tests` for the active phase). Semantic hidden failures keep
`ok=false` even when visible tests pass via synthesized stubs. Output records
failure categories, deterministic fixes, `synthetic_contract_stubs`, and
`hidden_skipped` so semantic gaps are visible. It never calls the model or
requires a GPU.

## 3. Make deterministic repair converge and respect kinds

- Phase gates can run phase-specific visible probes declared in task metadata
  `phase_tests_by_phase` (keyed by declared phase id), while hidden held-out
  tests still run in isolated copies and failure details stay non-leaking.
  Per-phase visible probes give the model actionable contract feedback during
  repair without exposing held-out assertions.
- Gate fixers run through `converge_gate_deterministic_fixes`: convergence is
  keyed on workspace fingerprint + fixer output, each round reruns the gate and
  fixers see the new failing-test evidence, stop reasons (`gate_green`,
  `no_fix`, `duplicate_no_progress`, `max_rounds`, `gate_error`) are recorded
  in `gate_fix_diagnostics`, and every applied fix is added to
  `harness_authored` provenance (synthesized stubs marked `contract_stub`).
- Gate/preflight/repair events carry `failure_classes` from the generic
  `failure_replay.classify_failure` taxonomy.
- API contract fixers respect expected kinds: a `callable`/`callable_dict`
  contract is never aliased to a `dict`/constant with the same tokens, and
  `callable_dict` contracts are not aliased to unknown-return-shape callables;
  they are synthesized as a callable returning `{}` instead.
- Synthetic stubs are marked (`kind=stub_*` / `action=synth_*`) and surfaced in
  replay output (`synthetic_contract_stubs`). They only satisfy presence/type
  contracts; hidden/oracle relations must prove actual behavior.

## 4. Verify and escalate

- Add/adjust regression tests alongside each fix (`tools/test_failure_replay.py`,
  `tools/test_hardening_contracts.py`, `tools/test_contract_repair.py`, etc.)
  using deliberately different generic names where possible.
- Run the mandatory fast CPU harness gate:
  ```powershell
  & '..\whack-26\.venv\Scripts\python.exe' tools\run_cpu_checks.py
  ```
  This includes `tools/test_harness_purity.py`, the ratchet test
  (`harness/quality_ratchet.py`), task bundle linter
  (`harness/runner/task_lint.py`), gates, failure replay, contract repair,
  runner/core, and refactor suites. Also run the relevant audit and
  probe/model-failure suites from `docs/CODE_QUALITY.md` §3.2; GUI changes use
  `buildchain\gui-venv\Scripts\python.exe`.
- Keep the broad-exception ratchet non-increasing; do not add new `except
  Exception`/bare handlers. Preserve compatibility facades and external
  CLI/env/result schemas.
- Only after offline replay + tests pass, and red/reference task checks pass
  for task changes, run checkpoint-resume on GPU (via `gpuq` or
  `tools/run_tasks.py resume --queue --notify`; see `docs/TASK_RUN_CLI.md`) to verify
  integration and `success_verified`, then rerun the full sweep.
- Append the mistake/rule to `docs/HARNESS_MISTAKES.md` with the regression fixture
  that prevents recurrence. Keep docs (`docs/HARNESS_DECOUPLING.md`,
  `docs/plans/HARNESS_REFACTOR_PLAN.md`, subsystem docs) updated with behavior changes.

## 5. Keep the harness generic

Run `tools/test_harness_purity.py` continuously and review diffs for
near-specific wording/literals/defaults that purity tokens do not catch.
`failure_replay.py` is part of the purity-checked core import graph; fixtures
may contain scenario symbols, but core modules, prompts, comments, docstrings,
and generic-named heuristics must not. See `docs/CODE_QUALITY.md` §1-2 for the full
rule set.

## 6. Recovery safeguards for initial-generation failures

- **Task repo propagation:** `cli.py` propagates the resolved task repo/python
  into the legacy compatibility facade and `attempts.py` passes the task
  `_repo_root` explicitly to `seed_workspace`; `verify_task_seed` fails setup
  early when the seeded tree does not match the declared repo/package/required
  files. `seed_workspace` atomically reserves its run directory (exclusive
  `mkdir` collision loop) and removes any partial copy on failure; a missing
  task repo in an attempt returns a structured setup failure
  (`setup_failed`, `setup_error`, failed outcome) instead of an exception.
  Direct `tools/longscope_task.py` execution registers the canonical
  `longscope_task` module name before `main()` so facade global sync works.
- **Declared creation paths:** `resolve_workspace_path(..., allow_create=True)`
  and `apply_edits(..., allow_create_paths=...)` authorize creation of
  task/phase declared missing targets (including new top-level packages) while
  keeping traversal/control/evaluator-test rejections. Declared missing files
  appear in the prompt manifest/new-target lists and repair path hints; locked
  repository tests named `test_agent_*` are distinguished from harness-generated
  `test_agent_phase*` self-tests via the generated-tests manifest.
- **Contract/fixer safety:** `fix_return_accumulator_typo` only rewrites
  unconditional top-level returns after an unconditional accumulator init;
  phase-applied fixers respect `deterministic_fixers_enabled`; local-import and
  undefined-reference fixers skip locally bound/attribute/keyword names.
  Broad contract/gate fixers (`fix_visible_contract`, `fix_counter_recording`,
  `fix_missing_module_exports`, and other `gate_scope="opt_in"` registry
  entries plus fixture-shaped phase fixers) require explicit aggressive opt-in
  (`task["allow_aggressive_fixers"]` or `HARNESS_AGGRESSIVE_FIXERS=1`) beyond
  the base deterministic-fixer flag through
  `contract_repair.aggressive_fixers_enabled(task)`; safe evidence-local
  repairs (`duplicate_top_assignments`, bad-import-name, missing-local-import,
  undefined-local-reference) remain default. The SQLite cache-contract
  synthesizer was removed entirely rather than gated. Executor oracle repair
  paths gate their broad contract/export fixes behind aggressive opt-in while
  keeping safe import/undefined fixes; offline `failure_replay` explicitly
  enables deterministic + aggressive fixers by default for its replay task and
  honors fixture opt-out (`allow_aggressive_fixers: false`).
  `required_symbol_inventory` scopes unphased spec lines by phase-goal/file
  evidence so later-phase requirements are deferred.
- **Repair loop honesty:** wrong-file symbol edits are classified as
  `wrong_target` with the owning file named; locked-test edit attempts get a
  dedicated strategy; bad-path aborts count failed turns (distinct invalid
  paths tracked separately) and exempt declared targets; long directives are not
  truncated at 300 chars; survey shape and truncated-JSON replies are detected
  and surfaced with smaller-batch continuation guidance. Initial rejected-edit
  retries and repair retries include the full task/common context, directives,
  contract, API hints, declared targets, targeted `FAILING LOCATION` excerpts
  and authoritative live source (with method excerpts when files are truncated
  or repair stalls) instead of slicing specification/hint/failure text.
  `apply_edits` rejections carry an actionable `hint`, formatted into prompts.
  Once a path had a find0 rejection in an earlier repair attempt, find/replace
  edits for that path are disabled on subsequent attempts (`forbid_find_paths`);
  the immediate corrected retry within the same attempt remains allowed.
  Policy-disabled find/replace rejections (`find/replace disabled`) are
  classified as `find0` for compatibility but are distinguished from real
  anchor misses (`find occurs 0x`) in executor accounting: they do not consume
  the per-file find0 limit or abort a phase. Reaching the limit keeps attempts
  alive and requires symbol/line-range/whole_file edits (including stalled
  repair strategy selection), tracking real and policy rejections separately
  (`find0_by_path` vs `find0_policy_by_path`).
  Fatal preflight rollback runs conservative undefined-name/import repairs
  first (including the bad-import-name fixer) so fixable errors are not rolled
  back. Rollback supports targeted per-file restoration: new fatal/gate errors
  naming edited files restore only those files from the attempt (or retry)
  checkpoint, re-gate/re-evaluate, and preserve valid edits to other files;
  applied paths are recomputed from files that actually exist after rollback
  (avoiding stale `applied file is missing or unsafe` preflight failures).
  Repeated edit-validation failure streaks constrain subsequent repair batches
  to at most two edits via prompt guidance and `max_edits`.
  If a combined primary+retry repair batch regresses, rollback first restores
  only the retry checkpoint and re-gates; if the primary edits are still
  non-regressing they are kept and the sub-batch rollback is recorded
  (`sub_batch_reverted`/`auto_reverts` with `sub_batch=True`), otherwise the
  full attempt checkpoint is restored.
- **Regression detection:** task phase gates collect full failed-test node sets
  (`pytest -q -rf --no-header`, no `-x`) through a thread-local context manager
  used by `run_task_phase_gate`, storing `failed_tests`; direct `run_phase_gate`
  keeps the legacy `-q -x` command and cache key. `batch_regression_reason`
  compares explicit failed-node sets when both gates provide them (new failing
  node = regression, fixed node without new failures = progress) and falls back
  to the existing `pytest -x` tail heuristics for legacy gates. Phase gate
  execution catches only specific expected exception classes instead of every
  `Exception`. The planner user prompt states the required exact phase count/ids
  when TASK PHASES are supplied, and returned plans are normalized/validated
  against the supplied task phases (`plan_normalized`/`plan_normalization`);
  `check_plan` derives its minimum phase count from the supplied task phases
  when present (so 2-phase task bundles pass) and keeps the legacy `>= 3`
  message when no task phases are declared; stale `STALLED` strategy text is
  cleared when the failure signature changes (except paths restricted by a
  prior find0, which keep symbol/whole-file/line-range guidance).
- **Path/prompt consistency:** `HarnessConfig.PromptConfig.path_grammar`
  defaults to `"always"` (matching runtime `path_grammar_mode`); declared phase
  and required targets are prioritized first in `valid_edit_paths` with a 400
  path default cap so manifest coverage is not crowded out by repository files.
- Task bundle linting checks repo/phase target closure, local visible imports,
  package/export targets, compile validity, and spec phase references. Required
  new files absent from the repo that are not owned by any phase file list are
  errors; existing repo files not directly owned by a phase remain warnings.
- **Separate overall and per-issue repair budgets:** static recovery now tracks
  an overall repair budget across recovery, fresh-fallback, syntax-repair, and
  post-fresh continuation attempts (default `6`, excluding the initial attempt;
  override with `DESIGN_HELDOUT_STATIC_RECOVERY_OVERALL_BUDGET`). Each
  normalized issue family also has its own budget by error class (defaults:
  `syntax=1`, `coverage=2`, `semantic=2`, `other=1`; override with
  `DESIGN_HELDOUT_STATIC_RECOVERY_ISSUE_BUDGETS="class_or_rule=N,..."`). An
  attempt consumes one overall unit and one unit for each active issue with
  remaining budget, so a new issue introduced by a fresh rewrite can still be
  repaired while the overall budget bounds total model calls. `static_recovery`
  metadata records the `repair_budget` snapshot (`overall_used`,
  `issue_usage`, `stop_reason`) for each run.
- **Failing checkpoint continuation:** `bench_full_suite_parallel.py`
  accepts `BENCH_RESUME_CHECKPOINT_DIR=<prior case or seed directory>` to
  replay the saved failing generated tests as the first static-recovery
  attempt without spending a model call, then continue recovery under the
  current overall/per-issue budgets and run the normal baseline/mutation
  evaluation.
- **Static recovery deep reasoning:** when static-recovery attempts fail twice
  in a row and the chat adapter exposes `chat_with_reasoning`, subsequent
  attempts receive a bounded reasoning budget and a reflection instruction
  asking the model to explain why the current case/assertion misses the stated
  obligation before patching. Disable or change the activation threshold with
  `DESIGN_HELDOUT_STATIC_RECOVERY_REASONING_MIN_FAILURES` (default `2`; `0`
  disables); override the token budget with
  `DESIGN_HELDOUT_STATIC_RECOVERY_REASONING_BUDGET` (default inherits
  `INVARIANT_REASONING_BUDGET`).
- **Module-size enforcement:** `quality_ratchet.check_module_size` enforces a
  1,000 physical-line cap on new/under-cap harness/facade modules and freezes
  legacy oversized modules at recorded baselines (no growth allowed; extract
  helpers into new small modules instead). Staged refactoring of the frozen
  legacy modules should lower baselines over time.
