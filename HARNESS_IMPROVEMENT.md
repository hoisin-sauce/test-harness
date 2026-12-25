# Harness improvement workflow

How harness defects are classified, reproduced, fixed, and verified without
GPU/model reruns as the primary proof.

> **Quality standard:** follow `AGENTS.md` and `CODE_QUALITY.md` for every
> change. This document is the failure-classification/replay workflow companion
> to the generic-harness rule in `HARNESS_DECOUPLING.md`.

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

Only harness defects change core `tools/` behavior. Model-quality failures get
generic, evidence-driven deterministic repair or stronger generic tests, never
task-specific branches or plugins. Near-specific heuristics/literals/defaults in
generic-named code, prompt examples, or docstrings are also harness defects:
derive specifics from AST/SQL/visible-test/oracle evidence and prove the fix
with non-scenario-name regression tests. Task data stays under
`buildchain/longscope/<task>/`.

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
  (`tools/harness/quality_ratchet.py`), task bundle linter
  (`tools/harness/runner/task_lint.py`), gates, failure replay, contract repair,
  runner/core, and refactor suites. Also run the relevant audit and
  probe/model-failure suites from `CODE_QUALITY.md` §3.2; GUI changes use
  `buildchain\gui-venv\Scripts\python.exe`.
- Keep the broad-exception ratchet non-increasing; do not add new `except
  Exception`/bare handlers. Preserve compatibility facades and external
  CLI/env/result schemas.
- Only after offline replay + tests pass, and red/reference task checks pass
  for task changes, run checkpoint-resume on GPU (via `gpuq`) to verify
  integration and `success_verified`, then rerun the full sweep.
- Append the mistake/rule to `HARNESS_MISTAKES.md` with the regression fixture
  that prevents recurrence. Keep docs (`HARNESS_DECOUPLING.md`,
  `HARNESS_REFACTOR_PLAN.md`, subsystem docs) updated with behavior changes.

## 5. Keep the harness generic

Run `tools/test_harness_purity.py` continuously and review diffs for
near-specific wording/literals/defaults that purity tokens do not catch.
`failure_replay.py` is part of the purity-checked core import graph; fixtures
may contain scenario symbols, but core modules, prompts, comments, docstrings,
and generic-named heuristics must not. See `CODE_QUALITY.md` §1-2 for the full
rule set.

## 6. Recovery safeguards for initial-generation failures

- **Task repo propagation:** `cli.py` propagates the resolved task repo/python
  into the legacy compatibility facade and `attempts.py` passes the task
  `_repo_root` explicitly to `seed_workspace`; `verify_task_seed` fails setup
  early when the seeded tree does not match the declared repo/package/required
  files. Direct `tools/longscope_task.py` execution registers the canonical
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
  `required_symbol_inventory` scopes unphased spec lines by phase-goal/file
  evidence so later-phase requirements are deferred.
- **Repair loop honesty:** wrong-file symbol edits are classified as
  `wrong_target` with the owning file named; locked-test edit attempts get a
  dedicated strategy; bad-path aborts count failed turns (distinct invalid
  paths tracked separately) and exempt declared targets; planner phase-count
  validation accepts the supplied task phase count; long directives are not
  truncated at 300 chars; survey shape and truncated-JSON replies are detected
  and surfaced with smaller-batch continuation guidance.
- **Regression detection:** `batch_regression_reason` treats a failure that
  moves to a deeper assertion line in the same test or to a different failing
  test under `pytest -x` as progress rather than rolling back the fix, and
  stale `STALLED` strategy text is cleared when the failure signature changes.
- Task bundle linting checks repo/phase target closure, local visible imports,
  package/export targets, compile validity, and spec phase references.
