# Agent Instructions: Review & Complete Harness Hardening

> **Status: historical review-workstream instructions, not current onboarding
> or operating rules.** Start with `docs/ONBOARDING.md`, `AGENTS.md`, and
> `docs/CODE_QUALITY.md`; use `docs/TASK_RUN_CLI.md` for current task/kernel/restore runs.
> This file originated as the hardening review plan and remains useful only as
> historical review-stream/file-ownership context. Where it conflicts with
> `docs/ONBOARDING.md` or `docs/CODE_QUALITY.md`, those canonical docs win. See
> `docs/HARNESS_DECOUPLING.md`, `docs/HARNESS_IMPROVEMENT.md`, `docs/HARNESS_MISTAKES.md`, and
> `docs/plans/HARNESS_REFACTOR_PLAN.md` for history/companions.

You are working in:

- Project root: `Z:\ivy-harness\research\bench\whack-arch`
- Primary tools: `tools/`
- Canonical quality standard: `AGENTS.md`, `docs/CODE_QUALITY.md`
- Planning context: `docs/plans/HARNESS_HARDENING_PLAN.md`, `docs/plans/HARNESS_REFACTOR_PLAN.md`
- Task bundles: `buildchain/longscope/<task-id>/`
- Benchmark wrapper: `buildchain/ls_e2e_bench.py`

The hardening work packages were partially/fully implemented already (new files include `tools/workspace_guard.py` and `tools/test_hardening_contracts.py`; `tools/longscope_task.py`, `tools/longscope_twoagent.py`, `tools/oracle.py`, `tools/integrity.py`, `tools/outcome.py`, and `buildchain/ls_e2e_bench.py` were modified). Your job is to review the complex changes thoroughly, fix remaining gaps, and verify task bundles. Do not assume existing tests prove correctness.

---

## 1. Operating rules

0. **Code quality standard (mandatory):** start with `docs/ONBOARDING.md`; read
   `AGENTS.md` and `docs/CODE_QUALITY.md` first and follow them throughout. The
   harness must stay generic (no task ids/domain symbols/near-task-specific
   literals, prompts, defaults, comments, or heuristics in core `harness/` or
   maintained `tools/`), preserve compatibility facades and CLI/env/result
   schemas, add regression tests for every failure, never add broad
   `except Exception`/bare handlers (ratchet in `harness/quality_ratchet.py`),
   keep fixer metadata/order in `contract_repair/registry.py`, and update docs
   with behavior changes. Required gates: `tools/run_cpu_checks.py`,
   `tools/test_harness_purity.py`, `quality_ratchet.py`, and
   `harness/runner/task_lint.py`; use the relevant audit/probe/GUI
   suites in `docs/CODE_QUALITY.md` §3.2/3.3.
1. **Read before editing.** Inspect the current code and the planning document; do not overwrite unrelated work. Leave concurrent working-tree changes you did not make untouched and out of your commit.
2. **Work from the project root** for all checks:
   ```powershell
   cd Z:\ivy-harness\research\bench\whack-arch
   ```
3. **Use the task venv Python for tests** where available:
   ```powershell
   & ..\whack-26\.venv\Scripts\python.exe -m pytest tools\test_hardening_contracts.py -q
   ```
   `buildchain/tools-venv/Scripts/python.exe` may not have pytest; fall back to the task venv.
4. **GPU policy:** never run training/inference/model serving or `--mode agent --planner model` directly. Any GPU/model work must go through the local `gpuq` scheduler (`gpuq run/submit ... -- <command>`). Red/reference modes and unit tests are model-free and do not need `gpuq`.
5. **File ownership:** never edit the same file from two workers at once. `tools/longscope_task.py` and `tools/longscope_twoagent.py` are single-writer files. Subagents may review them read-only and return findings/patches; only the main agent (or the assigned single writer) edits them. Prefer sequential handoffs over speculative parallel edits to those two files.
6. **Every observed error requires a regression test.** Whenever an e2e run, live probe, or test uncovers a failure (including model/harness interaction failures such as bad paths, wrong imports, grammar parse errors, rollback mistakes, or cache/prompt regressions), add a focused test that reproduces the failure mode *before* or alongside the fix. The test must fail on the old behavior and pass on the fixed behavior. If a direct test is genuinely impractical, add the nearest parser/contract/integration/probe test and record why in the change notes.
7. **Do not weaken security checks to make tests pass.** Fail closed for missing tests, hidden leakage, path escapes, integrity tampering, and outcome inconsistencies.
8. **Preserve task semantics** unless a task is demonstrably wrong; do not delete hidden tests or rewrite expected outcomes merely to get green runs.
9. **Feature verification ladder (required before any full e2e run):**
   - **Code quality gates first:** run `tools/run_cpu_checks.py` (or the
     closest targeted subset while iterating) and keep purity/ratchet/task
     linter green.
   - **Unit/contract tests first:** add tests for pure helpers and generated artifacts.
   - **Real-consumer format test:** if a feature emits structured text/protocol (GBNF grammar, JSON schema, prompt format, journal format), validate it with the actual consumer/parser, not only substring assertions. For GBNF, run the rule-name/ref shape test and, when available, a real llama.cpp parser/server smoke probe.
   - **Call-path integration test:** exercise the actual harness path that activates the feature (for example: bad-path rejection -> next turn receives grammar; revert directive -> checkpoint restore; repair batch -> rollback).
   - **Minimal live probe under `gpuq`:** for model/server-dependent behavior, run a small probe script (for example `tools/_path_grammar_probe.py`) before spending a full e2e sweep.
   - **Only then run the full e2e sweep.** If it fails on a format/parse/activation error, add a regression test for that exact failure before rerunning.
   - **No full sweep as the first integration test.** A failure that a 1-second parser/contract test could catch must be caught there first.
   - **Resume from the failing checkpoint before a fresh run:** after an e2e failure, restore the run's checkpoint from the logged journal (`tools/replay_workspace.py` / `replay_journal.py`, or `tools/resume_phase_from_checkpoint.py --task <id> --journal <path> --stop-after <seq> --phase <N>`) and re-run only the failing/remaining phase(s) with the fix. Run a fresh full sweep only after the resumed checkpoint passes or the remaining failure is understood.
10. **GUI policy:** the Qt GUI lives under `harness/gui/` with
    controller/config/service logic separated from widgets (`tools/harness_gui.py`
    is a thin launcher/facade). Run GUI tests with
    `buildchain\gui-venv\Scripts\python.exe` per `docs/CODE_QUALITY.md` §3.2; non-GUI
    config/flag/helper tests must still run in the CPU suite, and PySide6
    window/widget tests may be skipped only when PySide6 is unavailable, with
    the skip reason recorded.

---

## 2. Work sequence

### Phase 0 — Recon and baseline (main agent)

1. Read `docs/plans/HARNESS_HARDENING_PLAN.md` (especially sections 2–8).
2. List recently changed/new files under `tools/` and `buildchain/`, including:
   - `tools/workspace_guard.py`
   - `tools/test_hardening_contracts.py`
   - `tools/longscope_task.py`
   - `tools/longscope_twoagent.py`
   - `tools/oracle.py`
   - `tools/integrity.py`
   - `tools/outcome.py`
   - `tools/attempts.py`
   - `tools/harness_gui.py`
   - `buildchain/ls_e2e_bench.py`
3. Run the new contract tests and record the result:
   ```powershell
   & ..\whack-26\.venv\Scripts\python.exe -m pytest tools\test_hardening_contracts.py -q
   ```
4. Inventory all task bundles under `buildchain/longscope/`:
   - `ls1`, `ls2`, `ls3`: hard tasks with relations (and `ls3` has corpus).
   - `unseen-ledger-budget-rollover`: medium.
   - `unseen-ledger-tag-retag`, `unseen-export`, `unseen-tags`: easy.
5. Create a short working checklist of findings. Do not start editing until Phase 1 findings are triaged into P0/P1/P2.

### Phase 1 — Parallel review streams

The following streams have mostly disjoint concerns. Run them in parallel with subagents when useful; assign read-only reviewers to shared files and disjoint file owners for edits.

#### Stream A — `tools/longscope_twoagent.py` (highest complexity, read-only review by subagent allowed)

Review these areas line-by-line and return findings with file:line references:

1. **Path safety coverage**
   - Confirm `workspace_guard.resolve_workspace_path` is used by every read/edit/pack/index/snippet path that accepts a model- or planner-provided relative path.
   - Audit raw joins such as `ws / rel` in `current_files`, `live_files`, `hint_files`, lookup/excerpt helpers, preflight fixers, and any retrieval tool implementation.
   - Test traversal via `..`, absolute/drive paths, symlink/junction escapes, `.harness`, hidden/reference task directories, `tests/` evaluator files, and `tests/test_agent_*` boundaries.
2. **Retrieval leakage**
   - Verify `read_files`, `pack`, `api_index`, `live_files`, range reads, symbol lookup, grep, docs, and repair context cannot expose hidden tests, reference files, or files outside workspace.
3. **Parallel phase merge/conflict handling**
   - Review `branch_snapshot`, `merge_branch_changes`, `validate_merged_tree`, and integration around the phase execution loop.
   - Verify:
     - no silent last-writer-wins on concurrent same-file edits;
     - deletions are propagated safely and conflict when main changed;
     - failed/unresolved branches are not merged by default (`HARNESS_MERGE_UNRESOLVED` opt-in reviewed);
     - merged workspace is validated/re-gated;
     - generated `tests/test_agent_*` files cannot collide silently.
4. **Deterministic fixers and harness-authored accounting**
   - Verify `deterministic_fixers_enabled(task)` gates every generic deterministic fallback, including the missing-method stub fallback during preflight.
   - Confirm fixer metadata/order (`attempt_key`, `log_label`, `phase_scope`,
     `phase_applied_fixers()`) lives in `contract_repair/registry.py`, not as
     hardcoded per-fixer chains in `harness/phase/executor.py`.
   - Confirm no fixer heuristics hardcode scenario nouns/columns/keywords/
     defaults; they must derive from AST/SQL/evidence/visible tests and have
     non-scenario-name regression tests.
   - Confirm `harness_authored` records all deterministic insertions/stubs and is surfaced in phase/result output.
   - Check whether stubs are still inserted unconditionally and report/fix if so.
5. **Prompt/repair behavior**
   - Verify hidden-test evidence is never quoted into model prompts; visible-only allowlist still holds.
   - Check `HARNESS_REPAIR_*` and deadline/thread-local behavior in parallel attempts.

Suggested tests to add/extend: traversal attempts, hidden/reference unreadable, branch conflict/deletion/missing-main tests, failed-branch merge suppression, merged-tree validation, deterministic fixer disabled-by-default including stub path.

#### Stream B — `tools/longscope_task.py` (highest integration risk, read-only review by subagent allowed)

Review:

1. **Gate completeness**
   - `copy_tests` uses `rglob("*.py")`, while `run_gates`, `visible_test_paths`, `hidden_required`, and `integrity` may use top-level `glob("*.py")`. Verify nested test files are counted, copied under expected names, locked, and gated; fix mismatch.
   - Confirm declared visible/hidden tests with zero/missing files always fail closed.
   - Confirm hidden snapshot failure never falls back to in-place copy into main workspace and always cleans temp dirs.
2. **Concurrent full-suite gates**
   - `run_gates` still runs visible and hidden suites concurrently. Confirm hidden disables xdist via thread-local and that timeouts/CPU contention do not cause flaky results; adjust/sequence if needed.
3. **Oracle/corpus integration**
   - `longscope_task.py` calls `oracle.prepare(...)` without `reference_tree`. Add reference-workspace construction (temporary seed/overlay) and pass it when a task has a reference implementation; fail or report if reference validation fails.
   - Verify `oracle_allow_error_delta` opt-in is explicit, documented, and evaluated per task.
   - Verify `_load_corpus_for_run` requires matching spec + golden captures and that replay failures (nonzero runner exit, timeout, missing cases, setup error) fail the outcome.
4. **Outcome consistency**
   - Verify `result["ok"]` is always derived from outcome via `outcome_allows_ok`, with separate `mode_ok` for red/reference.
   - Verify missing/incomplete gates, oracle classification failure, oracle final failure, corpus failure, mutation failure, and tamper map to the intended outcome/reasons.
5. **Parallel attempts / global state**
   - `_run_attempt` still writes global `os.environ["HARNESS_DEADLINE_TS"]` while also setting `task["_deadline_ts"]`. Remove/avoid the global race for parallel attempts; ensure all consumers read per-attempt/thread-local deadline.
   - Verify default events/agent-log paths are unique per attempt when `--out` is omitted; check `VISIBLE_TESTS` and gate cache are per-run/thread-safe.
6. **Process/cache/workspace handling**
   - Verify `_run_to_file` kills the full process tree on timeout (including Windows and non-Windows), and timeout is distinguishable from a real exit.
   - Verify gate cache fingerprint covers observable non-Python files, handles large files reasonably, and is bounded.
   - Verify `seed_workspace` ignore rules ignore `cache` only at root and preserve source packages.
   - Verify `check_plan` rejects unsafe paths, duplicate IDs, malformed IDs/deps, and validates required-file coverage.
7. **Final repair/hidden leakage**
   - `hidden_failure_summary` must not expose hidden test names/assertions/values anywhere in repair prompts; audit other places hidden gate output can flow into prompts (phase repair/final repair/prefetch/agent tests).

Suggested tests: nested visible/hidden copy+gate/lock, parallel attempt distinct deadlines/logs, oracle reference validation, corpus golden stale/missing/runner error, single-protocol final repair, gate cache non-py invalidation, timeout process tree.

#### Stream C — `tools/oracle.py`, `tools/integrity.py`, `tools/workspace_guard.py`

Review/fix:

1. **Path guard**
   - Verify symlink/junction resolution, Windows drive/UNC paths, `..`, NUL, control dirs, evaluator/test-infra paths, hidden filename checks.
   - Check `resolve_workspace_path(... allow_tests=True ...)` usages are intentional and do not accidentally let model edits touch evaluator/infra paths.
2. **Integrity**
   - Verify visible/infra/hidden lock semantics, thread safety under concurrent branch gates, manifest no longer leaks hidden names/hashes, and restore behavior marks tamper (`unsafe_invalid`) while restoring visible tests.
   - Confirm test-infra paths (`conftest.py`, `tests/conftest.py`, pytest configs, `sitecustomize.py`) are locked and apply edits reject them.
3. **Oracle**
   - Verify exception/error relations are not treated as deltas unless explicit `allow_error_delta`; ensure classification gate mismatches/invalid/unclassified fail the run.
   - Verify all subprocess entry points use task-selected `py`; no implicit `whack-26` venv fallback when task Python is supplied.
   - Verify relation execution cannot mutate the live workspace unnoticed (copy-tree/per-relation isolation if implemented; otherwise report gap).
   - Verify corpus replay checks runner `rc`, timeout, missing cases, setup errors, and never recaptures baseline at runtime.

Suggested tests: Windows path edge cases, symlink/junction if supported on host, concurrent integrity checks, relation exception vs assertion classification, classification mismatch, mutating relation behavior, corpus runner crash.

#### Stream D — Task bundles `ls1`, `ls2`, `ls3` and unseen tasks (high effort)

This is a large review; treat it as its own workstream (subagent recommended, read-only plus a single task-bundle writer if editing task files).

1. **ls1** (`buildchain/longscope/ls1/`):
   - Review all 8 `relation_*` functions and `EXPECTED_KIND`.
   - Confirm each baseline failure is an intentional missing-API/behaviour delta, not an accidental `ImportError`/`AttributeError`/typo being hidden by `oracle_allow_error_delta: true`.
   - Validate reference implementation passes all relations and invariants; decide whether `oracle_allow_error_delta` is actually required or should be removed after fixing relation setup.
   - Check phase file coverage and required files.
2. **ls2**:
   - Review all 9 relations, retry/backoff/metrics expectations, HTTP monkeypatch and time/sleep determinism.
   - Validate reference implementation passes; resolve `oracle_allow_error_delta` reliance similarly.
3. **ls3**:
   - Review all 9 relations, schema namespace/TTL/invalidation, and `phase_tests` including `tests/test_research_base.py`.
   - Verify `corpus.json` spec and `corpus.golden.json` are consistent and regenerate via the documented `--record-corpus` path with task-selected Python if needed.
   - Review stateful/timing assumptions for flakiness; ensure test temp dirs are isolated.
4. **unseen-ledger-budget-rollover**:
   - Review hidden/visible tests and reference for recursive month rollover, missing previous budget, non-rollover compatibility, and edge ordering.
   - Lower priority than ls1–ls3, but include in task validation.
5. **Easy tasks** (`unseen-ledger-tag-retag`, `unseen-export`, `unseen-tags`):
   - Quick sanity check only; confirm visible/hidden/reference consistent and no migration needed.
6. **Per-task acceptance** (model-free; do not use GPU):
   - For each task with a repo available, run `--mode red` and `--mode reference` via `longscope_task.py` (or equivalent task check) using the correct task Python; ensure red fails for intended reason and reference passes visible/hidden/oracle/corpus/gates.
   - Do not run `--mode agent --planner model` without `gpuq`.
   - Record task-by-task results and unresolved issues.

Suggested tests/artifacts: relation audit table (relation → baseline status/evidence → expected kind → reference status → action), corpus golden validation log, red/reference outcomes.

#### Stream E — Outcome, consumers, wrapper, docs

1. **`tools/outcome.py`**
   - Verify `compute_outcome`, `outcome_allows_ok`, `mode_ok`, `verification_summary` semantics across success/fail/unsafe/exhausted/stalled/design states.
   - Ensure no hardcoded true verification flags remain.
2. **Result/event schema consumers**
   - Search and update readers of `ok`, `outcome`, `gates`, `verification`, `summary.json`, event JSONL, and agent log JSONL:
     `tools/attempts.py`, `tools/harness_gui.py`, `tools/_bench_report.py`, `tools/longscope_model.py`, `tools/design.py`, `tools/mutation.py`, other scripts/tests.
   - Add/verify `schema_version` / `harness_version` if not already present.
3. **`buildchain/ls_e2e_bench.py`**
   - Review stale-output removal, atomic summary write, provenance completeness (task hash, tool hashes, model exe hash, env, gpuq job id, host/platform), streaming log tee, gpuq preflight guard, outcome/summary consistency.
   - Add/verify tests for crash-before-output leaving no stale success and provenance presence.
4. **Docs/task authoring**
   - Update relevant docs/notes for new task requirements (golden corpus, reference validation, locked infra paths, outcome schema, gpuq wrapper requirement), only where code behavior is settled.

### Phase 2 — Triage and implement fixes

Classify findings:

- **P0:** path escape/leakage, hidden test exposure, silent missing gates/pass, `ok`/outcome mismatch, lost parallel edits, tamper bypass, unconditional benchmark-specific injection.
- **P1:** reference validation missing, oracle/corpus reproducibility gaps, nested-test completeness, parallel attempt races, deterministic fixer opt-in leaks, broken consumers.
- **P2:** performance/timeouts/cleanup/docs/minor edge cases.

For each P0/P1: fix, add regression test, rerun targeted suite. Preserve single-writer rule. If a fix touches both `longscope_task.py` and `longscope_twoagent.py`, apply sequentially in the main agent.

### Phase 3 — Integrated verification

Run at minimum (canonical fast gate first, then audit/probe/GUI suites relevant
to touched areas; see `docs/CODE_QUALITY.md` §3 for exact commands):

```powershell
cd Z:\ivy-harness\research\bench\whack-arch
$py = '..\whack-26\.venv\Scripts\python.exe'

& $py tools\run_cpu_checks.py
& $py -m pytest tools\test_harness_purity.py -q
& $py -c "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations']); assert r['ok']"
& $py harness\runner\task_lint.py

& $py -m pytest `
  tools\test_audit_core_safety.py `
  tools\test_audit_runtime_pipeline.py `
  tools\test_audit_twoagent.py `
  -q --no-header -p no:cacheprovider

& $py -m pytest `
  tools\test_probe_scripts.py `
  tools\test_model_failures_aux.py `
  tools\test_model_failures_design.py `
  tools\test_model_failures_proxy.py `
  tools\test_model_failures_twoagent.py `
  -q --no-header -p no:cacheprovider
```

GUI changes use `buildchain\gui-venv\Scripts\python.exe` for the suites listed
in `docs/CODE_QUALITY.md` §3.2. If a suite is too slow or needs unavailable
dependencies, record why and run the closest targeted subset. For task
red/reference checks, run each touched task individually and capture output.
Any real model end-to-end run must go through `gpuq` and should not be
attempted as part of unit review unless explicitly requested. Keep all
quality gates, purity, ratchet, and task lint green before reporting done.

---

## 3. Subagent usage policy

You may spawn subagents when they can work independently; use this breakdown:

- **Review-only subagents (safe to run in parallel):**
  - Agent 1: Stream A read-only audit of `longscope_twoagent.py` and path/merge/fixer tests; return findings + proposed diffs.
  - Agent 2: Stream B read-only audit of `longscope_task.py` integration; return findings + proposed diffs.
  - Agent 3: Stream C audit of `oracle.py`, `integrity.py`, `workspace_guard.py`; may edit only those three files + its new test file.
  - Agent 4: Stream D task-bundle audit (ls1/ls2/ls3 + unseen tasks); can edit task `relations.py`/`task.json`/corpus files only after main agent approves per-task changes.
  - Agent 5: Stream E audit of outcome consumers/wrapper; may edit `outcome.py`, `attempts.py`, `ls_e2e_bench.py` and its test file, not `longscope_task.py`.
- **Main agent responsibilities:**
  - Own all edits to `tools/longscope_task.py` and `tools/longscope_twoagent.py` unless a single dedicated writer is assigned; serialize merges.
  - Reconcile findings into one severity-ranked report.
  - Apply P0/P1 fixes, run integrated tests, and report changed files and residual issues.

Subagent output must use this format:

```text
Finding ID:
Severity: P0/P1/P2
File: path:line
Evidence: command/test/output or concrete code path
Why it matters:
Proposed fix:
Regression test:
Status: open/fixed/verified
```

Do not accept a subagent's "looks good" without file:line evidence and a test or concrete check.

---

## 4. Deliverable format

At the end, produce:

1. **Review summary** grouped by stream with counts of P0/P1/P2 findings.
2. **Changes made** (files + one-line description each).
3. **Tests run** (exact commands + pass/fail results; include
   `tools/run_cpu_checks.py`, purity, ratchet, task lint, and relevant
   audit/probe/GUI/task red-reference results).
4. **Task-bundle audit table** for `ls1`, `ls2`, `ls3`, `unseen-ledger-budget-rollover`, and quick sanity for easy tasks:
   - relation classification/reference validation status;
   - `oracle_allow_error_delta` decision;
   - corpus golden status (ls3);
   - red/reference check result.
5. **Quality/documentation checklist:** confirm generic-only/no task
   specifics + compatibility/contract preservation, no new broad exception
   handlers, regression tests added, fixer metadata/order respected, docs
   updated (and `docs/HARNESS_MISTAKES.md` for lessons), and no unrelated
   working-tree changes were overwritten/committed.
6. **Remaining unresolved items** with reasons and recommended next action (including any residual security limitation such as executed agent code not being sandboxed from task files).
