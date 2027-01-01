# Harness Hardening & Parallel Implementation Plan

> **Status: historical implementation plan + evidence, not current onboarding,
> tree layout, or operating rules.** Start with `docs/ONBOARDING.md`, `AGENTS.md`,
> and `docs/CODE_QUALITY.md`; use `docs/TASK_RUN_CLI.md` for current task runs/restores.
> This document records the WP1-WP7 hardening work and follow-up evidence, with
> `docs/HARNESS_DECOUPLING.md`, `docs/HARNESS_IMPROVEMENT.md`, `docs/HARNESS_MISTAKES.md`, and
> `docs/plans/HARNESS_REFACTOR_PLAN.md` as historical companions. New agents must keep
> `tools/run_cpu_checks.py`, `tools/test_harness_purity.py`,
> `harness/quality_ratchet.py`, and `harness/runner/task_lint.py` green, keep
> core code/prompts generic, preserve compatibility/contracts, add regression
> tests for every failure, and update docs with behavior changes.

Status: implemented; maintained as historical hardening/evidence plan
Scope: `research/bench/whack-arch/tools/` and `research/bench/whack-arch/buildchain/ls_e2e_bench.py`
Inputs: architecture review findings (retrieval path traversal, missing-gate passes, integrity gaps, outcome/ok disagreement, parallel merge conflicts, oracle/corpus reproducibility, task-specific fixers, process/global state races, wrapper/provenance gaps).

This plan is organized so multiple workstreams can proceed concurrently while keeping **one writer per shared file**. `longscope_task.py` and `longscope_twoagent.py` are the contention points; they get dedicated owners and are fed by smaller, independently testable modules.

---

## 1. Goals and non-goals

### Goals

1. Close verification and confidentiality holes:
   - workspace path traversal in retrieval/edit helpers;
   - missing hidden/visible tests silently passing;
   - tamper controls covering pytest configuration and `conftest.py`;
   - hidden-test leakage through repair context and workspace artifacts.
2. Make verification results trustworthy and internally consistent:
   - one source of truth for `ok` / `outcome`;
   - no hardcoded “verified” flags;
   - oracle classification and corpus replay reproducible and fail-closed.
3. Make parallel execution safe:
   - real conflict detection for parallel phase branches;
   - no silent overwrite of concurrent edits;
   - thread-safe integrity and per-attempt logs/deadline.
4. Keep the agent engine repository-generic:
   - remove task-specific deterministic fixers from the default path;
   - make any harness-authored code explicit in results.
5. Improve operability and benchmark provenance:
   - atomic run outputs, stale-result protection, recorded run provenance;
   - robust subprocess timeout/reaping and bounded gate caching.

### Non-goals

- Redesigning the model runtime (`llama-server`, slot pool, KV fork/restore) beyond concurrency safety at the harness boundary.
- Changing task specifications or hidden test semantics.
- Replacing the local model or tuning prompt/model parameters.
- Building a web service or long-lived daemon.

---

## 2. Frozen interface contracts (Wave 0)

Freeze these before parallel implementation starts so lanes can work against stable APIs. Each contract gets a small test file first (TDD preferred).

### C1. Workspace path guard (`tools/workspace_guard.py`, new)

```python
resolve_workspace_path(ws: Path, rel: str, *, allow_tests: bool = False,
                       must_exist: bool = False) -> Path | None
is_workspace_relative(path: Path, ws: Path) -> bool
```

Rules:
- Reject absolute paths, drive-qualified paths, `..` segments, NULs, leading-dot control dirs (`.harness`, `.git`).
- Resolve symlinks/junctions; final path must remain inside `ws.resolve()`.
- `allow_tests=False` rejects evaluator test paths.
- `read_files`, `read_range`, `find_symbol`, `pack`, `api_index`, and `apply_edits` all use the same helper.
- Tests: `../` escapes, absolute paths, Windows drive letters, symlink/junction escape, hidden/reference task paths, valid repo paths, new files under existing directories.

### C2. Gate completeness schema (`tools/longscope_task.py` consumers)

`run_gates()` result must carry explicit state rather than relying on `.get("exit", 0)`:

```python
gates = {
  "visible": {"state": "pass|fail|error|missing", "exit": 0, "required_files": N, "copied_files": M, ...},
  "hidden":  {"state": "pass|fail|error|missing|not_configured", "exit": 0, ...},
  "complete": bool,
  "errors": [...],
}
```

Decision rules:
- If `task["visible"]` is true and `copied_files == 0` => gate `error`/`missing`, never pass.
- If `task["hidden"]` is true and `copied_files == 0` => gate `error`/`missing`, never pass.
- Hidden tests are always run in an isolated snapshot; snapshot/copy failure is fail-closed, never an in-place main-workspace fallback.
- Hidden test tail passed to any model/repair prompt is reduced to non-leaking summary (see C6).

### C3. Outcome contract (`tools/outcome.py`)

`compute_outcome(result, task=None)` is the single source of truth. Define a helper:

```python
outcome_allows_ok(outcome: str, mode: str, red_expected: bool = False) -> bool
```

Rules:
- `longscope_task.py` derives `result["ok"]` from outcome (or records `mode_ok` separately for red/reference) so `ok == True` and `outcome == "failed"` cannot coexist.
- `levels` are derived only from checks actually executed; a failed run cannot report L1 verification true.
- `verification_summary()` reports `None` / `False` for checks that did not run; remove hardcoded `True` for tautology/doc/duplicate/syntax guards or populate them from real events.
- Include `oracle["gate"]["ok"]`, gate completeness, and mutation check (when enabled) in outcome.
- Preserve structured `checks` keys used by existing tests where possible; add new keys rather than silently changing old meanings.

### C4. Oracle / corpus interface (`tools/oracle.py`)

- All entry points accept `py` and `tree` explicitly; no implicit `whack-26` venv fallback when task runner has selected `PY`.
- `prepare(tree, relations_file, reference_tree=None, py=None)` classifies `AssertionError` failures as `delta`, but `error`/`crashed`/`timeout` as `unclassified` unless an explicit task opt-in says otherwise.
- `classification_gate()` result is returned and enforced by the runner, not only logged.
- Separate replay spec from recorded golden data:
  - `corpus.json` = boundary step spec (existing shape);
  - `corpus.golden.json` = checked-in captured cases, replayed at runtime;
  - explicit maintenance command refreshes golden captures; normal runs never silently recapture baseline.
- `replay_corpus()` fails on non-zero runner exit, timeout, or missing cases.
- Optional hardening: evaluate relations against a copied tree (or per-relation subprocess) so relation side effects cannot mutate the live workspace; at minimum detect/report workspace mutations.

### C5. Integrity contract (`tools/integrity.py`)

- Add a thread-safe per-tree verifier (`check_tree(tree)`) returning violations without shared mutable state; the attempt-level owner reconciles violations and writes the manifest once.
- Lock evaluator tests **and** test-infrastructure files that affect collection/execution when present: root `conftest.py`, `pytest.ini`, `pyproject.toml`, `setup.cfg`, `tox.ini`, `sitecustomize.py`, and `tests/conftest.py`.
- `apply_edits` rejects writes to locked paths by default; any intentional generated test must be restricted to `tests/test_agent_*.py` and run in a way that cannot alter evaluator collection (or be excluded from evaluator gates).
- Do not write hidden test destination names/hashes into a model-readable workspace file; keep manifest hashes in run-control state or store only opaque digests.

### C6. Prompt/leakage contract

- Only visible test source may be quoted into model prompts (`failing_test_source` allowlist stays).
- Hidden gate failure evidence given to repair is limited to counts/categories such as “hidden failures: 2”, never test filenames, traceback lines, assertion text, or values.
- Retrieval tools cannot read outside workspace, hidden dirs, reference dirs, or `.harness`.

### C7. Parallel merge contract (`tools/longscope_twoagent.py`)

- Branch result includes `changed_files` (including deletions) and `merge_conflicts`.
- Merge is rejected if a branch changed a file that `main_ws` also changed since the branch snapshot, unless both changes are byte-identical.
- Merge conflict is a phase failure or explicit unresolved merge record; never last-writer-wins silently.
- Merged main workspace is validated (phase gate or lightweight syntax/preflight) before subsequent phases proceed.
- Failed/unresolved branch changes are not merged by default; if merge-before-repair is needed, record it explicitly.

---

## 3. Work packages

### WP1 — Outcome and reporting truth (independent)

**Files:** `tools/outcome.py`, new `tools/test_outcome_contract.py` (or `tools/test_support_modules.py` section)
**Depends:** none (contract C3 frozen)
**Size:** S/M
**Owner:** Lane A

Tasks:
1. Implement `outcome_allows_ok()` and update `compute_outcome()`:
   - missing/incomplete gates => `failed` with explicit reason;
   - oracle classification gate failure => `failed`;
   - corpus failure => `failed`;
   - mutation failure (if enabled) => `failed`;
   - `success_verified` only when prerequisite evidence is complete; otherwise `success_unverified` where intended.
2. Fix `levels` derivation (no L1 on failed/unrun verification; L2 from actual validator result; L4/L5 not overstated).
3. Rewrite `verification_summary()` to consume real `result` evidence and return `None`/false for unrun checks.
4. Add table-driven unit tests for every outcome state, tamper, missing hidden, oracle failure, corpus failure, red/reference modes, and `ok`/outcome consistency helper.
5. Document the removed `--oracle-strict` ambiguity in module docstring (runner integration handled in WP4).

Acceptance:
- No input produces `result["ok"] is True` with a failing `outcome` after integration.
- Tests prove failed runs never claim L1=True due to a truthy integrity dict.
- Hardcoded verification flags are removed or backed by actual recorded checks.

---

### WP2 — Oracle/corpus reproducibility and classification (independent)

**Files:** `tools/oracle.py`, new tests in `tools/test_oracle.py` / `tools/test_oracle_reproducibility.py`
**Depends:** none (contract C4 frozen)
**Size:** M
**Owner:** Lane B

Tasks:
1. Thread `py` through `prepare`, `evaluate`, `record_corpus`, `replay_corpus`; remove implicit `whack-26` venv selection when a task Python is supplied.
2. Change baseline classification:
   - `fail` (AssertionError) => delta candidate;
   - `error` / `crashed` / `timeout` => unclassified unless explicit opt-in;
   - fail classification gate on mismatch/invalid/unclassified.
3. Validate relation classification against a reference tree when one is available; expose command/helper to build reference workspace for `prepare(..., reference_tree=...)` (runner wires it in WP4).
4. Split corpus spec from recorded golden captures:
   - add `corpus.golden.json` support / explicit `--record-corpus` maintenance path;
   - runtime replay uses checked-in golden data and fails if missing/stale/runner error;
   - preserve backward compatibility for existing specs where possible; document migration.
5. Isolate relation execution: per-relation timeout, fresh state warning/enforcement, optional copy-tree evaluation so relations cannot mutate evaluated workspace; add tests with a mutating relation and an exception relation.
6. Test wrong interpreter scenario, error-vs-delta classification, reference validation, golden replay, runner crash, mutation side effect.

Acceptance:
- A typo/import error in a relation is not silently called a delta.
- `longscope_task` can pass task-specific `PY` and a reference tree into oracle preparation (integration tested in WP4).
- Corpus replay does not recapture baseline during normal runs.

---

### WP3 — Path safety, integrity, and workspace guard (independent)

**Files:** new `tools/workspace_guard.py`, `tools/integrity.py`, new tests `tools/test_workspace_guard.py`, `tools/test_integrity_guard.py`
**Depends:** none (contracts C1/C5 frozen)
**Size:** M
**Owner:** Lane C

Tasks:
1. Implement `workspace_guard.py` with canonical path containment, symlink/junction resolution, evaluator-path predicate, and unit tests.
2. Make `Integrity` thread-safe / per-tree:
   - immutable expected-hash map;
   - `check_tree(tree)` returns violations;
   - attempt owner reconciles and records tamper once;
   - manifest written safely (or moved outside mutable workspace metadata).
3. Extend locked infrastructure paths and expose `is_locked_path(rel)` for `apply_edits`/runner.
4. Stop leaking hidden filenames in workspace manifest; ensure hidden verification hashes are checked from task sources into isolated copy only.
5. Add tests for: visible restore, `conftest.py` tamper, `pyproject.toml` tamper, concurrent checks from two threads, hidden snapshot tamper, manifest non-leak.
6. Add compatibility shim if existing callers use old `verify_and_restore()`; keep old API delegating to new safe implementation so WP4 can integrate incrementally.

Acceptance:
- `resolve_workspace_path(ws, "../../../buildchain/.../hidden/test_x.py")` returns `None`.
- Concurrent branch checks produce no lost tamper records or manifest corruption.
- Test-infrastructure edit is rejected/flagged.

---

### WP4 — Task runner hardening and integration (single writer)

**Files:** `tools/longscope_task.py` only
**Depends:** C1/C2/C3/C4/C5 contracts; consumes WP1/WP2/WP3 outputs; can start independent sub-items in parallel with WP1–WP3 if interfaces frozen.
**Size:** L
**Owner:** Lane D (sole writer)

Split into ordered sub-packages by owner:

#### WP4a — Verification correctness and leakage (start immediately where independent)

1. Gate completeness:
   - track required vs copied visible/hidden files;
   - missing/empty declared test sets => explicit gate error/failure;
   - remove in-place hidden fallback; on snapshot failure fail closed and clean up temp;
   - always clean hidden snapshot; never copy hidden into main workspace.
2. Repair/leakage:
   - sanitize hidden failure evidence for final repair hints (`gates["hidden"]["tail"]` reduced to counts/categories);
   - keep visible-source allowlist; use workspace guard for `failing_test_source` path reads;
   - verify hidden names don't appear in prompts/log summaries exposed to model.
3. Fix `gate` closure bug for `--protocol single` (define gate once for all agent modes or pass through a small factory).
4. Wire outcome contract: compute outcome before setting `ok`; derive `ok` with `outcome_allows_ok`; include mode expectations for red/reference without conflation.
5. Wire WP2 oracle parameters: pass selected `PY`, reference tree, classification gate result; record corpus golden path; fail run on classification gate failure.
6. Wire WP3 path guard into `overlay_reference`, `copy_tests`, plan validation, and gate/repair path handling.

#### WP4b — Process, cache, and attempt concurrency

1. Per-attempt state instead of process globals:
   - replace `os.environ["HARNESS_DEADLINE_TS"]` race with per-attempt deadline object/argument or thread-local passed into agent runtime; keep env compatibility only for single-run subprocesses;
   - ensure per-attempt `--out`/events/agent-log paths are isolated (generate unique default paths if `--out` absent);
   - make `VISIBLE_TESTS` per-run context, not module-global mutable set.
2. Subprocess hardening:
   - kill process tree on timeout (Windows job/taskkill equivalent; non-Windows process group);
   - avoid running visible and hidden full suites concurrently with each using `-n auto`; either serialize or cap combined workers;
   - ensure timeout failure is distinguishable from a real exit code.
3. Gate cache:
   - fingerprint content of all files tests can observe (or full manifest excluding noisy/generated files);
   - bound/LRU cache or make it per-run;
   - include task/runner version in key.
4. Workspace copying:
   - `copy_tests` creates `ws/tests`, supports nested task test dirs, returns/validates counts;
   - apply ignore patterns at top level carefully so source packages named `cache` are not dropped;
   - resolve repo/python paths without silent fallback hides (report fallback in result/provenance).
5. Plan validation:
   - reject unsafe/`..` paths and IDs not safely sortable;
   - validate phase ids/dependencies types consistently;
   - optionally record files actually edited vs declared.

Tests:
- missing hidden dir => failed, not success;
- snapshot failure => fail closed and no hidden file remains in main ws;
- single protocol + final repair does not raise;
- oracle failure => ok false / outcome failed;
- parallel attempts have distinct deadlines/logs;
- timeout kills descendants (simulate child process);
- non-py fixture edit invalidates gate cache.

Acceptance: WP4 integration tests plus existing `test_task_runner_extra.py`, `test_harness_gates.py`, `test_harness.py` pass.

---

### WP5 — Agent engine: retrieval safety, merge conflicts, generic cleanup (single writer)

**Files:** `tools/longscope_twoagent.py` only (and new tests in separate files)
**Depends:** WP3 `workspace_guard` (C1), C6/C7, WP1 outcome reporting fields; consumes WP4/C2 schema if needed.
**Size:** L
**Owner:** Lane E (sole writer)

Sequenced inside the owner (or parallel patch proposals merged by owner):

#### WP5a — Retrieval and edit path safety

1. Replace `read_files` raw path join with `workspace_guard.resolve_workspace_path`; enforce same for `pack`, `api_index`, `live_files`, `live_files_for_phase`, `_format_read_ranges`, `current_files`, `snippet` helpers.
2. Keep tests/ hidden/reference blocked; test traversal from `ws` to `buildchain/longscope/<task>/hidden/test_*.py` and `reference/apply.py`.
3. Route `apply_edits`, `_safe`, `_structured_edit`, `whole_file`, diff paths through the guard; no symlink/junction escape; preserve existing create rules.
4. Add security regression tests with temp workspace + sibling secret `.py` and task fixture.

#### WP5b — Parallel merge conflict detection and concurrency

1. Snapshot includes hashes + file set (to detect deletions); return changed/deleted files.
2. Before merge, compare branch changes against current `main_ws` state:
   - if branch changed and main changed since fork snapshot and bytes differ => conflict;
   - record conflict details (`path`, `phase`, `main_hash`, `branch_hash`);
   - policy: do not silently overwrite; mark phase unresolved/failed with conflict reason (or invoke bounded merge repair if explicitly designed later).
3. Propagate deletions safely when no conflict; remove files in main only if main matches fork snapshot and branch deleted it.
4. Merge only after branch phase result decision; do not merge failed/unresolved phase edits by default; after merge, re-run combined phase gate/preflight on main workspace.
5. Pass per-branch `Integrity` clone/check via `check_tree` contract; reconcile tamper records in main thread.
6. Track applied-edit paths per branch to improve overlap detection; retain declared-file batching as optimization.
7. Tests: two branches edit same undeclared file => conflict; two branches edit different files => both merged; branch deletes file => deletion applied; branch edits file changed earlier in main => conflict; failed branch not merged; merged state re-gated.

#### WP5c — Generic agent cleanup and harness-authored accounting

1. Remove/disable benchmark-specific deterministic fixers by default:
   - no `SCHEMA -> "v1"` special case;
   - no hardcoded `_scoped_key` implementation;
   - no visible-test literal inference unless explicitly enabled by task policy;
   - preflight required-symbol inventory heuristic becomes warning unless task explicitly declares required symbols/contracts.
2. Keep safe deterministic fixes (syntax/placeholder rejection/duplicate-def guard) if they are task-agnostic.
3. Record any harness-authored code/stub insertion in phase/result metadata (`harness_authored` paths/edits) so outcome/benchmark can separate model work from harness work.
4. Add tests with a temp repo proving no hardcoded constant/helper appears, preflight false positives don't hard-fail, and harness-authored metadata is emitted when any fixer is explicitly enabled.

Acceptance: WP5 tests plus existing `test_harness_repairs.py`, `test_harness_core_extra.py`, `test_harness.py` pass; security path test cannot read sibling/task hidden files.

---

### WP6 — Benchmark wrapper, provenance, and docs sync (partly independent)

**Files:** `buildchain/ls_e2e_bench.py`, new tests in `tools/test_cli_scripts.py` or `tools/test_e2e_wrapper.py`; docs/architecture status note
**Depends:** none for wrapper mechanics; provenance fields should match final outcome schema (C3) and can be finalized after WP1.
**Size:** S/M
**Owner:** Lane F

Tasks:
1. Run output isolation:
   - create unique run directory/stamp or atomically write `<task>.json` and summary;
   - delete/ignore previous result at start; never read stale prior JSON if current run crashes;
   - summary includes `error` and `rc` and only current run fields.
2. Provenance: record task hash/content, tool commit or file hashes, model file path/name/hash, prompt version/hash, all `HARNESS_*` values that affect behavior (redact none or list explicit), runtime env/runtime mode, host/GPU scheduler job id if available.
3. Streaming/observability: don't buffer all stdout in `StringIO` if long runs need live logs; write log incrementally or tee to file.
4. GPU scheduler precondition: wrapper should refuse to start or emit a clear preflight error unless launched through `gpuq` (or document/verify `GPUQ_JOB_ID`/equivalent) so direct runs cannot bypass serialization.
5. Align documented tuned flags with actual env set by wrapper; update architecture notes after implementation.
6. Tests: crash before output leaves no stale success summary; provenance contains required fields; wrapper handles non-zero outcome consistently.

Acceptance: no stale-result path; summary always reflects current run; provenance sufficient to reproduce config.

---

### WP7 — Integration verification and end-to-end smoke (last wave)

**Files:** no production ownership; new integration test file `tools/test_hardening_integration.py`, optional run artifacts.
**Depends:** WP1–WP6.
**Owner:** Integration owner (can be Lane A/D depending availability)

Tasks:
1. Cross-workstream integration tests using temporary repos/tasks:
   - tamper attempt in visible/conftest => `unsafe_invalid`;
   - missing hidden dir => `failed` not success;
   - oracle classification mismatch or corpus regression => `ok false` + outcome `failed`;
   - parallel phase conflict => explicit conflict, no lost edit;
   - `read` traversal attempt cannot read hidden/reference;
   - final repair with `--protocol single` works;
   - hidden prompt sanitization (no hidden filename/assert text in model-visible hint).
2. Run targeted existing suites:
   - `tools/test_task_runner_extra.py`
   - `tools/test_harness_gates.py`
   - `tools/test_harness_repairs.py`
   - `tools/test_harness.py`
   - `tools/test_harness_core_extra.py`
   - `tools/test_support_modules.py`
   - `tools/test_oracle.py`
   - `tools/test_cli_scripts.py`
3. If running real GPU end-to-end (`ls1`, `unseen-tags`), do it only through the local `gpuq` scheduler per repo policy; do not launch `llama-server` directly in parallel. Record artifacts under a fresh run directory.

Acceptance: all targeted unit suites pass; migration notes documented; no known high-severity finding remains without a test.

---

## 4. Parallel execution map

### File ownership / contention

| File | Sole writer | Read/consume by |
|---|---|---|
| `tools/outcome.py` | Lane A (WP1) | WP4, WP5, WP6 |
| `tools/oracle.py` | Lane B (WP2) | WP4 |
| `tools/workspace_guard.py` (new) | Lane C (WP3) | WP4, WP5 |
| `tools/integrity.py` | Lane C (WP3) | WP4, WP5 |
| `tools/longscope_task.py` | Lane D (WP4) | integration |
| `tools/longscope_twoagent.py` | Lane E (WP5) | integration |
| `buildchain/ls_e2e_bench.py` | Lane F (WP6) | integration |
| new test files | each WP owner | integration owner may add WP7 file |

Do not let two lanes edit `longscope_task.py` or `longscope_twoagent.py` concurrently. If using git/worktrees, treat those two files as single-writer branches and merge in order; if not using version control, coordinate edit windows or use patch handoff files through the owner.

### Wave schedule

**Wave 0 — Contracts + baseline (short, serial)**
- Freeze C1–C7 signatures and expected gate/outcome shapes in this document.
- Add/agree regression test names and fixtures (tests can be written by each owner; no production edits yet conflicts).
- Capture baseline targeted test results and one `ls3`/`unseen-tags` fixture shape if available.

**Wave 1 — Independent modules (parallel: Lanes A, B, C, F)**
- Lane A: WP1 outcome contract.
- Lane B: WP2 oracle/corpus.
- Lane C: WP3 workspace guard + integrity.
- Lane F: WP6 wrapper/provenance (mechanics first; finalize schema after A).
- Lane D can start WP4a items that depend only on C2/C6 (hidden cleanup, repair sanitization, gate bug, plan validation) while waiting for C3/C4/C5.
- Lane E can start WP5a path guard only after C1 is available; otherwise prepare tests/patch proposals for `longscope_twoagent.py` to be applied by its owner.

**Wave 2 — Integration-heavy files (parallel where owners are distinct: Lanes D, E, A/B/C as reviewers)**
- Lane D integrates WP1/WP2/WP3 APIs into `longscope_task.py` (WP4a then WP4b).
- Lane E integrates C1/C7 into `longscope_twoagent.py` (WP5a → WP5b → WP5c).
- Lanes A/B/C finish module edge cases and review integration tests.

**Wave 3 — Cross-cutting verification (serial gate)**
- WP7 integration suite, full targeted regression, optional gpuq-scheduled smoke.
- Docs sync and release/rollback notes.

### Dependency graph

```
C1 workspace_guard ──► WP3 integrity ──┐
                                      ├─► WP4 longscope_task ──► WP7 integration
C3 outcome ──► WP1 outcome.py ─────────┤          ▲
C4 oracle/corpus ──► WP2 oracle.py ────┤          │
C2/C6 gate/prompt contract ─────────────┘          │
C7 merge contract + WP3 ──► WP5 longscope_twoagent ┘
WP6 wrapper (independent; provenance schema from C3)
```

---

## 5. Test and acceptance matrix

| Finding / risk | Test expectation | Primary WP |
|---|---|---|
| `read_files` traversal leaks hidden/reference | traversal returns empty/None; sibling secret unreadable | WP3, WP5a |
| missing hidden/visible tests pass | declared empty/missing test set => failed outcome | WP3, WP4a, WP1 |
| tamper via `conftest.py`/pytest config | edit rejected or outcome `unsafe_invalid` | WP3, WP4a |
| hidden fallback in main ws | snapshot failure fails closed; main ws has no hidden files afterwards | WP4a |
| outcome/ok contradiction | `ok` derived from outcome; oracle/corpus failure => ok false | WP1, WP4a |
| inflated verification labels | failed/unrun checks show `False`/`None`; levels truthful | WP1 |
| `gate` unbound on single protocol | final failure triggers repair path without exception | WP4a |
| parallel merge lost update | concurrent same-file edit yields explicit conflict; no silent overwrite | WP5b |
| failed branch merged | unresolved/failed phase not merged by default; merged state re-gated | WP5b |
| shared Integrity race | concurrent branch checks preserve all tamper reports | WP3, WP5b |
| parallel attempt deadline/log race | parallel attempts get isolated deadlines/logs/visible set | WP4b |
| oracle uses wrong venv | unseen repo/oracle uses task `PY` (assert passed argv/env) | WP2, WP4a |
| relation error called delta | exception/error => unclassified/invalid; fail gate | WP2 |
| corpus baseline drift | runtime replays checked-in golden; does not recapture | WP2 |
| hidden tail in repair prompt | hidden filename/assert text absent from prompt builder output | WP4a |
| task-specific deterministic fixers | generic engine emits no hardcoded schema/helper/stub by default | WP5c |
| timeout leaks xdist children | descendant process terminated after timeout | WP4b |
| gate cache stale on fixture edit | non-py content change invalidates cached verdict | WP4b |
| wrapper stale summary | crash before result writes no previous success fields | WP6 |

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Removing deterministic fixers lowers model success rates | Record `harness_authored` separately; keep opt-in task policy for benchmark comparisons; report both before/after metrics. |
| Stricter hidden/gate semantics turns previously green runs into failures | Update expectations intentionally; add migration note; keep detailed failure reason in result. |
| Oracle/corpus golden split affects existing task files | Support legacy spec replay until golden files are regenerated; add migration script and tests; do not silently overwrite task data. |
| Reference-tree relation validation requires building reference workspace | Encapsulate workspace+reference creation in helper; allow `--no-reference-check` only for exploratory runs, never default scoring. |
| Parallel merge conflicts block more phases | Conflict should trigger bounded phase repair or explicit failed outcome, not silent merge; add clear hint and test fixture. |
| Thread-safe Integrity API breaks existing callers/tests | Keep `verify_and_restore` compatibility wrapper; add new `check_tree` API first, migrate callers incrementally. |
| Per-relation subprocess increases run time | Default to one process with isolation flag; at minimum per-relation timeout and copy-tree evaluation; measure overhead on ls1/ls3. |
| No git/worktree available | Enforce file ownership, use handoff patches for longscope files, run targeted tests after each handoff. |

---

## 7. Implementation status (2026-12-22)

Implemented and covered by `tools/test_hardening_contracts.py` plus updated
existing suites (880 tests passing):

- C1/WP5a: `tools/workspace_guard.py` canonical containment guard; wired into
  `read_files`, `pack`, `api_index`, `live_files`, `read_range`, `find_symbol`,
  `apply_edits` and locked-path rejection.
- C2/WP4a: `run_gates` emits `state`/`required_files`/`copied_files`,
  `complete`/`errors`; missing visible/hidden tests fail closed; hidden snapshot
  failure no longer falls back in-place; hidden runs cap xdist workers.
- C3/WP1: `outcome_allows_ok`/`mode_ok`, truthful `levels` (failed/unrun checks
  never report L1), gate completeness/oracle-gate/mutation checks in outcome,
  `verification_summary` no longer hardcodes True; runner derives `ok` from
  outcome.
- C4/WP2: oracle `py` threaded through runner, `allow_error_delta` opt-in
  (task metadata added to ls1/ls2/ls3), corpus golden capture/load
  (`corpus.golden.json` generated for ls3; `--record-corpus` maintenance path),
  fail-closed replay on runner error/timeout/no recorded cases.
- C5/WP3: thread-safe `Integrity.check_tree`, locked test infrastructure
  (`conftest.py`, pytest config, `sitecustomize.py`), manifest no longer leaks
  hidden names/hashes; `apply_edits` rejects locked infra paths.
- C6: hidden repair evidence reduced to counts/states; retrieval blocks
  traversal/control/hidden paths; visible-source allowlist retained.
- C7/WP5b: parallel merge snapshot conflict detection + deletions + syntax
  validation; unresolved branches skipped by default
  (`HARNESS_MERGE_UNRESOLVED=1` opt-in).
- WP5c: benchmark-specific fixers (`SCHEMA -> "v1"`, visible-test literal
  inference, `_scoped_key` implementation) require explicit opt-in
  (`allow_deterministic_fixers` / `HARNESS_DETERMINISTIC_FIXERS`); harness
  authored constant/helper/stub edits recorded in `harness_authored`; heuristic
  inventory items become warnings unless declared in spec/`required_symbols`.
- WP6: wrapper refuses direct runs outside gpuq (unless
  `HARNESS_ALLOW_DIRECT=1`), removes stale outputs, streams logs, writes summary
  atomically with provenance hashes/env.
- WP4b (partial): subprocess tree termination on timeout, content fingerprint
  across all observable files, bounded LRU gate cache, per-attempt deadline
  thread-local, nested task test copy support, top-level-only cache ignore.

Additional review fixes (second pass):

- Nested visible/hidden test trees use 
glob consistently across
  copy_tests, 
un_gates, visible path construction, and Integrity.hidden
  (flattened destination names).
- longscope_task builds a temporary reference workspace and passes
  
eference_tree to oracle.prepare, failing the run on reference validation
  errors.
- oracle.run_relations and _corpus_run execute against an isolated copy of
  the evaluated tree (opt-out ORACLE_ISOLATE=0); mutating relations cannot
  touch the live workspace.
- Path guard now covers remaining raw joins (current_files,
  method_excerpts_for_directives, contract/inventory helpers, fixers,
  current_impl, doc_check_file, _test_source_snippet, _diff_summary).
- Missing-method stubs and deterministic fixers are gated by
  deterministic_fixers_enabled(task); harness-authored edits are recorded.
- Per-attempt deadline no longer writes global HARNESS_DEADLINE_TS; omitted
  --out gets a unique attempt output path; gate cache is lock-protected and
  versioned; check_plan validates malformed ids/deps/files.
- Results/summaries carry schema_version and harness_version; GUI summary
  derives ok from outcome.
- Many-file phases include import/class-header anchors for every phase file;
  repair hints include failing source locations, local dependency modules, and
  import headers for NameError/ImportError failures.
- Last-phase oracle evaluation enforces delta relations (not pending), so
  cross-file wiring failures surface during phase repair.
- Wrapper tests cover gpuq preflight refusal, stale-success cleanup, crash
  summary, and provenance presence.

Task audit (baseline/reference relation classification):
- ls1: 2 invariants pass baseline/reference; 6 deltas fail baseline with
  ModuleNotFoundError for the new registry API and pass reference.
- ls2: 4 invariants pass; 5 deltas fail baseline with missing 
etry module or
  missing metrics API and pass reference.
- ls3: 5 invariants pass; 4 deltas fail baseline with missing schema kwarg /
  invalidate API and pass reference; corpus.golden.json matches corpus.json.
- oracle_allow_error_delta: true remains required for ls1/ls2/ls3 because the
  intentional missing-API baseline failures are non-AssertionError exceptions;
  reference validation passes for all three.
- Unseen tasks (unseen-tags, unseen-export,
  unseen-ledger-budget-rollover, unseen-ledger-tag-retag): red visible/hidden
  fail, reference visible/hidden pass.

Deferred/optional: per-run context refactor of VISIBLE_TESTS (currently the
task-visible set is process-global but stable within a run).

## 8. Definition of done

1. Every item in the acceptance matrix has an automated test.
2. `longscope_task` results satisfy `result["ok"] == outcome_allows_ok(result["outcome"])` for agent/reference modes, with explicit red-mode handling.
3. No model-visible context or prompt contains hidden test source, hidden test names/assertions, or reference solution paths.
4. Parallel phase execution either merges disjoint changes cleanly or reports conflicts; no silent overwrite or lost deletion.
5. Oracle/corpus runs use task-selected interpreter and checked-in golden captures; classification gate failures fail the run.
6. Existing targeted test suites pass; optional GPU smoke runs only via `gpuq` and artifacts record full provenance.
7. Current quality gates from `docs/CODE_QUALITY.md` pass: `tools/run_cpu_checks.py`,
   `tools/test_harness_purity.py`, `harness/quality_ratchet.py`, and
   `harness/runner/task_lint.py` (plus relevant audit/probe/GUI/task
   red-reference checks). No scenario specifics in core code/prompts/comments/
   defaults/heuristics; new behavior documented and regression-tested.

---

## 8. Follow-up changes required after WP1–WP7 land

These are not part of the hardening work packages themselves, but are required before the harness can be treated as consistent, reproducible, and releasable.

### 8.1 Task bundle migration

- **Corpus tasks:** generate checked-in `corpus.golden.json` captures for every task that has a corpus spec (starting with `buildchain/longscope/ls3/corpus.json`), using the task-selected Python interpreter. Update task loading and docs so normal runs replay the golden file and never recapture it.
- **Relations tasks:** run reference-tree validation for every task with `relations.py` (`ls1`, `ls2`, `ls3`, `unseen-export`, `unseen-tags`, and future tasks). Fix relations that only passed the old classifier because baseline exceptions/errors were mislabelled as `delta`; add complete `EXPECTED_KIND` maps.
- **Task schema validation:** add a task-bundle linter (or extend the task loader) that checks before execution:
  - declared `visible`/`hidden` directories exist and contain at least one test;
  - `phase_tests` and `visible_test_paths` exist and match copied names;
  - `relations.py` has expected-kind coverage and reference validation;
  - `corpus` tasks have a matching golden capture;
  - required files and repo path resolve without silent fallback.
- **Reference/red mode revalidation:** run `--mode red` (must fail for the intended reason) and `--mode reference` (must pass) for every task under the new gate/outcome semantics and record the result as a task acceptance artifact.

### 8.2 Downstream consumers of changed result/event schemas

The result JSON, gate schema, outcome semantics, and event streams are consumed outside `longscope_task.py`. Update these together (or add schema-version tolerance):

- `tools/attempts.py` (aggregate attempt summaries)
- `tools/harness_gui.py` and GUI result/log readers/tests (`test_gui*.py`)
- `tools/_bench_report.py` and any archive/compare scripts
- `tools/longscope_model.py`, `tools/design.py`, `tools/mutation.py`, `tools/testdev_agent.py` if they call changed oracle/outcome/two-agent APIs
- `tools/ls_e2e_bench.py` summary extraction (must use the new outcome/ok fields and provenance)
- Add `schema_version` and `harness_version` to result, event, and summary JSON; decide how old archived results are labelled/read.

### 8.3 Deprecations and cleanup

- Remove or gate compatibility shims once callers migrate:
  - old in-place hidden fallback path and its comments/tests;
  - `--oracle-strict` ambiguity (replace with explicit outcome semantics and document migration);
  - old `Integrity.verify_and_restore` wrapper if all callers use `check_tree`;
  - task-specific deterministic fixers and their env flags/prompt text (or move them to an explicit opt-in benchmark profile);
  - obsolete `HARNESS_*` flags and stale tuned-flag documentation.
- Update embedded prompt/instruction templates that still describe old behavior (e.g., “deterministic missing-constant fallback”, hidden-tail quoting, gate semantics).
- Clean up accumulated `agent/runs/` workspaces, branch snapshot directories, `buildchain/slot_cache/`, and oversized logs; add a retention/cleanup command and avoid per-branch full-tree copies where snapshots/copies can be reused.

### 8.4 Re-baseline benchmarks and tune defaults

Because stricter gate honesty and removal of harness-authored fixers will change pass rates, wall time, and token counts:

- Re-run the benchmark tasks through `gpuq` with the new harness and record fresh results with full provenance; label old results as pre-hardening/legacy rather than mixing them in trend charts.
- Revisit tuned defaults (`HARNESS_MAX_WALL_S=1500`, `HARNESS_REPAIR_ATTEMPTS`, `HARNESS_NP`, ctx, xdist/worker settings, serialized full-suite gates) against the new timing profile.
- Explicitly measure and report the delta from removing task-specific deterministic fixers, including `harness_authored` counts where the opt-in profile is used.
- Reconfirm generic-repo behavior on `unseen-tags` and at least one non-whack fixture with a task-specific venv and no whack-26 path dependencies.

### 8.5 Documentation and architecture sync

- Update the authoritative architecture description and runbook to match the implemented contracts:
  - gate completeness/outcome schema and `ok` semantics;
  - hidden/visible test isolation and prompt-sanitization rules;
  - parallel merge conflict policy;
  - oracle classification semantics and golden corpus lifecycle;
  - locked test-infrastructure paths and integrity behavior;
  - wrapper provenance fields and required `gpuq` invocation;
  - task authoring guide for new tasks (`corpus.golden.json`, `EXPECTED_KIND`, test layout).
- Note existing `docs/ARCHITECTURE.md` appears to describe an older harness design; either update it or clearly point readers to the current long-scope harness architecture document to avoid two conflicting sources of truth.
- Update `README.md`, `docs/POLICIES.md`, and any skill/AGENTS instructions affected by wrapper/gpuq changes.

### 8.6 Residual security work not closed by WP1–WP7

Path guards and sanitized prompts protect the model’s retrieval/repair channels, but they do **not** sandbox code executed during pytest gates. Agent-edited modules run in the same filesystem/process context as the tests and can:

- open hidden/reference task files by absolute/relative filesystem paths at test runtime,
- inspect test modules/`sys.modules`/frame data during hidden gate execution,
- write copied hidden content into the workspace for later retrieval or logging.

Follow-up hardening should choose an explicit threat model and add one or more of:

1. OS-level filesystem isolation/ACLs or a container/runner boundary so test subprocesses cannot read `buildchain/longscope/<task>/hidden` or `reference/` (and cannot read sibling agent workspaces);
2. staging hidden tests through a runner that only exposes test inputs/expected values after execution, or executing hidden tests behind an isolation service;
3. static/AST anti-cheat checks for forbidden file access, dynamic imports, stack inspection, and test-module introspection in changed source;
4. moving task assets off the workspace drive/under a separate service account with deny-read permissions for the pytest process.

At minimum, document that hidden tests are hidden from the **model context**, not from **executed agent code**, until a sandbox boundary exists.

### 8.7 Continuous guardrails

- Add a single hardening regression command/script (or CI job) that runs the WP7 suite plus task bundle lint/reference/red checks before any harness release.
- Snapshot-test the result/outcome JSON schema and event schema so future changes cannot silently break GUI/archive readers.
- Retain reproductions for the original failure modes as fixtures: merge-bug workspace (`ls1_run4_merge_bug.agent_log.jsonl`), final-failure run (`ls2_run4_failed_final.json`), mutation-disabled success (`ls3_run19_success_mut0.json`), and the unseen-repo run (`unseen-tags.json`).


## 9. Task authoring notes

- Corpus tasks: keep corpus.json as the boundary spec and check in
  corpus.golden.json; refresh with
  python tools/longscope_task.py --task <id> --record-corpus using the task
  Python. Normal runs replay the golden file and fail on stale/missing data.
- Relations: baseline error results are unclassified unless the task sets
  "oracle_allow_error_delta": true; prefer raising AssertionError for
  intentional missing APIs so the opt-in is unnecessary. Reference validation
  runs automatically when 
eference/ exists and must pass all relations.
- Evaluator tests and test infrastructure (conftest.py, pytest configs,
  sitecustomize.py) are locked; generated agent tests must be
  	ests/test_agent_*.py.
- Results include schema_version, harness_version, and ok derived from
  outcome (mode_ok separately records red/reference expectations).
- Run uildchain/ls_e2e_bench.py only through gpuq; use
  HARNESS_ALLOW_DIRECT=1 only for explicit non-GPU wrapper tests.

## 10. Post-review repair-loop improvements (Dec 2026)

- Oracle relation evidence now includes the failing file:line and source line,
  and repair prompts show the failed relation source with line numbers and a
  >> marker on the failing line. Module-level helpers/classes referenced by
  the failed relation (e.g. _retry, _FakeClient) are included transitively
  so the executor can see what the relation actually calls.
- pply_edits rejects no-op edits whose new content equals the current text
  (counted as 
oop -> behavior strategy) and deduplicates identical edits in
  one batch.
- uto_targets still skips common modules with >8 word-hit tests, but now
  includes test files named after the module (token match, <=8) so phase gates
  import the module under change (e.g. 	est_research_openalex.py).
- ailing_test_source can quote ordinary repository tests for gates that run
  in the main workspace (llow_repo_tests=True), while hidden tests remain
  excluded by name/prefix. Phase/final repair hints therefore include the
  failing repo test source, not just the assertion line.
- Final repair live context uses 16k chars/file / 40k total so a full
  ase.py (including _record) is visible instead of truncating mid-method.
- LS2 task spec clarifies that routing 
equest_with_retries through the
  policy must preserve retryable-status/4xx/SourceError semantics, and
  extra_context packs 	ests/test_research_base.py (the existing contract
  test for 503->200 retries).
- Regression tests: 	est_hardening_contracts.py (oracle evidence/helper
  source, no-op rejection, repo-test quoting, auto_targets module-named tests).
- LS1 sets phase_tests to the repo tests covering the changed modules so
  isolated phase gates do not run the task-visible duplicate-registration test
  before adapters register in a later phase; final gates still run it.
- 	ools/replay_workspace.py replays the phase gate / final oracle /
  final gates (and optional JSON edits) on a saved workspace, so a prompt or
  fixer change can be verified at the failing point without a full e2e rerun.

- oracle_relation_api_hint lists module-level names a failing relation uses
  but the workspace module lacks (e.g. metrics.RETRY_COUNTS), and the hint is
  appended to phase/final repair prompts.
- ix_missing_local_imports deterministically adds a sibling-module import
  for runtime NameError: name 'X' is not defined when exactly one sibling
  module defines X; it runs before oracle/repair in phases and before final
  repair, and only writes source that compiles.
- Final repair snapshots the workspace and rolls back if post-repair gates or
  oracle are worse than pre-repair (e.g. a hidden-only failure guessing an edit
  that breaks visible tests).
- live_files truncation keeps both head and tail for large files so append
  anchors at the end of files like metrics.py remain visible.
- LS1 relations/spec now cover adapter capabilities explicitly
  (
elation_capabilities_match_the_contract: paper adapters declare
  year_filter, wikipedia/websearch declare query_only).
## 11. Final verified outcomes (Dec 2026)

- ls1 (run18, `job-9d12f4b1`): `outcome: success_verified`, `ok: true`,
  elapsed 1462.8s, visible 0, hidden 0, oracle `ok=True` (2 invariants +
  7 deltas incl. `relation_capabilities_match_the_contract`).
- ls2 (run17, `job-8d6dc267`): `outcome: success_verified`, `ok: true`,
  elapsed 1101.2s, visible 0, hidden 0, oracle `ok=True` (4 invariants +
  5 deltas).
- Unseen tasks: `unseen-tags`, `unseen-export`, `unseen-ledger-tag-retag`
  reached `success_unverified`; `unseen-ledger-budget-rollover` still fails
  (model repeatedly rewrites its recursive rollover helper incorrectly and
  loops on no-op/template repairs; added visible base-case test and reran).
- Full test suite: 907 passed (`buildchain/gui-venv/Scripts/python.exe -m
  pytest -q tools/test_*.py`); probe inventory updated for concurrent `_kvc_*`
  scripts and UTF-8 BOM-tolerant source read.
- Additional fixes during final iteration: missing declared phase file now
  triggers continuation/repair (rejected paths no longer count as touched);
  deterministic sibling-import fixer; oracle module-API hint; baseline diff
  covers all modified repo files; final-repair rollback on regression;
  visible contract tests for LS1 capabilities and LS2 metrics retry API;
  expanded LS1/LS2 phase_tests; `buildchain/slot_cache` cleaned.
## 12. Model generation failure-mode tests (Dec 2026)

- `tools/test_model_failures_twoagent.py` (156 tests): planner plan/directives,
  executor survey/initial edits/rejected retry/continuation/self-review,
  agent-test generation, mutation strengthening, parallel+primary repair,
  repair retry, final repair/retry, chat_with_reads transport/tool-loop.
- `tools/test_model_failures_design.py` (91 tests): D1 requirements, D2 tests,
  D3 phases, alignment/supervisor, model_repair, shared `_stage_ask`/parse.
- `tools/test_model_failures_aux.py` (124 tests): longscope_model plan/patch,
  testdev_agent per-symbol generation, opencode_model warmup, longscope_task
  model-plan/design consumption and `check_plan`.
- `tools/test_model_failures_proxy.py` (7 tests): OpenCode proxy forwarding
  failure modes (backend unavailable 502, forwarded 500, backend close,
  malformed backend JSON, malformed request body, mid-stream close, malformed
  SSE timing chunks).
- Guards added while testing: safe reply/edit normalization and wrong-type
  rejection; fail-closed design stages/parallel branches/supervisor; destructive
  repair rejection; no empty-content overwrite in longscope_model; testdev
  complete error handling; warmup validation; check_plan/model-result crash
  guards; mutation-strengthening rollback/recheck; repair rejection history
  preservation.

## 13. Deterministic scaffolding and focused repair retries (Dec 2026)

- `fix_decorator_imports_static(ws, paths)`: parses declared phase files,
  finds sibling-defined names used in decorators or class bases, and adds the
  missing `from .<sibling> import <name>` at module level. Runs after initial
  phase edits and after repair batches; only writes source that compiles.
- `fix_missing_module_exports(ws, text)`: handles `AttributeError: module 'x'
  has no attribute 'y'` and the oracle MODULE API CHECK hint
  (`- x is missing module-level name(s) ...: y`). Re-exports the sibling
  definition at module level via `_add_import_name`, which only edits
  top-level imports (never function-local imports) and validates compile.
  Wired into phase gate repair, oracle repair, and final repair.
- Repair-loop identical-output detector: repair replies are SHA-256 hashed;
  an exact repeat of an earlier reply in the same phase repair loop is
  rejected before parsing, recorded in rejection history/categories, and
  forces the next attempt to produce different edits.
- Phase repair retry prompt is now compact and focused: task/phase/goal,
  strategy, failure, `Your previous reply was rejected because: <why>`, the
  current focused source (hint files, then phase live files, then full live
  context), and a single JSON instruction. Final repair retry uses the same
  `FINAL REPAIR` + `Your previous reply was rejected because:` compact form.
- Existing best-candidate parallel repair, per-attempt rollback paths, and
  final-repair regression rollback remain unchanged and covered by tests.
- Regression tests: `test_hardening_contracts.py` covers sibling re-export
  (including the real oracle hint format and a function-local import of the
  same name), decorator-import fixing, and no-op rejection;
  `test_model_failures_twoagent.py` classifier recognizes both compact retry
  prompts. Full suite: see section 16.

## 14. Cooperative GPU yield for CPU-only final gates (Dec 2026)

- In the normal single-attempt longscope run, `longscope_twoagent.run()` stops
  its own `SharedRuntime` (llama-server) before returning, so the final
  gates/oracle/corpus-replay tail (~75-120s) runs with no GPU process while the
  gpuq job still holds its exclusive reservation and temps drop.
- `longscope_task.py` now calls `_gpuq_yield_if_idle()` before pre-repair final
  gates and before post-repair final gates, and `_gpuq_acquire()` before the
  final repair pass. Yield refuses to run unless `GPUQ_JOB_ID` is set,
  `HARNESS_GPU_YIELD` is enabled (default 1, exposed in `gui_config.py`),
  `runtime.exec_proc` is absent, and the executor `/health` port does not
  answer; this ensures llama-server has actually exited and released VRAM
  before the reservation is released. If reacquisition fails/times out, final
  repair is skipped (`repair_skipped`) instead of running outside the
  reservation.
- Shared-runtime multi-attempt runs (`--attempts > 1`, where `runtime.exec_proc`
  stays alive across attempts) intentionally skip the yield until the server
  is stopped; a yielded job's timeout keeps counting and reacquisition waits
  behind any job that started during the yield.
- Regression test in `test_hardening_contracts.py` covers refusal while
  llama-server answers or `exec_proc` is alive, yield/acquire state, disabled
  flag, and no `GPUQ_JOB_ID` no-op.

## 15. Targeted reasoning-budget and edit-method benchmarks (Dec 2026)

Tool: `tools/bench_reasoning_budget.py` (runs under gpuq, saved workspaces,
no full e2e). Outputs: `buildchain/reasoning_budget_bench.json` and
`buildchain/reasoning_budget_bench_rerun.json`.

- Planner plan (base n=1800): extra=0 truncated at 1800 (`finish=length`,
  invalid plan); extra=1600 and 4096 both valid, identical output
  (reasoning ~4906 chars, predicted_n 2126, wall ~25.4s with cached prefix).
  1600 extra is sufficient; 4096 gives zero output/time benefit.
- Planner directives (base n=700): extra=0/1600/4096 all valid and identical
  (reasoning ~279 chars, predicted_n 342); 0 extra already works.
- Design D1 (base n=1200): extra=0/1600/4096 all valid and identical
  (reasoning ~1073 chars, predicted_n 550); 0 extra already works.
- Executor repair ls2 metrics (raw vs reasoning with tool-read loop):
  raw 33.5s hit 3000-token cap and produced rejected edits (duplicate def
  retry_counts); reasoning_0/1600/4096 all looped 3 read rounds (12720
  reasoning chars) and returned only read requests, no edits, 79-100s wall.
  Budget changes did not change output.
- Executor repair unseen rollover: raw 35.0s hit 3000 cap and gave a no-op
  edit; reasoning_0/1600/4096 spent the entire token budget on thinking
  (11.4k/17.7k/26.6k reasoning chars, `finish=length`) and emitted no content;
  wall grew 66s -> 92s -> 137s with budget. Reasoning on executor repair gave
  no quality gain and increased wall time; keep executor raw unless thinking
  is separately bounded.
- Edit-method chooser -> applier with shared cached prefix:
  - Prefix reuse works: chooser `prompt_n=286`, `cache_n=2479` (ls2) /
    `cache_n=2307` (unseen); applier `prompt_n=445/1064`, `cache_n=2505/2333`;
    ~85-90% of the ~2.5k-token common prefix is reused.
  - Chooser parsed 2/2 after lenient JSON parsing and gave sensible
    `symbol_replace` directions.
  - Applier still failed both scenarios (ls2: 3 edits applied but record_retry
    rejected as 0 definitions; unseen: no-op edit), same failure class as the
    raw baseline (both hit 3000-token cap).
  - Two-stage wall 36.8s (ls2) and 46.0s (unseen) vs baseline 32.1s / 31.8s
    (~15-45% slower); extra chooser turn did not improve repair success in
    these probes.

## 16. Final verification (Dec 2026)

- Full suite: `1368 passed in 309.90s` via
  `buildchain/gui-venv/Scripts/python.exe -m pytest -q tools/test_*.py`.
- `buildchain/slot_cache` cleaned after benchmark runs; gpuq queue left to
  other users' jobs (no harness jobs running).

## 17. Deterministic fixer verification and repair-loop benchmark (Dec 2026)

- Fixed wiring gap: the final/phase oracle repair paths now append
  `oracle_relation_api_hint(...)` to the text fed to the deterministic fixers,
  and `fix_text` includes `failed_test_src` (both `longscope_task.py` and the
  phase gate path in `longscope_twoagent.py`).
- `fix_missing_module_exports` now also reads visible/hidden test source quoted
  in hints: `m = importlib.import_module("pkg.mod")` followed by
  `getattr(m, "NAME", ...)` or `m.NAME` implies a module-level export. This
  recovers names such as `record_retry` that only the visible test asserts.
- Verified on saved ls2 workspace (`lsls2-20261222-065041`):
  `fix_missing_module_exports` added `RETRY_COUNTS` and `record_retry` to
  `whack26/research/metrics.py`; phase gate exit=0, oracle ok=true, no model
  call (10.96s in `tools/bench_repair_loop.py`).
- Real `repair_once` benchmark on saved workspaces (`buildchain/repair_loop_bench.json`):
  - ls2 model-only (skipping fixer): failed after 157.7s; initial and retry
    replies both hit 2500-token cap and emitted template placeholder paths
    (`src/module.py`).
  - unseen-ledger-budget-rollover: failed after 92.5s; initial reply hit cap
    with placeholder paths, retry hit cap with a no-op edit.
- Repair truncation scan of main e2e results (`ls1/ls2/ls3/unseen-*`):
  14 repair calls total, 4 hit `predicted_n >= 2500`, 1 template-echo
  rejection. In the `ls3_e2e_best` snapshot, 5/8 repair calls hit the cap and
  6 template-echo rejections.

## 18. Applier method-adherence experiment (Dec 2026)

- `tools/bench_reasoning_budget.py` now supports method-specific applier
  schemas (`symbol_replace`: `symbol`+`replace`; `find_replace`: `find`+`replace`;
  `whole_file`: `content`), detects violations/template echoes, applies only
  adherent edits, and does one compact retry when non-adherent.
- Results (`buildchain/reasoning_budget_bench_adherence.json`):
  - Schema adherence worked: all parsed `symbol_replace` and `find_replace`
    edits matched required fields (0 violations); ls2 `whole_file` produced no
    parsable edits (hit 3000-token cap, two attempts, 69.8s).
  - Quality still did not improve: 0/6 applier runs passed (ls2 chosen
    symbol_replace applied 3 edits but `record_retry` rejected as 0 defs;
    forced find_replace applied 2 edits but check failed; unseen symbol/find
    were no-op edits; unseen whole_file applied but check failed).
  - All applier calls hit the 3000-token output cap; the bottleneck is output
    truncation/repair quality rather than method-schema adherence.
  - Shared-prefix caching still works (`cache_n` ~2300-2500, `prompt_n`
    286-1101); two-stage wall remained slower than baseline.

## 19. Final verification after follow-ups (Dec 2026)

- Targeted tests: `224 passed` (hardening + model failure twoagent + GUI env
  flag) and `36 passed` (`test_hardening_contracts.py`) after fixer changes.
- Full suite rerun after follow-ups: `1369 passed in 297.83s` via
  `buildchain/gui-venv/Scripts/python.exe -m pytest -q tools/test_*.py`.
- `buildchain/slot_cache` clean; no harness GPU jobs running.

## 20. Cap mitigation, native Qwen template, whole_file guard, template echo (Dec 2026)

- **Stop at first usable JSON object:** `_post()` now enables `stream: true`
  on `/completion` for prompts ending in `{` (`HARNESS_STOP_AT_JSON` default
  on) and uses `_post_stream_completion` + `_FirstJsonObjectScanner` to close
  the response as soon as the first complete usable JSON object is generated.
  Closing the connection cancels the rest of the server generation. The
  scanner also stops on a template-only `edits` object (`template_echo_at_json`)
  so placeholder echoes fail fast instead of running to the cap.
- Probe results (saved ls2/unseen repair prompts, kvc-opt and radix builds):
  raw streaming stop reduced wall from 30-35s (capped at 3000 tokens) to
  ~9.7-14.4s, with `predicted_n` 238-521, `trailing_chars=0`, and
  `early_stop_at_json=True`.
- **Native Qwen template executor path:** added `_native_chat()` using
  `/v1/chat/completions` with the model's native Qwen4 template and
  `chat_template_kwargs={"enable_thinking": false}`. `chat_with_reads()` uses
  it by default (`HARNESS_EXECUTOR_CHAT_TEMPLATE`, default on) with the raw
  streaming-stop path as fallback when disabled or when `_post` is replaced.
  Probe on kvc-opt build:
  - ls2 metrics: native 10.44s, finish_reason=stop, trailing=0, ok=true
    (4 edits applied, check passed); raw streaming 14.37s, clean JSON but
    edit rejected (duplicate def retry_counts).
  - unseen rollover: native 7.77s, finish_reason=stop, trailing=0, edit
    applied but check still false (model misdiagnosed truncated statement);
    raw streaming 10.53s, no-op edit.
  - `enable_thinking:false` avoids thinking-token burn; both builds tested.
- **Whole-file guard:** `apply_edits` rejects whole_file edits over
  `HARNESS_WHOLE_FILE_MAX_CHARS` (default 8000; 0 disables) with a clear
  reason to use symbol/find_replace or split edits. Prompt guidance added to
  `EXECUTOR_SYS`, repair prompts, and compact retries.
- **Template-echo reduction:** removed concrete placeholder examples
  (`src/module.py`, `ClassName`, `relative/path.py`) from `EXECUTOR_SYS` and
  `completion_contract`; added `src/module.py` to `_TEMPLATE_PATH_VALUES`;
  added compact `EXECUTOR_REPAIR_SYS` (no JSON placeholder examples) used by
  `repair_once` and compact repair retries.
- **Research notes (web):**
  - llama.cpp `--jinja` uses the native Qwen chat template; grammar /
    `response_format` JSON schema works with thinking off, while known
    llama.cpp issues exist when thinking is enabled (issue #20345).
  - Qwen4 native wire format guidance (froggeric Qwen-Fixed-Chat-Templates
    v23.0): exact `<|im_start|>`/`<|im_end|>` markers and tool turns matter;
    stray template formatting hurts cache reuse.
  - Qwen best practice: `enable_thinking: false` suppresses thinking content;
    `/no_think` can be used as an alternative signal.
  - Prompting guidance: concrete placeholder examples in system prompts prime
    the model to echo them; prefer abstract schema descriptions or
    constrained decoding, and keep repair prompts compact.
- Tests added: scanner/streaming abort, whole_file guard, native
  `chat_with_reads` template path, template-only early stop.
- **kvc-opt validation (`build-hip-kvc-opt/bin/llama-server.exe`, now the
  default in the benchmark scripts, matching `ls_e2e_bench.py`):**
  - Native template probe: ls2 10.44s ok=true (4 edits), unseen 7.77s clean
    JSON but check false; raw streaming stop 14.37s / 10.53s clean JSON.
  - Real repair loop (`buildchain/repair_loop_bench_kvcopt.json`):
    - ls2 with deterministic fixer: success in 12.24s, no model call.
    - ls2 model-only: **success in 96.94s** (repair 93.18s), `predicted_n=508`
      (no cap), 3 edits applied, gate exit 0, oracle ok=true (previously
      radix failed after 157.7s).
    - unseen rollover: failed in 35.18s (`predicted_n=142`, no cap), edit
      applied but gate still failing (model misdiagnoses the truncated
      `visited.discard` statement).
- Full suite after all changes: `1373 passed in 296.57s` via
  `buildchain/gui-venv/Scripts/python.exe -m pytest -q tools/test_*.py`.
- `buildchain/slot_cache` clean; no harness GPU jobs running.

## 21. Template-echo early-abort benchmark (Dec 2026)

- `tools/bench_template_echo.py` replays recorded template-echo capped model
  outputs from `buildchain/**/*.agent_log.jsonl` through the new scanner and
  fake SSE stream consumer. Output: `buildchain/template_echo_bench.json`.
- 48 capped template-only entries found:
  - median `predicted_n` = 4096; median first complete template object = 201
    chars; median consumed fraction = 1.91% of the capped text (mean 3.34%).
  - median estimated tokens saved = 3,812; median old wall = 53.74s vs
    estimated new wall 1.02s (median 52.48s saved per turn).
  - stream replay: 48/48 triggered `early_stop_at_json` and
    `template_echo_at_json`, closed the response, and read a median of 8.5 of
    461 SSE lines.

## 22. Previous-attempt failure / no-output analysis (Dec 2026)

- `tools/analyze_run_records.py` scans saved result JSONs and agent logs;
  output `buildchain/run_failure_analysis.json`.
- Saved e2e result files: 9 `success_verified`, 34 `failed`, 4
  `success_unverified` (historical/debug variants included).
- Failure points: 16 unresolved phases, 10 final oracle failures, 9 final
  hidden-gate failures, 8 final visible-gate failures, 8 phase-gate failures.
- Rejection categories across result calls: `find0` 292, `missing_symbol` 66,
  `bad_path` 29, `noop` 14, `syntax` 11, `duplicate_def` 11, `template_echo` 9,
  `other` 9.
- Agent-log model turns: 938 total; 236 capped (`predicted_n >= 2400`);
  907 had a JSON first object; 535 had trailing text after it; 141 were
  template-only; 31 had no JSON first object; 0 empty content; 1 tool-request
  only. Phase repair: 152 calls, 59 capped, 9 template rejections; 25 capped
  phase-repair calls produced no applied edit (5 other calls likewise).

## 23. Replayable run journal and verification tool (Dec 2026)

- Added `tools/run_journal.py`: records `run_start` with a SHA-256 manifest of
  every non-control workspace file (tree hash), optional baseline snapshot
  (verified against the manifest), `model_state` entries from
  `agent_log.log_model` (full content/reasoning + hashes + workspace tree
  hash), `action` entries for every workspace mutation with per-file
  `before_sha256`, `after_sha256`, exact `after_content` (newline-preserving),
  unified diff, and post-action state tree hash, and `run_end` with final
  manifest/tree hash.
- Hooks wired into `longscope_task._run_attempt` (configure/start/finish),
  `apply_edits` (all diff/whole_file/find/structured paths), deterministic
  fixers (`fix_undefined_default_constants`, `fix_missing_local_imports`,
  `fix_missing_module_exports`, `fix_decorator_imports_static`; self-method
  schema-prefix and missing-method stubs go through `apply_edits` with
  `actor="deterministic"`), agent-test discards, integrity restores,
  reference overlays, and final-repair rollback.
- Added `tools/replay_journal.py`: verifies baseline snapshot hashes, applies
  recorded actions in order checking before/after hashes and per-action state
  hashes, verifies final manifest/tree hash, and supports `--stop-before` /
  `--stop-after` plus `--apply-edits FILE` to test alternate outcomes on the
  reconstructed workspace.
- Tests: `test_run_journal_records_and_replays_verified_hashes` covers
  baseline verification, model-state recording, full replay/hash verification,
  tampered-baseline rejection, and stop-before + alternate edit replay.
- Full suite after journal/analysis changes: `1374 passed in 297.38s` via
  `buildchain/gui-venv/Scripts/python.exe -m pytest -q tools/test_*.py`.
- `buildchain/slot_cache` clean; no harness GPU jobs running.

## 24. Safe kernel carryover, deterministic-fixer logging/enablement, fresh batch (Dec 2026)

- Carried the safe kernel settings into `buildchain/ls_e2e_bench.py` and
  `tools/_ls3_e2e_bench.py`: `HARNESS_CTK=q8_0`, `HARNESS_CTV=q5_1`,
  `GGML_KVC_ATTN=1`, `HARNESS_DRAFT_N=6`, `HARNESS_REQUEST_QUEUE=1`,
  `HARNESS_BLOCK_TABLE=0`; `GGML_KVC_ATTN` included in wrapper provenance.
  `tools/test_task_runner_extra.py` asserts the new env.
- Deterministic fixers remain opt-in by default, but every deterministic edit
  is now journaled with `actor="deterministic"`:
  - `apply_edits(..., actor=..., reason=...)` propagates actor/reason to
    `_journal_change` and logs deterministic titles/data in the agent log.
  - `fix_missing_self_methods` schema-prefix insertion passes
    `actor="deterministic", reason="fix_missing_self_methods:schema_prefix"`.
  - `insert_missing_method_stub` passes `actor="deterministic",
    reason="insert_missing_method_stub"`.
  - Added `test_deterministic_fixer_edits_are_journaled_as_deterministic`.
- `HARNESS_DETERMINISTIC_FIXERS=1` enabled in both e2e wrappers (user approved
  after audit logging was verified); provenance records the flag.
- Fresh e2e batch (ls1/ls2/ls3 started before carryover; unseen-* used new env):
  - ls1: `success_verified` 574.9s (old env).
  - ls2: `success_verified` 498.2s (old env).
  - ls3: `failed` 566.6s (old env); phase-1 continuation rewrote
    `pipeline.py` and dropped `def run_research`; final repair edited `cache.py`.
  - unseen-tags: `success_unverified` 115.2s (new env; was 231.7s).
  - unseen-export: `success_unverified` 126.7s (new env; was 374.8s).
  - unseen-ledger-tag-retag: `failed` 119.7s (new env); phase 1 unresolved
    after repair budget.
  - unseen-ledger-budget-rollover: `success_unverified` 234.3s (new env).
  - Journals replay-verified for all fresh runs (actions/model states/final
    tree hash matched).
- Targeted tests after deterministic logging changes:
  `test_hardening_contracts.py -k "deterministic or journal or fixers"`
  (3 passed), `test_task_runner_extra.py -k ls3_e2e_bench` (1 passed),
  `test_harness_core_extra.py -k missing_self_helper` (1 passed),
  `test_harness_repairs.py -k missing_method_stub` (1 passed).

## 25. VRAM / unified-KV / checkpoint headroom probe (Dec 2026)

- Probe: `buildchain/vram_kv_headroom_probe.py` (gpuq job `job-fac6d922`,
  output `buildchain/vram_kv_headroom_probe/result.json`, 381.5s). Config:
  `HARNESS_CTX=131072`, `HARNESS_NP=10`, unified KV, `HARNESS_CTK=q8_0`,
  `HARNESS_CTV=q5_1`, `GGML_KVC_ATTN=1`, MTP draft 6, request queue on,
  `HARNESS_SERVER_ARGS="-lv 4"` for checkpoint trace. Prompt ~21.3k tokens
  (built from harness source, representative of fresh ls1/ls2/ls3 calls).
- **VRAM** (Windows GPU counters; adapter dedicated / process dedicated):
  - idle after server start: 15,685.8 MB adapter (15,557.7 MB process).
  - after first prefill: 16,104.8 MB adapter (15,976.7 MB process), +419 MB
    one-time compute/graph allocation.
  - stayed flat through sequential 3 slots and concurrent 2/3/4 slots:
    16,105.9 MB (2), 16,105.9 MB (3), 16,106.9 MB (4). Unified-KV slots do
    not add dedicated VRAM; the 16 GB card is already ~full after startup, so
    there is no VRAM headroom to increase KV pool/context size.
  - adapter *shared* (system RAM) grew with concurrency: 2,000.8 MB idle ->
    3,215 MB after first prefill -> 3,744.6 MB (2) -> 3,745 MB (3) ->
    4,274.1 MB (4 concurrent); ~0.5 GB extra shared memory per slot at 3-4.
- **Unified KV fullness** (`/contexts` `kv_used_cells` / `kv_capacity_cells`;
  capacity 131,072 cells; one cell per token):
  - 1 resident slot (21,303 tokens): 21,303 cells = **16.25%**.
  - 2 slots: 42,606 = **32.51%**; 3 slots: 63,909 = **48.76%**.
  - 4 concurrent slots (21,297 prompt tokens each): 85,216 = **65.01%**.
  - Extrapolation for 21.3k prompts: 5 slots ~81%, 6 slots ~97.5%, 7+ exceeds
    capacity; for 25-30k prompts 4 slots ~76-92%, 5+ overflows. The existing
    LRU high-water 0.80 / low-water 0.65 eviction is the safety valve.
  - Slot `erase` clears slot prompt state immediately but `/contexts`
    `kv_used_cells` is updated lazily on the next request (after-erase snapshots
    still showed the old count until the next request ran).
  - Fork sharing: `slot_fork` slot 0 -> slot 3 at 21,303 tokens took 0.024s and
    added **0 cells**; a divergent-tail request on the fork had `prompt_n=21297`,
    `cache_n=21036`, processed only 260 tokens in 0.83s and grew KV by only
    **267 cells** (63,909 -> 64,176). Fork-based prefetch/parallel repair costs
    almost no KV compared with a full duplicate prompt (~21.3k cells each).
- **Concurrency timing** (prefill-dominated 21.3k prompts, 8 decode tokens):
  - sequential prefill: 51.2s cold first request, then 20.9s and 24.9s.
  - concurrent 2: wall 37.5s (aggregate ~1,144 tok/s; broker batched 2).
  - concurrent 3: wall 64.7s (aggregate ~988 tok/s; broker batched 3).
  - concurrent 4: wall 93.8s (aggregate ~908 tok/s; broker batched 4).
  - RequestBroker coalesced as expected (`max_batch_observed` 2/3/4), but
    prefill wall does not improve much with concurrency; benefit is overlapping
    prefetch with CPU gates and batching decode-heavy repair turns.
- **`--ctx-checkpoints` storage and cost** (confirmed in
  `buildchain/llama.cpp-kvc/common/common.h` / `common.cpp` /
  `tools/server/server-context.cpp`):
  - `common_prompt_checkpoint` holds `data_tgt`, `data_dft`, `data_spec` as
    host `std::vector<uint8_t>` heap buffers (`common_state_data`), filled via
    `llama_state_seq_get_data_ext` (copies target/draft state from the
    context into host memory). **Live checkpoints are in host RAM, not VRAM.**
  - `save_slot_checkpoints` appends them to the slot `.bin` file on disk
    (`buildchain/slot_cache`) with magic `SCKP`; `load_slot_checkpoints` reads
    them back into host RAM. **Disk only when a slot is saved; not VRAM.**
  - Each checkpoint measured **74.88 MiB**; default `--ctx-checkpoints 32`
    per slot and `--checkpoint-min-step 8192`. Creation triggers on user-message
    starts, periodic 8192 spacing, fork points, and `near_prompt_end`
    (`prompt_n < processed + n_ubatch`), so a single ~21k prompt creates ~4-8
    checkpoints (299-599 MiB/slot) and repeated requests can fill up to the
    32-checkpoint cap (~2.34 GiB/slot). In the 4-slot concurrent run, slots held
    32 live checkpoints total (~2.4 GiB host RAM), which dropped immediately
    after slot erase; process private bytes reached 18.6 GB vs 13.2 GB idle.
  - Slot save of slot 0 (4 checkpoints): 704,893,908 bytes on disk, with
    `appended 4 context checkpoint(s) (299.523 MiB)` (base state ~373 MiB +
    checkpoint appendix ~300 MiB).
  - Tradeoff: `--ctx-checkpoints 0` would save host RAM (not VRAM) and disk
    slot size, but checkpoints are what make partial fork/prefix rollback cheap
    (the fork tail reused 21,036 cached tokens and 267 cells instead of
    re-prefilling 21k tokens). Safer middle ground if RAM pressure appears:
    lower `--ctx-checkpoints` (e.g. 4-8) rather than 0, or bound concurrent
    slots; monitor `private_mb` and `kv_used_cells/kv_capacity_cells`.
- **Conclusion for prefetch/parallel repair:** VRAM is not the blocker (unified
  KV pool is fixed and already ~full at startup), but host RAM and KV cells are:
  forked prefetch/candidates are nearly free (~0.2% KV per tail, but each live
  slot can still hold 4-8 checkpoints = 300-600 MiB RAM); full duplicate
  candidates cost ~16% KV each (4 concurrent = 65%). With 31.1 GB system RAM
  and ~13-19 GB private server usage, enabling prefetch + parallel repair
  should be done with bounded checkpoints (or slot LRU) and monitoring; still
  port prefetch/parallel-repair prompts to the native template path first.

## 26. Checkpoints kept, prefetch/parallel repair enabled, tag-retag failure analysis (Dec 2026)

- **Checkpoints stay on:** no `--ctx-checkpoints 0` added; default per-slot
  checkpoints remain enabled so partial fork/prefix rollback keeps working.
- **Prefetch + parallel repair enabled** in both e2e wrappers:
  - `buildchain/ls_e2e_bench.py`: `HARNESS_PARALLEL_REPAIR="1"`,
    `HARNESS_REPAIR_PREFETCH="fork"`.
  - `tools/_ls3_e2e_bench.py`: same explicit settings (previously absent and
    relying on defaults).
  - `tools/test_task_runner_extra.py` asserts both values.
  - Targeted tests: `test_task_runner_extra.py -k ls3_e2e_bench` 1 passed;
    `test_harness_repairs.py -k "prefetch or parallel"` 5 passed;
    `test_hardening_contracts.py -k "deterministic or journal or fixers or wrapper"`
    4 passed; `test_probe_scripts.py -k ls3_e2e_bench` 3 passed.
  - Note: prefetch and parallel repair use the raw `_post` repair prompt path
    (they match each other); the native-template path remains the fallback when
    no parallel slot is available. Porting both to native template is still a
    future improvement.
- **`unseen-ledger-tag-retag` failure analysis** (fresh run 119.7s, phase 1
  unresolved, 4 repair attempts, 0 rejects):
  1. **Planner ignored task phases:** `task.json` defines phase 1 = add
     `TransactionService.rename_tag` in `ledger/transactions.py`, phase 2 = CLI.
     `PLAN_PHASES_SYS` required 3+ phases and did not receive `task["phases"]`,
     so the planner invented phase 1 = "Inspect tag normalisation rules"
     (files still included `ledger/transactions.py`).
  2. **Preflight required phase-2 work in phase 1:** `ast_contract_preflight`
     builds `required_symbol_inventory(ws, task, ph)` from the task spec and
     flags missing `TransactionService.rename_tag` during the inspection phase,
     forcing repair in phase 1. The model then spent the whole phase
     implementing `rename_tag` instead of inspecting.
  3. **Inspection turns produced `unknowns` instead of edits/reads:** phase 1
     survey and two edit/continue turns returned `{"unknowns":[...]}` (no
     `read`/`grep` tool call and no edits), wasting ~18s and leaving the
     workspace unchanged.
  4. **Repair loop fixed one trivial error per attempt:** attempt 1 added
     `rename_tag` using `normalize_tag` without importing it (`NameError`);
     attempt 2 added the `normalize_tag` import but not `import json`
     (`NameError`); attempt 3 added `import json`; attempt 4 still had the real
     bug: `normalize_tags()` returns `tuple[str, ...]` but the method used
     `tags - {old_norm}` (`TypeError: unsupported operand type(s) for -:
     'tuple' and 'set'`). Attempt 4 rewrote the method but preserved the same
     tuple/set bug and misdiagnosed it, exhausting the 4-attempt budget.
  5. **Deterministic import fixers did not run after repair-gate failures:**
     `fix_missing_local_imports` runs after the initial phase gate/oracle only,
     not inside the repair loop after `gate(ws)`; `normalize_tag` (sibling
     module) and `json` (stdlib) each cost a full repair attempt. Also
     `fix_missing_local_imports` only handles sibling modules, not stdlib
     imports.
  6. **No parallel repair/prefetch in that run** (`HARNESS_PARALLEL_REPAIR=0`,
     `HARNESS_REPAIR_PREFETCH=0`), so there was no alternative candidate.
- **Suggested solutions (in rough priority):**
  1. **Respect task phases in planning/preflight:** include `task["phases"]` in
     the planner prompt (or use them as authoritative when present, splitting
     into >=3 phases only as needed), or scope required-symbol preflight to the
     task phase that owns each symbol/file instead of enforcing task-wide
     symbols in every phase touching the file.
  2. **Run deterministic import fixers after every repair gate failure** (same
     call site as the initial gate) and extend the fixer to add stdlib imports
     for `NameError` names that resolve to a stdlib module (e.g. `json`), logged
     as `actor="deterministic"`.
  3. **Add static undefined-name detection to preflight** (AST scope check for
     referenced names not defined/imported in the file) so missing imports are
     caught before a repair round; the import fixer can then resolve them
     immediately.
  4. **Make inspection phases real read/tool phases:** after a survey returns
     `unknowns`, explicitly ask for `{"read":[...]}` / `{"grep":...}` tool calls
     (or inline the relevant source) instead of asking for edits; do not let a
     second edit prompt return `unknowns` again. Consider rejecting
     `{"unknowns":...}` on the edit/continue turns and re-prompting once.
  5. **Improve TypeError repair hints:** include the callee return type from
     source when a failing line mixes tuple/set operations (e.g.
     `normalize_tags(...) -> tuple[str, ...]`), or add a compact hint "convert
     with `set(tags)` or build a list" so the model doesn't repeat the same
     expression; also detect unchanged-failure attempts and stop/redirect
     earlier.
  6. **Encourage existing repository/service APIs in repair hints:** reference
     `self.transactions.list()` / `update()` and `normalize_tags([...])` as the
     preferred path over raw SQL + `json`, reducing missing-import and type
     mistakes.
  7. **Let the newly enabled parallel repair help:** an `alt` minimal candidate
     may avoid the tuple/set bug; verify with a fresh tag-retag run when the GPU
     queue is free. Also consider raising `HARNESS_REPAIR_ATTEMPTS` slightly
     only for phase-1 implementation phases, or reserving one attempt for
     import/type cleanup.
- **Full suite:** `1374 passed, 1 failed in 313.15s`; the only failure is
  `test_probe_script_inventory_covers_all_expected` because a new
  `tools/_quant_harness_bench.py` (created during the run, not part of this
  work) is not yet listed in `EXPECTED_PROBES`. All other tests passed.

## 27. Deterministic imports/preflight, planner/designer tools, error-origin turn, API hints (Dec 2026)

- **Deterministic import fixers after repair gates (item 2):**
  - `apply_gate_deterministic_fixes()` now runs `fix_missing_local_imports` +
    `fix_missing_module_exports` after the initial phase gate and after every
    repair-attempt gate failure, rerunning the gate when files changed.
  - `fix_missing_local_imports` now handles preflight `undefined name(s)` text
    as well as runtime `NameError`; it imports a sibling symbol from its single
    defining module or adds `import <module>` when the name is a stdlib module
    (`sys.stdlib_module_names`, e.g. `json`). All writes journal with
    `actor="deterministic"`.
  - `apply_preflight_import_fixes()` runs the same fixer on preflight errors
    before repair rounds.
- **Static undefined-name preflight (item 3):**
  - `_undefined_runtime_names()` uses `symtable` + module-binding collection
    (handles control-flow bindings, imports, builtins, skips `from x import *`)
    and `ast_contract_preflight` reports
    `rel: undefined name(s) ... referenced at runtime (would raise NameError)`.
  - Tested on repo files (no false positives; compiler-generated
    `__conditional_annotations__` excluded).
- **Read/grep tool requests for planners/designers + executor inspection (item 4):**
  - Added `chat_messages_with_tools()` with tool loop (`read`, `grep`, `docs`,
    `find_symbol`, `read_range`) and raw multi-turn `chat_raw_transcript()`;
    `planner_call()` and the design `chat_for_design` wrapper now route through
    it for planner/designer roles, with tool hints added to `PLAN_PHASES_SYS`,
    `PLAN_SYS`, and all design prompts (`DESIGN_TOOL_HINT`).
  - Executor: after SURVEY unknowns, `inline_unknowns_context()` appends source
    files/symbols named by the unknowns to the phase base; edit/continue
    prompts explicitly forbid returning `unknowns` again; a second `unknowns`
    reply on edit/continue is rejected, logged, and re-prompted once.
- **Error-origin agent turn (item 5 expansion):**
  - Added `ERROR_ORIGIN_SYS` + `explain_error_origin()`: a bounded diagnostic
    turn (with read/grep tools, custom final instruction) runs before repair on
    distinct runtime exception signatures (`TypeError`, `NameError`,
    `AttributeError`, `KeyError`, `IndexError`, `ValueError`,
    `ZeroDivisionError`, `ImportError`, `ModuleNotFoundError`, `SyntaxError`,
    `IndentationError`), capped by `HARNESS_ERROR_ORIGIN_MAX` (default 2/phase).
    It returns `{error_type, origin, cause, operand_types, minimal_fix}` and the
    result is appended to the repair hint (`ERROR ORIGIN EXPLANATION`), recorded
    in `error_origins`, and emitted as `error_origin`. Enabled in both wrappers
    via `HARNESS_ERROR_ORIGIN_TURN=1` (default off in code so existing unit
    scripts stay stable).
- **Existing API hints (item 6 attempt):**
  - `existing_api_hints()` AST-scans phase files + sibling modules and injects
    a compact `EXISTING API (...)` block listing classes/methods/helpers into
    act/continue/repair prompts and the prefetch-stable repair prefix; system
    prompts instruct reuse of existing service/repository/helper methods over
    raw SQL or duplicated logic.
- **Tests updated/added:**
  - `test_hardening_contracts.py`: undefined runtime names preflight, sibling+
    stdlib import fixer, repair-gate deterministic fixer + deterministic journal
    actor, API hints + repair prefix, error-origin helper.
  - `test_harness_core_extra.py`: planner/designer `chat_messages_with_tools`,
    survey-unknowns source inlining, unknowns-only detection, raw transcript.
  - `test_harness_repairs.py`: repair-gate import fixer integration, unknowns
    rejection/re-prompt integration, error-origin turn integration, planner
    read-tool request integration.
  - `test_task_runner_extra.py`: wrapper assertions for
    `HARNESS_ERROR_ORIGIN_TURN=1`, `HARNESS_PARALLEL_REPAIR=1`,
    `HARNESS_REPAIR_PREFETCH=fork`.
  - `test_probe_scripts.py`: added `_quant_harness_bench.py` and
    `_quant_param_sweep.py` to inventory so the full suite inventory check covers
    the new probe scripts.
  - `tools/gui_config.py`: exposed `HARNESS_ERROR_ORIGIN_TURN` and
    `HARNESS_ERROR_ORIGIN_MAX` as GUI fields (fixes
    `test_gui.py::test_every_harness_env_flag_is_exposed`);
    `test_design_oracle_gui_extra.py` defaults test covers them too.
  - Targeted suites: `498 passed in 44.63s` (hardening, harness core/repairs,
    design, model failure twoagent/design, task runner extra); probe inventory
    + compile checks `59 passed`; GUI flag tests passed.
- Full suite after all changes: **1388 passed in 315.78s** via
  `buildchain/gui-venv/Scripts/python.exe -m pytest -q` over all
  `tools/test_*.py` (previous run: 1385 passed, 2 failed only on the newly added
  GUI flags and newly appeared `_quant_param_sweep.py`; both fixed above).

## 28. Lost-symbol/type checks, planner phase alignment, compile diagnostics, final repair, capability probe (Dec 2026)

- **Lost-symbol regression detection (edited files):**
  - Added `_parse_defined_symbols`, `_public_lost_symbols`, and
    `lost_symbols_against_baseline`; `ast_contract_preflight(..., before_sources=...)`
    reports `rel: lost existing symbol(s) ...; restore them`.
  - `execute_phase` passes `before_edit_src` to initial/repair/self-review/
    parallel-candidate preflight calls. Verified on the saved ls3 workspace:
    `lost_symbols_against_baseline` reports
    `whack26/research/pipeline.py: ['run_research']`.
  - Final repair also detects lost symbols and guards `_apply_final` by
    restoring/rejecting edits that drop public symbols.
- **Static type enforcement (attempt):**
  - `mypy`, `pyright`, and `jedi` are not installed in either Python env.
  - Added a lightweight annotated-container checker `_static_type_errors`
    (reads local/sibling return annotations and simple assignments) and wired
    it into preflight. On the saved v1 tag-retag workspace it reports:
    `ledger/transactions.py: static type error line 164/166: unsupported operand
    type(s) for -: 'tuple' and 'set'`.
- **Planner alignment with hardcoded task phases (item 3):**
  - Added `task_phases_text(task)` and included it in the plan prompt; updated
    `PLAN_PHASES_SYS` to preserve task implementation order/file ownership and
    avoid inserting a pure-inspection phase before implementation.
- **Compile-time diagnostics + stalled assertions (items 4/5):**
  - Extended `runtime_error_signature` with `_COMPILE_ERROR_RE` for syntax /
    compile-time / rejected-edit messages (`syntax: unexpected indent`,
    `SyntaxError`, `compile failed`, etc.).
  - Error-origin diagnostic turn now also runs for compile-time errors when no
    deterministic fix exists, and for repeated identical assertion stalls
    (`stalled:<fail_sig>`), capped by `HARNESS_ERROR_ORIGIN_MAX`.
- **Final repair turns (item 7):**
  - `longscope_task` final-repair hint now includes safe visible/repository gate
    failure tails + failing test source (`visible_gate_failure_text`) and
    baseline lost-symbol regressions, so the failing file path is prioritized in
    `live_files_for_phase`.
  - `repair_once` applies deterministic gate fixes after its gate and reruns the
    gate; `_apply_final` rejects/restores edits that drop public symbols.
- **Model capability probe with minimal context (item 6):**
  - Probe: `buildchain/minimal_context_probe.py` (gpuq job `job-c8d8d21e`,
    result `buildchain/minimal_context_probe/result.json`), two scenarios × two
    context sizes (minimal function+test+failure vs + helper definitions).
  - A) tuple-set TypeError (v1 failure): **both arms succeeded**; minimal:
    prompt_n=688, predicted_n=107, 9.5s; with helpers: prompt_n=950,
    predicted_n=39, 1.71s. It fixed `tags` via `set(tags)`.
  - B) semantic old-tag-not-removed AssertionError (v2 failure): **both arms
    failed**; model made an unrelated edit removing the `candidates` fallback;
    minimal prompt_n=649/predicted_n=55/1.45s, helpers 911/55/1.41s. This shows
    the model can solve the type error from tiny context but not the semantic
    logic bug even with helper definitions.
- **Item 8 resource core issue (expanded analysis):**
  - Probe evidence (`buildchain/vram_kv_headroom_probe/result.json`): GPU is
    ~16.1 GB dedicated of ~16.28 GB usable after prefill (~175 MB free); unified
    KV fixed at 131,072 cells (21.3k prompt = 16.25%; 4 concurrent = 65%;
    5 ~81%, 6 ~97.5%; 25-30k prompts overflow at 5+). Extra slots add no
    dedicated VRAM but add shared GPU/system memory (~0.5 GB/slot at 3-4) and
    host RAM checkpoints: 74.88 MiB each, 4-8 per long slot (300-600 MiB),
    max 32/slot (~2.34 GiB/slot). 4-slot concurrent run reached 18.59 GB process
    private vs 13.24 GB idle on a 31.1 GB system; forked slots share KV (0
    cells at fork, +267 cells for a tail) so concurrency cost is primarily host
    RAM/checkpoint pressure and KV-cell budget, not extra dedicated VRAM.
- **Tests added/updated:** lost-symbol preflight, static type errors, compile
  error signatures, planner task-phase prompt, stalled assertion diagnostics,
  repair-once lost-symbol guard + deterministic gate fix, final repair visible
  hint + baseline lost symbols; targeted suites passed.
- Full suite after these changes: **1396 passed in 312.52s** via
  `buildchain/gui-venv/Scripts/python.exe -m pytest -q` over all
  `tools/test_*.py`.

## 29. Deeper capability probe, bundled mypy/typed enforcement, fork sharing + early KV eviction (Dec 2026)

- **Item 6 deeper probe (`buildchain/minimal_context_probe2.py`, job
  `job-98339f2c`, result `buildchain/minimal_context_probe/result2.json`):**
  - Semantic tag-retag bug, `diagnostic_then_fix` arm: first asked the model to
    diagnose the failing assertion with the minimal context; it correctly
    identified that `normalize_tags(tx.tags + (new_norm,))` appends the new tag
    without removing `old_norm`. Feeding that diagnosis into the fix prompt
    succeeded (`prompt_n=816`, `predicted_n=58`, pytest pass) with the edit
    filtering `old_norm` before adding `new_norm`.
  - Same scenario `full_file` one-shot arm (`ledger/transactions.py` full source
    + test, prompt_n=1994) still failed (edited the unrelated `candidates`
    fallback). So the model can solve the semantic bug when first explaining
    the assertion mismatch, but not in a one-shot with the full file.
- **Bundled mypy + faster online checker:**
  - Installed mypy 2.5.0 into `buildchain/typecheck_libs` (repo-local, invoked
    via `PYTHONPATH`), keeping the built-in fast AST checker as default.
  - `HARNESS_TYPECHECK=fast|mypy|off` (default `fast`, wrappers set `mypy`):
    `_mypy_type_errors()` runs mypy on edited files with `--follow-imports=silent`
    using a per-workspace cache directory, and reports only errors on changed
    lines (using `before_sources` diff) with result caching. Verified on the
    saved v1 tag-retag workspace: mypy reports only line 164/166 `__rsub__`
    tuple-vs-set operator errors, filtering out pre-existing line 79 `arg-type`
    noise. Mypy scan of `longscope_twoagent.py`, `longscope_task.py`,
    `design.py` took 1.23s and found 178 existing errors / 49+9+5 untyped defs
    (full retro-typing is a separate large pass).
- **Typed output enforcement:**
  - `HARNESS_REQUIRE_TYPED=1` (wrappers enable it): new or signature-changed
    defs missing parameter/return annotations are rejected in preflight
    (`untyped new/changed function ...; add parameter and return annotations`).
    Legacy untyped functions in touched files are only flagged when their
    signature changes, avoiding retroactive failures; tests cover both.
  - `HARNESS_TYPECHECK` and `HARNESS_REQUIRE_TYPED` exposed in GUI config;
    also exposed newly added `HARNESS_MODEL_POLICY` / `HARNESS_POLICY_*` flags.
- **Fork sharing + earlier evictions (resource/pure-VRAM strategy):**
  - Parallel-repair alt candidate now attempts `slot_fork(alt_slot, exec_slot)`
    before generation (falling back to erase/full prefill), sharing worker
    prefix cells instead of duplicating almost the full KV footprint.
  - `lru_evict_idle_slots` gained `reserve_tokens`; `kv_evict_for_reserve()`
    proactively evicts LRU idle slots when `used + reserve` nears high-water.
    Called at phase start, before prefetch fork, and before parallel alt
    allocation (with pinned active/worker slots); emits `kv_evict` events and
    logs. Wrappers set earlier eviction thresholds `HARNESS_LRU_HIGH_WATER=0.70`,
    `HARNESS_LRU_LOW_WATER=0.55` (defaults remain 0.80/0.65).
  - Tests added: mypy/typed preflight, LRU reserve threshold, `kv_evict_for_reserve`,
    GUI flag exposure, wrapper env assertions.
  - GUI flag-search test updated to compute the expected `"ctx"` match count
    dynamically from `gc.FIELDS` (was hardcoded to 2; now 4 with the
    `HARNESS_POLICY_*_CTX` fields).
- Full suite rerun after these changes: **1404 passed in 325.61s** via
  `buildchain/gui-venv/Scripts/python.exe -m pytest -q` over all
  `tools/test_*.py`.

## 30. Fork-only prefetch/parallel candidates + checkpoint disk spill (Dec 2026)

- **Fork-only prefetch/parallel candidates:**
  - `prefetch_mode()` now returns `off`, `fork` or `next_phase`; legacy
    `full`/`prefix`/`legacy` map to `fork`. GUI choices are
    `["fork", "0", "next_phase"]`.
  - Prefetch and `next_phase` only start a `PrefetchJob` when `slot_fork`
    succeeds. On fork failure the leased slot is erased and released; no
    full-prefix duplicate prefill is started (`prefetch_fork_skipped` metric).
  - Parallel-repair alt candidate is fork-only for a real runtime
    (`exec_proc` present): if `slot_fork` fails, the alt candidate is skipped
    (normal candidate still runs) instead of falling back to a full duplicate
    prefill. `HARNESS_REPAIR_PREFETCH_FORK=0` skips these candidates.
  - Tests updated/added: `test_prefetch_mode_and_new_env_flags`,
    `test_env_config_helpers_edge_values`, GUI config choice test, and
    `test_run_prefetch_fork_failure_skips_candidate_without_full_prefill`.
- **Checkpoint disk spill (llama.cpp-kvc fork):**
  - `common_prompt_checkpoint` can now move `data_tgt`/`data_dft` to a
    temporary spill file and reload them on demand; `data_spec` stays in RAM.
    Spill files are refcounted/RAII and deleted when the checkpoint is
    destroyed, cleared, or its slot erased. Logical `size()` still counts the
    spilled bytes so prompt-cache accounting is unchanged.
  - `server_context_impl` keeps a global LRU registry of checkpoint weak
    pointers and enforces `LLAMA_CTX_CHECKPOINT_RAM_MAX` (default **8**;
    `0` disables spilling). On creation/load/fork/restore/erase it keeps the
    most recently used checkpoints resident and spills the least-recently-used
    older ones to `LLAMA_CTX_CHECKPOINT_SPILL_DIR` (default system temp dir).
  - Spilled checkpoints are promoted back to RAM on partial fork / prompt
    reuse; `save_slot_checkpoints` loads a spilled checkpoint one at a time
    while writing the slot file and then evicts it again.
  - `/contexts` `context_pool` now reports `checkpoint_ram_max`,
    `checkpoint_ram_resident`, `checkpoint_spilled`.
  - Both e2e wrappers set `LLAMA_CTX_CHECKPOINT_RAM_MAX=8`; tests assert it.
- **Probe (`buildchain/checkpoint_spill_probe.py`, jobs `job-d1b1b9c7` and
  rerun `job-3e109a1c`, output `buildchain/checkpoint_spill_probe/result.json`):**
  - Config: `--ctx-checkpoints 24 --checkpoint-min-step 1024`, 21,282-token
    prompt, `HARNESS_NP=4`, unified KV.
  - `cap=0` (spill disabled): 24 resident checkpoints, 0 spilled, 0 temp files,
    server private RAM **16,658.5 MB** after prefill (prefill 22.5s).
  - `cap=8`: 8 resident, 16 spilled, **16 temp files = 1,197.6 MiB** on disk,
    server private RAM **15,460.2 MB** after prefill (prefill 25.3s) ->
    **~1,198 MB saved** (~16 x 75 MiB), matching the expected checkpoint size.
  - Partial fork after spilling: `slot_fork(slot 1 <- slot 0, n_tokens=8192)`
    succeeded in 0.221s; divergent tail on slot 1 reused `cache_n=8192`
    (`prompt_n=1670`, wall 2.973s), confirming a spilled checkpoint reloaded
    and worked for fork.
  - Slot save with spilled checkpoints: succeeded (5.335s, 2,274,995,708-byte
    file including checkpoints; deleted afterwards).
  - Erasing slots 0 and 1 removed all 16 temp spill files (`files_after_erase
    = []`) and refreshed `/contexts` stats to `checkpoint_ram_resident=0`,
    `checkpoint_spilled=0`; `checkpoint_enforce_ram()` now runs after
    `SERVER_TASK_TYPE_SLOT_ERASE`.
- Targeted suites after changes: **337 passed in 44.42s**; new fork-failure test
  passes. Full suite rerun after these changes: **1408 passed in 328.38s** via
  `buildchain/gui-venv/Scripts/python.exe -m pytest -q` over all
  `tools/test_*.py`.

## 31. VRAM savings to keep MTP on without heavy shared-memory spill (Dec 2026)

- Probe: `buildchain/vram_mtp_fit_probe.py` (jobs `job-59b6d4bf` and
  `job-68d98167`, outputs `buildchain/vram_mtp_fit_probe/result.json` and
  `result2.json`). 13,419-token prompt, 32-token decode, MTP draft 6, NP=4
  unless noted, `--ctx-checkpoints 0`.
- Allocation sizes from the logs:
  - `h_nextn` device buffer = `n_embd_out * (n_batch + n_seq_max) * 4`:
    **512.12 MiB** at `-b 16384`, **128.12 MiB** at `-b 4096` (saves 384 MiB).
  - Draft KV cache with default f16: 340 + 256 + 64 = **660 MiB**; with
    `--spec-draft-type-k q8_0 --spec-draft-type-v q5_1`: 340 + 116 + 34 =
    **490 MiB** (saves 170 MiB).
  - `--spec-draft-n-ubatch 64`: draft compute buffer **420.92 -> 351.04 MiB**
    (saves ~70 MiB at NP=4).
  - `-np 10` vs `-np 4`: RS buffer **748.48 vs 299.39 MiB** (saves 449 MiB);
    target/draft compute reservations 1012/1011 vs 430/421 MiB; measured
    after-load dedicated **16,033.7 vs 15,070.5 MB** (NP=10 vs NP=4 baseline).
  - `-c 65536` vs `131072`: target KV 1160 -> 580 MiB, target compute
    430 -> 232 MiB, draft KV 330 -> 160 MiB, draft compute 421 -> 224 MiB
    (~1.3 GiB total).
- Measured arms (adapter dedicated / shared MB after request; prefill tok/s):
  - A baseline 131k/b16384/NP4: 15,490.8 / **2,292.1**; 883.6 tok/s
  - B 65k/b16384/NP4: 14,183.1 / **2,108.3**; 890.6 tok/s
  - C 65k/b4096/draftq/ub64/NP4: 13,654.9 / **893.1**; 862.6 tok/s
  - D 131k/b4096/draftq/ub64/NP4: 14,852.7 / **1,027.3**; 875.4 tok/s
  - E 131k/b4096/draftq/ub64/NP10: 16,318.6 / **1,270.8**; 876.8 tok/s
  - F 131k/b4096/draftq/ub64/NP6: 15,365.7 / **1,190.8**; 862.4 tok/s
  - G 65k/b4096/draftq/ub64/NP10: 14,654.0 / **935.5**; 875.0 tok/s
- Takeaway: `-b 4096` + draft KV q8_0/q5_1 + draft ubatch 64 + NP 4-6
  eliminates most of the heavy shared-memory spill (from ~2.3-4.8 GB down to
  ~0.9-1.2 GB, near the host-mapped PLE/driver floor) with ~1% prefill impact;
  keeping 131k is feasible at NP<=6, while NP=10 needs 65k context to stay
  below the VRAM cap. Draft depth 6 -> 3 also shrinks `n_rs_seq`/RS buffer but
  costs MTP decode speed.

## 32. MTP target/draft compute-buffer sharing + RS spill/restore cost (Dec 2026)

- **Compute-buffer aliasing implementation (llama.cpp-kvc):**
  - `ggml_gallocr_set_shared()` / `ggml_backend_sched_set_shared_compute()`
    allow a graph allocator to adopt a donor's `vbuffer` when the donor chunk
    sizes cover the requested graph; `vbuffer` gained a refcount so donor and
    borrower can release independently.
  - `llama_context_params.ctx_compute_share` (set to `ctx_tgt` for MTP in
    `common_speculative_init_result`) makes the MTP draft context alias the
    target compute buffers (`LLAMA_MTP_SHARE_COMPUTE=0` disables). Safe because
    target/draft MTP graphs are serialized by the `h_nextn` written/read events.
  - Note: first build attempt did not activate sharing because Qwen4 leaves
    `ctx_other` null; added the dedicated `ctx_compute_share` field.
- **RS spill/restore latency** (`buildchain/rs_spill_time_probe.py`, job
  `job-a9d7bd16`, named-context parking with `LLAMA_CTX_SEQ_MAX=6`,
  `LLAMA_CTX_RS_ROWS=2`, NP=2, MTP off, 63 MiB RS state per seq):
  - Spill: 13.5-14.5 ms; restore: 8.9-9.4 ms per parked sequence row.
  - Cost is paid only when a parked/idle slot is reactivated; <0.1-0.5% of a
    typical harness turn. Parking per decode token would be prohibitive.
- **NP=7/8/10 share probe** (`buildchain/vram_mtp_share_probe.py`, jobs
  `job-ca028668`, `job-2b6af466`, `job-b935a096`, `job-8cd093cd`, ctx 131072,
  `-b 16384`, draft depth 6, draft KV q8_0/q5_1, draft ubatch 64, K8V5):
  - Without sharing (NP7): 16,006.4 MB dedicated / 1,905.9 MB shared;
    prefill 875.8 tok/s, decode 62.3 tok/s.
  - With sharing (NP7): 15,393.1 / 1,812.4; prefill 871.8, decode 62.9
    (total ~707 MB saved; compute buffer 709.51 MiB shared).
  - Without sharing (NP8): 16,269.2 / 1,972.7; prefill 874.7, decode 62.6.
  - With sharing (NP8): 15,572.9 / 1,873.1; prefill 868.9, decode 62.8
    (total ~796 MB saved; compute buffer 813.84 MiB shared).
  - With sharing (NP10): 15,922.1 / 1,818.8; prefill 873.2, decode 62.5
    (vs no-share effective ~16,282.3 / 2,462.1, prefill 864.2, decode 62.3;
    ~1,003 MB saved; compute buffer 1,012.53 MiB shared).
  - Content SHA-256 identical across all arms (5df56ca62e284961); sharing
    activates (`MTP context will share target compute buffers`) and draft
    compute buffer logs match target size.
  - Fixes needed: target scheduler/buffer reallocation at first prompt
    (sampler nodes increase max_nodes) previously left the old target vbuffer
    retained by the draft, pushing the new target buffer into shared memory and
    causing a 2x prefill slowdown at NP8/10. `sched_reserve()` now releases
    sharers before reserving and rebinds them afterwards; `vbuffer` refcount
    plus `buffer_shared` tracking allows safe release/re-adopt.
  - Takeaway: NP=7/8 with `-b 16384`, 131k, draft6 fit with ~0.5-0.7 GB
    dedicated headroom and no measurable speed loss from sharing; NP=10 fits
    tightly (15.92 GB dedicated) and still benefits ~1 GB from sharing.
  - Overlap caveat: sharing is safe because target/draft MTP graphs are
    serialized by h_nextn events; overlapping target of request A with draft of
    request B on separate streams would require separate compute buffers
    (~0.7-1.0 GiB extra) and per-request h_nextn/event plumbing. Benefit is
    limited to hiding draft graph time for concurrent requests; current broker
    batching already fills the target graph, and the VRAM cost conflicts with
    the memory-saving goal. Benchmarking overlap needs a pipelined scheduler
    prototype; memory-sharing benchmark is done above.

## 33. Expanded IQ2_XXS vs IQ2_XS single-stream + aggregate benchmark (Dec 2026)

- Script: `buildchain/quant_xs_96k_bench.py`; job `job-06f84937`; full result
  `buildchain/quant_xs_96k_bench/result.json`; incremental log
  `buildchain/quant_xs_96k_bench/progress.jsonl`. Budget 1,700s, actual
  **886.1s**; all four variants completed.
- Common config for every variant: **NP=10**, `-b 16384`, MTP on with draft
  depth 6, draft KV `q8_0`/`q5_1`, draft ubatch 64, unified K8V5 KV,
  `LLAMA_MTP_SHARE_COMPUTE=1`, `--ctx-checkpoints 0`, request broker on.
- Variants: `xxs_131k` (IQ2_XXS @ 131072), `xxs_96k` (IQ2_XXS @ 98304),
  `xs_96k` (IQ2_XS @ 98304), `xs_65k` (IQ2_XS @ 65536).
- Workloads: single-stream k=1 over code short/mid/long (128/256/512 gen),
  prose mid/long, retrieval, synthetic; aggregate k=3/6/8 over a shared
  base context forked into concurrent branches (code 256/512 gen, prose,
  retrieval, synthetic). Aggregate throughput is total predicted tokens over
  max decode wall (pure decode) and over full generation wall (including
  suffix prefill).

### Single-stream (k=1)

| Variant | Non-synthetic mean decode | Synthetic decode | Prefill mean (non-cold) | Mean non-syn acceptance |
|---|---:|---:|---:|---:|
| `xxs_131k` | 50.3 tok/s | 130.7 | 1,132 tok/s | 34.6% |
| `xxs_96k` | **64.7** | **136.4** | **1,466** | 34.6% |
| `xs_96k` | 44.7 | 126.5 | 1,406 | 31.9% |
| `xs_65k` | 57.5 | 128.9 | 1,416 | 31.9% |

- `xxs_96k` was the fastest single-stream variant in this run, including
  prefill; reducing context from 131k to 96k also cut per-request cost.
  `xs_96k` single-stream decode was lower than `xxs_96k` on every non-syn
  workload, and synthetic decode was slightly lower as well.
- Single-stream acceptance for code/prose was essentially identical between
  `xxs_131k` and `xxs_96k` (same model/trunk), and lower for `xs_*` on the
  same prompts (~24-36% vs ~25-46%); the single-stream synthetic prompt was
  ~90-92% for both quant levels.

### Aggregate (shared-prefix forks)

| Variant | Arm | k | Gen | Prime tokens | Mean/stream | Pure decode agg | Wall agg | Acceptance |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `xxs_131k` | code_k3_g256 | 3 | 256 | 5,578 | 79.5 | 235.6 | 218.6 | 94.9% |
| `xxs_131k` | code_k6_g256 | 6 | 256 | 5,578 | 59.5 | 348.1 | 337.8 | 94.7% |
| `xxs_131k` | code_k8_g256 | 8 | 256 | 5,578 | 44.6 | 256.5 | 250.8 | 81.4% |
| `xxs_131k` | code_k8_g512 | 8 | 512 | 5,578 | 47.8 | 266.6 | 263.6 | 82.9% |
| `xxs_131k` | prose_k8_g256 | 8 | 256 | 4,711 | 46.1 | 270.1 | 265.1 | 81.1% |
| `xxs_131k` | retrieval_k8_g256 | 8 | 256 | 11,794 | 52.6 | **407.3** | 391.3 | **95.3%** |
| `xxs_131k` | synthetic_k8_g256 | 8 | 256 | 3,552 | 48.7 | 287.0 | 280.5 | 84.5% |
| `xxs_96k` | code_k3_g256 | 3 | 256 | 5,578 | 82.5 | 238.5 | 233.5 | 94.3% |
| `xxs_96k` | code_k6_g256 | 6 | 256 | 5,578 | 60.6 | 355.3 | 344.7 | 94.7% |
| `xxs_96k` | code_k8_g256 | 8 | 256 | 5,578 | 49.6 | 288.8 | 281.7 | 81.4% |
| `xxs_96k` | code_k8_g512 | 8 | 512 | 5,578 | 48.7 | 359.7 | 354.4 | 90.0% |
| `xxs_96k` | prose_k8_g256 | 8 | 256 | 4,711 | 40.4 | 231.0 | 228.4 | 64.1% |
| `xxs_96k` | retrieval_k8_g256 | 8 | 256 | 11,794 | 53.6 | **410.2** | 393.9 | **95.0%** |
| `xxs_96k` | synthetic_k8_g256 | 8 | 256 | 3,552 | 53.2 | **298.3** | 291.4 | 83.1% |
| `xs_96k` | code_k3_g256 | 3 | 256 | 5,578 | 77.4 | 228.5 | 217.7 | 98.6% |
| `xs_96k` | code_k6_g256 | 6 | 256 | 5,578 | 58.6 | 342.3 | 324.2 | 97.5% |
| `xs_96k` | code_k8_g256 | 8 | 256 | 5,578 | 53.5 | **427.9** | 411.4 | **98.9%** |
| `xs_96k` | code_k8_g512 | 8 | 512 | 5,578 | 54.0 | **426.8** | 419.7 | 98.9% |
| `xs_96k` | prose_k8_g256 | 8 | 256 | 4,711 | 56.3 | **448.0** | 430.9 | 98.6% |
| `xs_96k` | retrieval_k8_g256 | 8 | 256 | 11,794 | 45.5 | 355.7 | 343.6 | 92.6% |
| `xs_96k` | synthetic_k8_g256 | 8 | 256 | 3,552 | 41.0 | 237.3 | 232.9 | 75.1% |
| `xs_65k` | code_k3_g256 | 3 | 256 | 5,578 | 78.4 | 228.9 | 221.6 | 98.3% |
| `xs_65k` | code_k6_g256 | 6 | 256 | 5,578 | 59.3 | 348.2 | 337.4 | 98.4% |
| `xs_65k` | code_k8_g256 | 8 | 256 | 5,578 | 51.0 | 397.0 | 377.0 | 97.4% |
| `xs_65k` | code_k8_g512 | 8 | 512 | 5,578 | 50.5 | 375.4 | 365.7 | 96.1% |
| `xs_65k` | prose_k8_g256 | 8 | 256 | 4,711 | 55.6 | **442.5** | 423.5 | 98.6% |
| `xs_65k` | retrieval_k8_g256 | 8 | 256 | 11,794 | 50.2 | 396.9 | 381.0 | 98.4% |
| `xs_65k` | synthetic_k8_g256 | 8 | 256 | 3,552 | 41.5 | 237.0 | 232.6 | 71.8% |

- **Aggregate code/prose:** `xs_96k` and `xs_65k` reached ~397-448 tok/s
  pure decode vs ~231-360 tok/s for `xxs_*`; acceptance was ~96-99% for XS
  vs ~64-95% for XXS in these arms. `xs_96k` was best or tied on code/prose
  at k=8, with `xs_65k` close behind at lower context.
- **Aggregate retrieval:** `xxs_*` was faster (~407-410 tok/s, ~95%
  acceptance) than `xs_96k` (355.7 tok/s, 92.6%) and `xs_65k` (396.9 tok/s,
  98.4%). The `xs_96k` retrieval run also produced fewer total predicted
  tokens (1,876 vs 2,048) due to early EOS on some branches, which slightly
  affects the aggregate-rate comparison.
- **Aggregate synthetic:** `xxs_*` ~287-298 tok/s vs `xs_*` ~237 tok/s.
  Synthetic aggregate acceptance was only ~72-85% because the shared prefix
  is repetitive but each branch suffix asks for open-ended prose; unlike the
  single-stream synthetic arm, the decoded continuation is not itself the
  repeated pattern. Thus synthetic is an upper bound for single-stream
  acceptance, not a predictor of aggregate throughput.
- **Aggregate variance caveat (important for XS@65k vs XS@96k):** the
  apparent XS@65k aggregate regression is confined to the two code k=8 arms
  (g256 397.0 vs 427.9; g512 375.4 vs 426.8). It is not a context-size
  effect: in the same run, XS@65k was ~29% faster than XS@96k in
  single-stream non-synthetic decode (57.5 vs 44.7 tok/s), and equal or faster
  in aggregate k=3, k=6, retrieval, and synthetic arms. The code k=8 drop is
  driven by branch-level MTP acceptance variance and tail latency: in
  `xs_65k` code_k8_g512, one branch dropped to 79.0% acceptance (534 draft
  tokens / ~89 steps vs ~440 drafts / ~73 steps at 96k), so that branch's
  10.89s decode dominated the max-wall aggregate calculation. In
  `xs_65k` code_k8_g256, the same branch had 91.9% acceptance (234 drafts)
  vs 98.6% (221 drafts) at 96k. Single-stream acceptance was identical
  between XS@96k and XS@65k on every prompt, while the same branch's
  acceptance changed between k=6 and k=8 in the same run (e.g., XS@96k
  branch 5: 91.9% at k=6 vs 98.6% at k=8), confirming batch-composition
  sensitivity rather than a KV-size slowdown. Treat small k=8 aggregate
  differences as noisy unless repeated.
- **Memory (adapter dedicated / shared, MB):** after load:
  `xxs_131k` 15,512 / 603.5; `xxs_96k` 14,851.9 / 512.9;
  `xs_96k` 15,881.6 / 512.9; `xs_65k` 15,221 / 420.3. After all aggregate
  arms (with shared prompt/forks): `xxs_131k` 15,888.8 / 3,341.5;
  `xxs_96k` 15,229.2 / 3,250.4; `xs_96k` 16,258.4 / 3,230.0;
  `xs_65k` 15,598.3 / 3,156.8. IQ2_XS trunk is ~1.03 GiB larger than XXS;
  at 96k/NP10 XS is tight on dedicated VRAM and pushes shared growth higher,
  so NP7/8 is safer for main runs.
- **Recommendation:** keep **IQ2_XXS @131k** for main NP=7/8 131k harness
  runs (best context + best retrieval/synthetic balance; sharing keeps it
  within budget). Use **IQ2_XS @96k** only when aggregate code/prose
  throughput is the priority and 96k context is acceptable; it fits NP10
  tightly, so prefer NP7/8 for headroom. **IQ2_XS @65k** is the low-VRAM
  reference; it was faster than XS@96k in single-stream decode and
  comparable in most aggregate arms, so prefer it whenever 65k context is
  sufficient (~0.66 GB less dedicated after load). **IQ2_XXS @96k** is the
  strongest single-stream variant in this benchmark but sacrifices 131k
  context and is not uniformly better on aggregate workloads.

## 34. Targeted rerun + real harness prompt benchmark (Dec 2026)

- **Targeted rerun** (`buildchain/quant_targeted_rerun.py`, job
  `job-210fe93f`, 683.8s; `buildchain/quant_targeted_rerun/result.json`):
  fixed the retrieval prompt (record 0395 belongs to module 3; expected
  `ALPHA-0395`) and repeated code k=8 g256/g512 3x per variant.
  - Fixed retrieval: XXS@131k/96k answered correctly but kept repeating to
    the 256-token cap (acceptance 78.1% short / 89.2% list); XS@96k/65k
    answered correctly and stopped at 87 tokens for short (58.8% acceptance)
    and 256 for list (80.5%).
  - Code k=8 pure decode medians (range):
    XXS@131k 281.6 (249.8-390.8) / 350.1 (285.5-362.6);
    XXS@96k 247.9 (246.3-408.2) / 316.9 (271.4-425.3);
    XS@96k 404.7 (402.3-444.1) / 431.8 (417.2-432.0);
    XS@65k 388.2 (380.1-412.0) / 417.4 (417.2-420.6).
  - XS@96k is genuinely best on synthetic code k=8, but XS@65k is only
    ~3-4% behind; XXS has high variance from occasional lagging branches
    (~36-40% acceptance). Raw ms/step is similar (~125-136 ms) across variants.
- **Real harness prompt benchmark** (`buildchain/quant_harness_prompt_bench.py`,
  job `job-d0fdfeb2`, 1734.1s; `buildchain/quant_harness_prompt_bench/result.json`):
  all 9 act prompts from LS1/LS2/LS3 phases, built with the harness prompt
  builders including visible tests; 3 concurrent branches x 1,400 tokens.
  - `XXS@131k` 27 rows: applied edits 13, syntax errors 0, visible tests
    passed total 9, full visible-test pass rows 0/9; median pure decode
    132.9 tok/s, mean decode 54.2, acceptance 87.9%.
  - `XXS@96k` 27 rows: applied 10, syntax 0, visible tests passed total 7,
    full pass rows 0/8; median pure decode 138.4, mean decode 60.0,
    acceptance 88.7%.
  - `XS@96k` 27 rows: applied 9, syntax 0, visible tests passed total 3,
    full pass rows 0/4; median pure decode 124.5, mean decode 55.7,
    acceptance 87.0%. It applied 0 edits on LS1 phases 1-2 vs 3 for XXS@131k.
  - `XS@65k` got only 1 prompt before the 30-minute budget expired
    (3 rows, applied 0, visible tests 0).
  - Takeaway: the synthetic k=8 `XS@96k` advantage does **not** transfer to
    real harness prompts; XXS is equal or better in both throughput and
    edit/visible-test effectiveness. Keep XXS@131k for main harness runs.
    Caveats: validator undercounts new-file creation edits as bad paths;
    later phases used baseline workspace rather than post-phase state.
- **96k safety:** scanning harness logs found max observed call ~47.6k tokens
  total (LS1 Phase 3 repair attempt 3: 46,739 prompt + 894 generated), so
  96k has ~2x headroom for single-sequence work. Grouped/forked branches
  share the 96k KV pool, and XS@96k/NP10 is VRAM-tight (15.88 GB dedicated
  after load); 131k remains safer for main grouped runs, and NP7/8 is
  preferable if using 96k.
