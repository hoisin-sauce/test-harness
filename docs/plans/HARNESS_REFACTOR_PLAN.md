# Longscope Harness Refactor Plan

Status: historical refactor record; implemented through phase 8 (design + GUI
widget/controller split) and the invariant-generator migration (2026-12-27).
Current quickstart and documentation map live in `docs/ONBOARDING.md`; canonical
quality standard/agent entrypoint are `docs/CODE_QUALITY.md` / `AGENTS.md`; current
task CLI is `docs/TASK_RUN_CLI.md`.
Date: 2026-12-27
Root: `Z:\ivy-harness\research\bench\whack-arch`
Scope (historical): the longscope harness (`harness/` at repository root,
`tools/`, and `buildchain/longscope/`), with follow-up workstreams for the GUI,
design stage, and invariant generator.

> **New agents:** read `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md`
> first. They define the mandatory quality bar (generic-only harness,
> compatibility facades, no broad exception additions, regression tests,
> purity, ratchet, task linter, CPU/audit/probe/GUI gates, docs updates). This
> plan is a historical layout/phase record; when it conflicts with
> `docs/ONBOARDING.md` or `docs/CODE_QUALITY.md`, those canonical docs win.

## Goals

Turn the longscope harness into a codebase that is:

- easy to navigate and modify without editing multi-thousand-line functions;
- testable without a GPU or live llama-server;
- has one configuration layer instead of scattered environment reads;
- preserves all external contracts: CLI flags, `HARNESS_*` env vars, result/event/journal/summary schemas, task bundle format, import names used by scripts/tests;
- keeps the generic-harness rule strict at every level (core code, prompts,
  comments, defaults, heuristics, fixer metadata/order);
- enforced by permanent quality guardrails (purity test, broad-exception
  ratchet, task-bundle linter, required CPU/audit/probe/GUI suites, docs
  standard in `docs/CODE_QUALITY.md`);
- respects existing operating rules (single-writer files, no task changes
  during queued/running sweeps, GPU work only through `gpuq`).

Non-goals for this refactor:

- changing task semantics, hidden/visible tests, or scoring contracts;
- rewriting the two-agent engine from scratch;
- removing `HARNESS_*` flags during the migration (deprecate later);
- refactoring GUI, design, invariant generator, model builds, or research
  probe scripts in the core stream.

## Baseline measurements (2026-12-25)

- `tools/longscope_twoagent.py`: ~14,100 physical lines, 390 functions,
  86 `HARNESS_*` env vars, 145 broad `except Exception`/bare handlers;
  `run()` at line 9389 spans 4,404 lines; nested `execute_phase()` at line
  9836 spans 3,522 lines; `repair_once()` 320 lines; hardcoded
  `ROOT = Path(r"Z:\ivy-harness\research\bench\whack-arch")`.
- `tools/longscope_task.py`: ~2,300 lines, 63 functions, 34 broad handlers;
  `_run_attempt_impl()` 614 lines, `main()` 232, `run_gates()` 214.
- `tools/contract_repair.py`: ~3,800 lines, 72 functions, 20 public fixers,
  23 broad handlers.
- `tools/design.py`: ~1,845 lines; `run_design_stage()` 708 lines.
- `tools/harness_gui.py`: ~3,700 lines.
- `tools/`: 271 `.py` files; 81 test files with ~1,468 test functions;
  ~103 one-off `*_probe.py` / `bench_*` / `record_*` / `write_*` / `patch_*`
  scripts; vendored `tools/llama.cpp` tree.
- Selected CPU suites (purity, hardening, edit guards, gates, failure replay,
  oracle, contract repair, task runner, harness core, support modules, CLI
  scripts) passed 659 tests in ~40s.
- `pytest tools` collection currently fails on `tools/llama.cpp` tests
  (missing `appium`, `torch`, `requests`).
- Workspace is not under git; contains large runtime/model artifact trees
  (`buildchain/build-hip-*`, `resume-*`, `all_tasks_e2e_test_*`, venvs,
  models). Do not archive/delete unrelated work without owner approval.

## Strategy

Use a strangler-fig extraction, leaf-first and center-last:

1. Freeze behavior with contracts and characterization tests.
2. Clear repository hygiene so the real harness surface is visible.
3. Centralize configuration and run context.
4. Extract cohesive leaf modules from `longscope_twoagent.py`.
5. Split the repair-fixer monolith into a registry package.
6. Extract `longscope_task.py` runner modules behind its CLI.
7. Split `run()` / `execute_phase()` last with explicit state objects.
8. Retire compatibility facades, then tighten guardrails and clean dead code.
9. Treat GUI, design, and invariant generator as separate follow-up workstreams.

Keep old module paths exporting legacy names until all tests/scripts are
migrated. Every extraction must keep the required CPU suites and golden
integration snapshots green.

## Phase 0 — Safety net and contracts

1. Initialize git or take a tagged snapshot; commit/branch per phase. Keep
   large generated artifacts ignored via `.gitignore` and/or separate artifact
   storage.
2. Inventory external contracts:
   - CLI args/flags/exit codes for `longscope_task.py`, `ls_e2e_bench.py`;
   - every `HARNESS_*` env var name/default/precedence;
   - result JSON, summary, events JSONL, agent-log JSONL/MD, journal formats;
   - task bundle layout (`task.json`, visible/hidden/reference, relations,
     corpus);
   - module import names used by scripts/tests (`longscope_task`,
     `longscope_twoagent`, helper modules imported via `sys.path`).
3. Add deterministic fake-model integration tests around
   `longscope_task.py` + `longscope_twoagent.run()` using scripted chat
   responses and tiny temporary workspaces. Snapshot normalized
   result/events/journal for:
   - clean single/multi-phase success;
   - phase gate failure -> repair success;
   - rejected edit/rollback;
   - tamper / `unsafe_invalid`;
   - oracle failure;
   - hidden gate leakage safety;
   - parallel branch conflict/merge/deletion;
   - timeout process-tree kill;
   - checkpoint resume/journal replay.
4. Add `pyproject.toml`/pytest config:
   - `norecursedirs` for `tools/llama.cpp`, `buildchain`, `models`, venvs;
   - markers `unit`, `integration`, `gui`, `gpu`;
   - a single `tools/run_cpu_checks.py` (or CI script) running required CPU
     checks: purity, hardening contracts, contract repair, failure replay,
     gates, runner/core suites.
5. Record baseline ratchets: module line count, max function length, broad
   handler count, env read count, test count/duration.

Exit criteria: baseline tests green; fake-model golden snapshots recorded;
pytest no longer collides with vendored code; external contract inventory
committed.

## Phase 1 — Repository hygiene (low risk)

- Move vendored `tools/llama.cpp` to `vendor/llama.cpp` (or exclude from
  collection if move is disruptive; update any path references).
- Move one-off probes/benchmarks/records/writes/patch scripts out of `tools/`
  to `scripts/research/` (or `tools/legacy/` if references are hard-coded).
  Keep files referenced by tests/imports working via thin shims until migrated.
- Keep tests and real core modules in `tools/`; add clear groups (entrypoints,
  verification/safety, repair/context, runner/UI, tests).
- Add a short `docs/tools/README.md` index if helpful.

Exit criteria: `pytest` collects cleanly without environment errors;
`tools/` top level reflects core harness + tests + explicitly named utilities.

## Phase 2 — Configuration and run context

Create `harness/config.py` and `harness/context.py`:

- `HarnessConfig` dataclass with typed fields grouped as `server`,
  `execution`, `repair`, `parallel`, `prompting`, `paths`, `logging`.
- `HarnessConfig.from_env()` is the only place parsing `HARNESS_*`; preserve
  existing env names/defaults/precedence. Add `to_public_dict()` and
  generated env documentation.
- Path discovery: replace hardcoded `Z:\ivy-harness\...` roots in
  `longscope_twoagent.py`, `longscope_task.py`, `oracle.py` with
  repo-relative `Path(__file__).resolve()` defaults plus env overrides.
- `RunContext` carrying config, workspace path, task, event/log sinks, clock
  and deadline, cancellation token; `PhaseContext` carrying explicit phase
  identity (formalizing current thread-local active phase).
- Pass context explicitly into extracted runtime/prompt/phase functions.
- Keep existing `gui_config.py` env keys working; source defaults/definitions
  from the config metadata where feasible.
- Update all config tests and add tests for every field default/parsing.

Exit criteria: core modules do not call `os.environ` for `HARNESS_*` directly;
old env names behave identically; hardcoded machine root removed.

## Phase 3 — Split `contract_repair` into a package + fixer registry

Replace monolithic `tools/contract_repair.py` (3,798 lines) with
`tools/contract_repair/`:

- submodules by concern: `imports.py`, `names.py`, `containers.py`,
  `storage.py`, `dataclasses.py`, `api_contracts.py`;
- `registry.py` with `FixerSpec(id, applies_to, fn, metadata)` list;
- `__init__.py` preserving all legacy public names;
- replace the long hardcoded fixer call chain in
  `apply_gate_deterministic_fixes()` with registry iteration, applying scope,
  provenance/journaling (`harness_authored`) and convergence consistently;
- keep a temporary `tools/contract_repair.py` facade if needed for imports.

Exit criteria: adding a fixer requires only implementing/registering it + test;
existing fixer tests and offline replay converge unchanged; broad-handler count
does not increase.

## Phase 4 — Extract leaf modules from `longscope_twoagent.py`

Order by coupling/risk (pure/leaf first):

### 4a. Prompting and context (`harness/prompting/`)
- file context: `current_files`, `live_files`, `live_files_for_phase`,
  `baseline_diff_for_task`, `hint_files`, `read_files`, `pack`, numbered file
  blocks, grep/api index helpers;
- common context/skeleton builders: `module_manifest`,
  `build_skeleton_common`, `build_common_context`, `task_phases_text`;
- prompts/tool protocol: `required_symbols_text`, `phase_contract_text`,
  `repair_prompt_prefix`, `chat_messages_with_tools`, `chat_with_reads`,
  `explain_error_origin`, `oracle_missing_module_context`,
  `inline_unknowns_context`.

### 4b. Editing and workspace operations (`harness/editing/`)
- edit normalization/salvage/template-echo: `salvage_edits`,
  `is_template_echo_edit`, `_structured_edit`, `_fuzzy_replace`,
  `_normalized_replace`, `parse_unified_diff`, `apply_unified_diff`;
- application/guards: `apply_edits`, `_validate_new_source`,
  `classify_rejection`, `doc_audit`, `doc_check_file`, dup-def/assignment
  guards, `_diff_summary`;
- checkpoints/revert: `snapshot_workspace_checkpoint`,
  `restore_workspace_checkpoint`, `cleanup_workspace_checkpoint`,
  `parse_revert_directive`, `apply_revert_directive`;
- branching: `branch_snapshot`, `merge_branch_changes`, `validate_merged_tree`.

### 4c. Static analysis, preflight, and fixers (`harness/analysis/`)
- symbol inventory/undefined analysis: `required_symbol_inventory`,
  `extract_required_symbols`, `_undefined_*`, `_collect_*`,
  `lost_symbols_against_baseline`, public headers;
- type checks/mypy helpers;
- `ast_contract_preflight`, `applied_preflight_paths`, `existing_api_hints`,
  `phase_contract_text`;
- move `longscope_twoagent`-local fixers into the fixer registry package:
  `fix_undefined_default_constants`, `fix_missing_local_imports`,
  `fix_bad_import_names`, `fix_missing_module_exports`,
  `fix_duplicate_top_assignments`, `fix_undefined_local_references`,
  `apply_preflight_import_fixes`, `fix_decorator_imports_static`,
  `fix_wrong_sibling_package_imports`, `fix_missing_self_methods`,
  `insert_missing_method_stub`, convergence helpers;
- move `task_plugin*` handling out/deleted (decoupled harness no longer allows
  task plugins; see `docs/HARNESS_DECOUPLING.md`).

### 4d. Runtime/server/transport (`harness/runtime/`)
- server command/start/warmup/slot actions/context fork/delete;
- `SlotPool`, `StageGate`, `AttemptPhaseSync`, `RequestBroker`,
  `SharedRuntime`, prefetch job lifecycle;
- HTTP/chat/stream/JSON scanners, `_post*`, `_native_chat`,
  `chat_reasoning`, `chat_raw_transcript`, `chat_for_design`,
  `json_obj_lenient`, safe reply wrappers.

### 4e. Repair orchestration support (`harness/repair/`)
- `repair_once`, strategies/messages, failure hint builders,
  `parse_self_review`, `stub_failure_related`, prefetch helpers.

During extraction:
- keep `tools/longscope_twoagent.py` as a facade re-exporting legacy names;
- where tests monkeypatch module globals (e.g. `chat`) update tests and call
  sites in the same commit, or retain a call-through shim during transition;
- add characterization tests before moving each cluster.

Exit criteria: `longscope_twoagent.py` contains only `run()`/`execute_phase()`
orchestration plus facade exports; each extracted module has focused tests;
golden snapshots unchanged.

## Phase 5 — Split `run()` / `execute_phase()` (high risk, do last)

Introduce `harness/phase/{planner,executor}.py`:

- `run(ws, task, log, ...)` becomes a ~100-line composition root creating
  `RunContext`/`RunState` and delegating;
- replace nested closures with explicit `RunState` fields/methods:
  timing buckets, event/journal/log sinks, cancellation token, deadline,
  model/slot pool, prefetch jobs, branch/merge state, phase results, repair
  state;
- split `execute_phase` into steps:
  - phase preparation/base context and agent-test reuse;
  - action loop / model turn / tool call handling;
  - edit apply + deterministic/preflight fixes;
  - phase gate + hidden gate;
  - repair loop (attempt budget, strategy, rollback, stall detection);
  - oracle/corpus evaluation and merge/branch handling;
  - observability/logging/finalization.
- keep exact behavior: ordering, deadlines, env flags respected via config,
  branch conflict semantics, thread-local -> explicit `PhaseContext` for
  parallel branches.

Exit criteria: no function in `harness/phase/` above ~200 lines; golden
fake-model integration cases identical (normalized result/events/journal);
existing single-writer rule respected while editing.

## Phase 6 — Split `longscope_task.py` into runner modules

Create `harness/runner/`:

- `task_loader.py`: `load_task`, task schema/lint validation, `seed_workspace`,
  `copy_tests`, `overlay_reference`, reference tree/corpus loading;
- `process.py`: env/timeout helpers, gpuq helpers if retained, `_run_to_file`,
  process-tree kill, pytest runner/coverage modes;
- `gates.py`: `check_plan`, auto targets, `_phase_gate_targets`, focus node
  validation, `run_phase_gate`, `run_phase_hidden_gate`, active phase context,
  `run_task_phase_gate`, `run_gates`, fingerprinting;
- `attempts.py`: unresolved-phase extraction, attempt path/deadline helpers,
  `_run_attempt_impl` split into lifecycle helpers;
- `cli.py`: argparse + `main()`; `tools/longscope_task.py` keeps `main()` thin
  wrapper.

Add a task-bundle linter/schema test run in CI:
- declared visible/hidden/reference exist and non-empty;
- phase ids/deps/order valid; required files exist;
- `phase_tests`/`phase_hidden_tests` paths exist;
- relations file has expected-kind coverage;
- corpus tasks have matching `corpus.golden.json`.

Exit criteria: all 11 bundles lint; `--mode red`/`--mode reference` behavior
unchanged; runner tests/golden cases green; `longscope_task.py` is CLI wrapper.

## Phase 7 — Cross-cutting hardening, cleanup, docs

- **Error-handling policy**:
  - boundary code (`main`, attempt runner, subprocess/HTTP, loader edges)
    catches specific exceptions and converts to structured failure/outcome;
  - internal helpers stop catching broad `Exception`;
  - add a ratchet test/script reporting per-module broad-handler counts and
    failing if a module increases; drive counts down during extraction;
  - remove silent swallows (e.g. plugin loader returning None).
- **Architecture guardrails**:
  - extend `test_harness_purity.py` to recursively discover imports through
    package layout;
  - import-boundary tests (runtime/transport must not import phase/runner; GUI
    not imported by core; task bundles only read by loader);
  - module size/function length limits as warnings then hard checks.
- **Deprecations**:
  - remove dead compatibility hooks and obsolete aliases after deprecation
    window;
  - generate env var docs from config metadata; update `docs/ARCHITECTURE.md`,
    `README.md`, `docs/POLICIES.md`, and mark historical sections of
    `docs/plans/HARNESS_HARDENING_PLAN.md`.
- **Observability**:
  - maintain exact JSON/JSONL/journal schemas; add schema snapshot tests;
  - explicit sinks in `RunContext`; keep legacy module APIs for tools.

Exit criteria: guardrail tests active in CI; docs match layout; dead shims
removed only after external callers migrated.

## Phase 8 — Separate workstreams (after core stabilizes)

- **GUI**: split `harness_gui.py` into controller/service layer and widgets;
  UI calls harness runner API rather than embedding orchestration; add
  headless controller tests; PySide6 tests optional/skipped when unavailable.
- **Design stage**: split `design.py` (`run_design_stage` 708 lines) into
  pipeline stages; keep `design_contract.py` contract validation separate.
- **Invariant generator**: package `invariant_tests.py` + 16 support modules;
  move experimental arms to `benchmarks/`/`research/` or mark deprecated; keep
  gold fixtures and methodology guards. **Implemented 2026-12-27:** main engine
  split into `harness/invariant/{config,prompts,execution}.py`, 16 support
  modules moved to `harness/invariant/support/`, and all legacy
  `tools/invariant*.py` imports remain as thin compatibility facades.
- **Benchmarks/scripts**: optionally formalize benchmark CLIs/registries;
  keep task data semantics untouched.

## Target directory layout (historical refactor snapshot; superseded by root `harness/`)

> The repository root `harness/` package is the current implementation layout;
> see `docs/ONBOARDING.md`, `README.md`, and `docs/tools/README.md`. This historical
> snapshot records the refactor plan and is not a current tree diagram.

```text
tools/
├─ longscope_task.py            # thin CLI wrapper
├─ longscope_twoagent.py        # temporary facade (removed later)
├─ harness/
│  ├─ config.py                 # HarnessConfig / env parsing / path discovery
│  ├─ context.py                # RunContext, PhaseContext, RunState, typed results
│  ├─ runtime/                  # server, slots, concurrency, transport
│  ├─ prompting/                # file context, context pack, prompts, tool protocol
│  ├─ editing/                  # edits, apply, checkpoint, branching
│  ├─ analysis/                 # symbols, preflight, static types, fixers registry
│  ├─ repair/                   # orchestrator, strategies, repair prompts
│  ├─ phase/                    # planner, executor, agent tests, repair loop
│  ├─ runner/                   # task loader, process, gates, attempts, cli
│  └─ services/                 # outcome, oracle, integrity, workspace_guard,
│                               # mutation, repo_index, replay, journal, events
├─ contract_repair/             # package with registry + concern submodules
├─ test_*.py / tests/           # existing suites + new package integration tests
├─ failure_fixtures/
└─ legacy/ or scripts/research/ # one-off probe/bench/record/write scripts

vendor/llama.cpp/               # moved out of tools/
```

## Guardrails / definition of done

See `docs/CODE_QUALITY.md` for the canonical gates, checklists, and definition of
done. Summary:

- All required CPU checks green after every phase/change:
  - `& '..\whack-26\.venv\Scripts\python.exe' tools\run_cpu_checks.py`
    (includes purity, hardening contracts, edit guards, gates, failure replay,
    oracle, contract repair, task runner, harness core, support modules, CLI
    scripts, refactor/ratchet/task-linter tests);
  - `tools/test_harness_purity.py` and `harness/quality_ratchet.py`
    green (ratchet non-increasing; new modules start at 0);
  - `harness/runner/task_lint.py` ok for all bundles;
  - fake-model golden integration cases unchanged;
  - relevant audit/probe/model-failure suites from `docs/CODE_QUALITY.md` §3.2;
  - GUI suites via `buildchain\gui-venv\Scripts\python.exe` when GUI touched;
  - model-free red/reference checks on a representative/touched task set.
- No core module >~1,000 lines; no orchestration function >~200 lines
  (target, enforced for new/moved code first).
- Config reads centralized in `harness/config.py`; core code uses
  `RunContext`/`PhaseContext`; compatibility through facades/compat proxies.
- Broad exception handler count reduced and ratcheted non-increasing; no new
  broad handlers; specific exceptions at boundaries.
- External contracts preserved: CLI, env names, JSON/JSONL/journal formats,
  task bundle layout, import facades, monkeypatch behavior.
- Core code, prompts, comments, docstrings, defaults, and generic-named
  heuristics contain no task/scenario specifics; fixers derive names/columns/
  keywords/fields from AST/SQL/evidence/tests and metadata/order lives in
  `contract_repair/registry.py`.
- Regression tests added for every observed failure, proven with non-scenario
  inputs where applicable.
- Docs updated (`README.md`, `docs/ARCHITECTURE.md`, `HARNESS_*`, `docs/CODE_QUALITY.md`,
  subsystem guides, `docs/HARNESS_MISTAKES.md` for lessons); historical experiments
  archived or clearly marked.

## Suggested first commit sequence

1. Git/tag baseline snapshot + `.gitignore`; add `pyproject.toml` pytest config
   and CPU check script.
2. Move vendored tree and one-off scripts; fix references/collection.
3. Add fake-model golden integration tests + snapshots.
4. Add `harness/config.py` + `harness/context.py` with tests; remove hardcoded
   machine root.
5. Extract `contract_repair/` package + registry.
6. Extract prompting/context and editing modules from
   `longscope_twoagent.py`; keep facade.
7. Extract `longscope_task` runner modules; thin CLI.
8. Decompose `run()`/`execute_phase()` one stage at a time.

## Risks and mitigations

- **Behavior regressions from moving monkeypatched globals**: update tests to
  new module paths in same commit or keep call-through facades; characterization
  snapshots catch drift.
- **Refactor conflicts with active sweeps / other writers**: do not refactor
  during queued/running full sweeps; respect single-writer rule for
  `longscope_twoagent.py` and `longscope_task.py`; serialize merges.
- **Config drift / missing env var**: centralize parsing once with exhaustive
  test over old names/defaults; keep old names working.
- **Scope creep into GUI/design/invariant/algorithm changes**: enforce
  behavior-preserving refactor only; push feature changes to separate branches.
- **Huge workspace without VCS**: establish snapshot/git and artifact policy
  before moving files.

## Implementation log (2026-12-25)

Baseline and phase 0/1 groundwork:

- Initialized git in the whack-arch root with `.gitignore` excluding models,
  runtime builds, logs, venvs, and vendored `tools/llama.cpp`; baseline commit
  `f5abe8f`.
- Added `tools/pytest.ini` (`norecursedirs` excludes `tools/llama.cpp` and
  cache/vendored dirs; markers registered). `pytest tools --collect-only`
  now collects **1,763 tests with zero collection errors**.
- Added `tools/run_cpu_checks.py`: runs the required model-free CPU check
  suite (purity, hardening, edit guards, gates, failure replay, oracle,
  contract repair, runner/core, CLI, and new refactor tests), with
  `--with-invariants` and `--all-cpu` options.

Phase 2 (configuration and context):

- Added `harness/{__init__,config,context}.py`.
  - `HarnessConfig.from_env()` centralizes typed config for server/execution/
    prompt/paths groups and compatibility accessors for not-yet-typed flags.
  - Dynamic repository root discovery (`HARNESS_ROOT` override or
    `Path(__file__).resolve().parents[2]`); removed hardcoded
    `Z:\ivy-harness\...` roots from `longscope_twoagent.py`,
    `longscope_task.py`, `oracle.py`.
  - `longscope_twoagent.py` env helper functions (`prefetch_mode`,
    `self_review_enabled`, `error_origin_*`, `typecheck_mode`,
    `require_typed_enabled`, `repair_max_attempts`, `fail_fast_phase_enabled`,
    `deadline_ts`) now delegate to `HarnessConfig.from_env()` with identical
    legacy semantics.
  - Added `RunContext`, `RunState`, `PhaseContext`, and `CancelToken` for
    explicit state during later orchestration extraction.

Phase 3 (contract_repair package):

- Replaced `tools/contract_repair.py` (3,798-line monolith) with
  `tools/contract_repair/` package:
  `_shared.py`, `api_contracts.py`, `retry.py`, `storage.py`, `names.py`,
  `containers.py`, `patterns.py`, `registry.py`, `__init__.py`.
- Added `FixerSpec` registry metadata (`20` fixers, parameter names, groups,
  descriptions) and `run_named_fixers()` generic dispatcher.
- Refactored `apply_gate_deterministic_fixes()`'s contract fixer chain to use
  the registry dispatcher while preserving call order/arguments.
- Legacy `import contract_repair` API preserved; all 20 public fixer names and
  `fix_visible_contract` alias still exported.

Phase 4b/4c (leaf modules extracted from longscope_twoagent.py):

- Added `harness/editing.py` (~1,395 lines): edit template-echo/salvage,
  structured edits/fuzzy replacement, doc/dup guards, unified diff,
  path-grammar/version helpers, checkpoints/restore/revert, branch
  snapshot/merge/validate, lenient JSON parsing. `longscope_twoagent.py`
  keeps call-through facades and legacy constant aliases (`_DOC_LOCAL`,
  etc.) so monkeypatching/tests remain compatible.
- Added `harness/analysis.py` (~2,312 lines): symbol inventory/analysis,
  undefined-name/static-type checks, mypy helpers, preflight contract checks,
  import/name/export deterministic fixers, provenance helper. Legacy wrappers
  preserved; `record_journal_change`/`add_import_name`/
  `oracle_source_contract` aliases kept.
- `longscope_twoagent.py` reduced from ~14,114 to ~11,030 physical lines.
- Updated `test_harness_purity.py` to recursively discover package imports;
  verified it now includes `harness/{config,context,editing,analysis,
  runner/task_loader}.py` and `contract_repair/*.py`.

Phase 6 partial (task loader extraction):

- Added `harness/runner/task_loader.py` (~195 lines): `load_task`,
  `copy_ignore`, `seed_workspace`, `copy_tests`, `overlay_reference`,
  `build_reference_tree`, `load_corpus_for_run`.
- `longscope_task.py` (now ~2,176 lines) keeps compatibility wrappers that
  pass its mutable module globals (`TASKS`, `RUNS`, `REPO`, `PY`), preserving
  existing monkeypatch behavior; `attach_task_plugin` is now a no-op stub
  (decoupling cleanup pending removal of the remaining two-agent plugin
  loader).

New regression tests:

- `tools/test_harness_refactor.py` (7 tests): config defaults/env/compat
  semantics, dynamic roots/no hardcoded drive paths, run context/cancel
  deadline, registry/legacy fixer API, editing extraction facades.

Verification run (2026-12-25):

```powershell
& '..\whack-26\.venv\Scripts\python.exe' tools\run_cpu_checks.py
# 632 passed in 59.08s; CPU checks finished in 59.4s rc=0

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_audit_core_safety.py tools\test_audit_runtime_pipeline.py `
  tools\test_audit_twoagent.py tools\test_contract_roundtrips.py `
  tools\test_all_tasks_smoke.py -q --no-header -p no:cacheprovider
# 101 passed in 4.20s

& '..\whack-26\.venv\Scripts\python.exe' -m pytest tools --collect-only -q
# 1763 tests collected in 0.69s (no collection errors)
```

Deferred / follow-up work:

- Phase 8 invariant-generator port was subsequently completed on 2026-12-27:
  the implementation lives in `harness/invariant/` with legacy
  `tools/invariant*.py` compatibility facades (see the goal notes above).
- Module-size ratchet is now enforced in `harness/quality_ratchet.py`
  (1,000-line cap for new/under-cap modules and no-growth baselines for frozen
  legacy oversized modules; see the 2026-12-25 addendum below). Further
  extraction to lower those frozen baselines remains staged follow-up work;
  broad-exception reduction is already enforced by the baseline ratchet.

## Implementation log addendum (2026-12-25, Phase 4a/4d)

Runtime and prompting/context clusters extracted from
`tools/longscope_twoagent.py`:

- Added `harness/compat.py` (`132` lines): `CallProxy`,
  `ExternalProxy`, `legacy_value`, `legacy_callable`, `is_original`. This
  preserves module-level monkeypatch compatibility for moved functions:
  legacy `ta.*` facades call the implementation directly (so captured
  `orig = ta.fn` keeps working after monkeypatching), while moved internals
  resolve current `ta.*` overrides at call time.
- Added `harness/runtime/`:
  - `server.py` (~509 lines): env/model/server lifecycle, slot actions,
    priming/warmup, slot info/LRU eviction, context list helper.
  - `slots.py` (~483 lines): context create/fork/delete helpers, `_SlotLease`,
    `SlotPool`, `SharedRuntime`.
  - `concurrency.py` (~433 lines): `RequestCancelled`, `CancelToken`,
    `StageGate`, `AttemptPhaseSync`, `_AttemptStageAdapter`, `RequestBroker`,
    broker registry/register/unregister/lookup.
  - `transport.py` (~689 lines): cancellable HTTP JSON, `/completion` chat,
    streaming JSON scanner, post/native chat/reasoning/transcript helpers.
- Added `harness/prompting/`:
  - `parsing.py` (~166 lines): safe reply/model-reply wrappers, JSON dicts,
    edit-list coercion, phase sort helpers, unknowns-only check.
  - `files.py` (~973 lines): live files, baseline diffs, API index/grep/read
    file helpers, tool request/block formatters, hints/unknowns context,
    module manifest/pack.
  - `context.py` (~576 lines): agent test generation/reuse, pytest file
    helpers, skeleton selection/context builders, common context, phase text,
    API hints.
  - `protocol.py` (~279 lines): chat messages/tools, native executor toggle,
    grammar selection, executor turn call, `chat_with_reads`,
    `explain_error_origin`.
  - `prompts.py` (~145 lines): prompt/strategy templates and `PY_GATE`.
- `longscope_twoagent.py` reduced from ~11,030 to ~7,743 physical lines;
  runtime/prompting classes/constants/proxies/facades are re-exported at the
  bottom for legacy callers. Identity sentinels (`_post is _RAW_POST`,
  `_pytest_file is _DEFAULT_PYTEST_FILE`) are represented through
  `compat.is_original()` while legacy aliases remain exposed.
- Added compatibility regression test in `tools/test_harness_refactor.py`
  (`test_runtime_prompting_extraction_proxy_monkeypatch_compat`); refactor
  tests now `8 passed`.

Verification run (2026-12-25, after phase 4a/4d):

```powershell
& '..\whack-26\.venv\Scripts\python.exe' tools\run_cpu_checks.py
# 632 passed in 61.24s; CPU checks finished in 61.5s rc=0

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_audit_core_safety.py tools\test_audit_runtime_pipeline.py `
  tools\test_audit_twoagent.py tools\test_contract_roundtrips.py `
  tools\test_all_tasks_smoke.py -q --no-header -p no:cacheprovider
# 101 passed in 4.88s

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_probe_scripts.py tools\test_model_failures_twoagent.py `
  -q --no-header -p no:cacheprovider
# 310 passed in 21.83s

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_harness_refactor.py -q --no-header -p no:cacheprovider
# 8 passed in 0.20s
```

## Implementation log addendum (2026-12-25, Phase 4e)

Repair-orchestration helpers extracted into `harness/repair/`:

- Added `prompts.py` (`519` lines): `classify_rejection`,
  `STRATEGY_BY_CATEGORY`, `REPAIR_STRATEGY_TEXTS`, `strategy_text`,
  `stub_failure_related`, `repair_prompt_prefix`, `parse_self_review`,
  `_test_source_snippet`, `oracle_relation_api_hint`, `oracle_failure_source`,
  `first_failure_hint`, `_diff_summary`.
- Added `prefetch.py` (`178` lines): `PrefetchJob`,
  `_discard_prefetch_job`, `_timings_prefill_s`.
- Added `stubs.py` (`122` lines): `insert_missing_method_stub`.
- All moved callables use the shared `CallProxy`/`ExternalProxy` compatibility
  layer plus `_legacy_facade` aliases in `longscope_twoagent.py`, preserving
  monkeypatch behaviour for `ta.*` references (`_post`, `_native_chat`,
  `executor_native_enabled`, `slot_action`, `apply_edits`, `EXECUTOR_SYS`,
  `REPAIR_MODE_TEXT`, `json_obj`, `salvage_edits`, etc.).
- `longscope_twoagent.py` reduced from ~7,743 to ~7,092 physical lines.

Verification run (2026-12-25, after phase 4e):

```powershell
& '..\whack-26\.venv\Scripts\python.exe' tools\run_cpu_checks.py
# 633 passed in 58.77s; CPU checks finished in 59.1s rc=0

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_audit_core_safety.py tools\test_audit_runtime_pipeline.py `
  tools\test_audit_twoagent.py tools\test_contract_roundtrips.py `
  tools\test_all_tasks_smoke.py -q --no-header -p no:cacheprovider
# 101 passed in 4.02s

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_probe_scripts.py tools\test_model_failures_twoagent.py `
  -q --no-header -p no:cacheprovider
# 310 passed in 20.61s
```

## Implementation log addendum (2026-12-25, Phase 5)

`run()` and nested `execute_phase()` extracted into `harness/phase/`:

- Extended `harness.context.RunState` with explicit `shared` state mapping and
  `phase_contexts`; `RunState`/`RunContext` were already available from
  phase 2.
- Added `harness/phase/runner.py` (~972 lines): public `run()` entrypoint.
  It now creates explicit `RunState`/`RunContext` at entry, records config,
  and delegates every phase to the executor through a small local adapter that
  constructs a `PhaseContext` and passes `run_state`/`phase_ctx`.
  Legacy module globals are synchronized at run entry for monkeypatch
  compatibility during the incremental migration.
- Added `harness/phase/executor.py` (~3,594 lines): top-level
  `execute_phase(...)` implementation with explicit keyword-only
  `run_state: RunState` and `phase_ctx: PhaseContext`. Free variables from the
  former closure are bound from `RunState.shared`; mutated `bad_path_seen`
  state is written back to shared state before return; `PhaseContext` is
  recorded in `run_state.phase_contexts`.
- Added `harness/phase/__init__.py`.
- `tools/longscope_twoagent.py` reduced from ~7,092 to ~2,692 physical lines;
  `run` is exposed through a `_legacy_facade` compatibility alias.

Verification run (2026-12-25, after phase 5):

```powershell
& '..\whack-26\.venv\Scripts\python.exe' tools\run_cpu_checks.py
# 633 passed in 68.87s; CPU checks finished in 69.7s rc=0

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_audit_core_safety.py tools\test_audit_runtime_pipeline.py `
  tools\test_audit_twoagent.py tools\test_contract_roundtrips.py `
  tools\test_all_tasks_smoke.py -q --no-header -p no:cacheprovider
# 101 passed in 6.35s

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_probe_scripts.py tools\test_model_failures_twoagent.py `
  -q --no-header -p no:cacheprovider
# 310 passed in 26.52s

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_harness_refactor.py tools\test_harness_core_extra.py `
  tools\test_harness_repairs.py -q --no-header -p no:cacheprovider
# 107 passed in 27.95s
```

## Implementation log addendum (2026-12-25, Phases 6-8)

Phase 6 (runner extraction + task-bundle linter):

- Moved task-runner functions out of `tools/longscope_task.py` (now ~287
  lines, globals/constants + facades + task_loader wrappers):
  - `harness/runner/process.py` (~330 lines): env/gpuq helpers, xdist
    detection, process-tree kill, `_run_to_file`, `run_pytest`.
  - `harness/runner/gates.py` (~884 lines): plan validation, gate cache
    fingerprint, auto targets, phase/hidden/task gates, `run_gates`.
  - `harness/runner/attempts.py` (~830 lines): phase-unresolved
    wrappers, deadline helper, attempt lifecycle and `_run_attempt_impl`.
  - `harness/runner/cli.py` (~275 lines): `main()` CLI implementation.
  - `harness/runner/task_loader.py` (~195 lines): task loading, seeding,
    copy tests, reference overlay/build, corpus loading.
  - `harness/runner/task_lint.py`: task-bundle schema linter validating
    task.json fields, phases/deps/cycles, visible/hidden/reference assets,
    phase test maps, relations EXPECTED_KIND coverage, and corpus golden
    captures; all 11 existing bundles pass.
- Added `CallProxy` `legacy_name` support in `harness/compat.py` and
  `_sync_lt_globals` sync for legacy monkeypatch compatibility; registered a
  task-bundle linter regression test.

Phase 7 (cleanup / ratchet / docs):

- Removed legacy task-plugin loader and all `task_plugin*` helpers/call sites
  from `longscope_twoagent.py`, `harness/phase/executor.py`,
  `harness/runner/attempts.py`, `harness/runner/cli.py`,
  `longscope_task.py`, `task_loader.py`, and `replay_workspace.py`;
  updated `docs/HARNESS_DECOUPLING.md` and purity-test docs.
- Added `harness/quality_ratchet.py`: per-module broad-exception
  baseline ratchet + regression test.
- Synced `README.md` and `docs/ARCHITECTURE.md` to the new `harness/` layout
  and pointed historical architecture notes to `docs/plans/HARNESS_REFACTOR_PLAN.md`.

Phase 8 (subsystem splits; invariant-generator port completed separately on 2026-12-27):

- Design: moved design-stage functions from `tools/design.py` into
  `harness/design/stage.py` (~1,790 lines, 28 functions) with
  legacy globals sync + compatibility facades; `tools/design.py` now holds
  constants/prompt metadata + facades.
- GUI: moved headless GUI config/preview/diff functions from
  `tools/gui_config.py` into `harness/gui/config.py` (~1,025 lines, 42
  functions) with legacy sync + facades; added
  `harness/gui/controller.py` headless controller/service layer and
  tests. Moved the Qt widgets/main window implementation out of
  `tools/harness_gui.py` into `harness/gui/widgets.py` (~3,598 lines);
  `tools/harness_gui.py` is now a thin compatibility/launcher facade (~28
  lines) and MainWindow delegates launch/monitor/result/diff/event/log
  services to `harness.gui.controller`. Headless controller tests added in
  `tools/test_harness_refactor.py`; GUI test suite passes with PySide6.
  `invariant*.py` intentionally not ported yet per user instruction.
- Added Phase 8 regression tests in `tools/test_harness_refactor.py`.

Verification (2026-12-25, final state after GUI controller/widget split):

```powershell
& '..\whack-26\.venv\Scripts\python.exe' tools\run_cpu_checks.py
# 637 passed in 66.33s; CPU checks finished in 66.6s rc=0

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_audit_core_safety.py tools\test_audit_runtime_pipeline.py `
  tools\test_audit_twoagent.py tools\test_contract_roundtrips.py `
  tools\test_all_tasks_smoke.py -q --no-header -p no:cacheprovider
# 101 passed in 5.75s

& buildchain\gui-venv\Scripts\python.exe -m pytest `
  tools\test_gui.py tools\test_gui_flows.py tools\test_docs_gui_extra.py `
  tools\test_audit_design_gui.py tools\test_design_oracle_gui_extra.py `
  -q --no-header -p no:cacheprovider
# 198 passed in 238.04s

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_probe_scripts.py tools\test_model_failures_twoagent.py `
  -q --no-header -p no:cacheprovider
# 310 passed in 21.94s

& '..\whack-26\.venv\Scripts\python.exe' harness\runner\task_lint.py
# "ok": true, 11 task bundles, errors []
```

## Implementation log addendum (2026-12-25, e2e-reachable generalization + quality docs)

- Generalized scenario/near-scenario specifics reachable from the main e2e
  entrypoint (`tools/run_all_e2e_tasks.py` → `longscope_task.py` → runner →
  phase executor → `contract_repair`):
  - `contract_repair/api_contracts.py`: registrar capability keyword and target
    class inferred from AST; query helpers handle tuple/dict/object entries.
  - `contract_repair/storage.py`: balanced DDL parsing + primary-key constraint
    inference instead of hardcoded column names.
  - `contract_repair/retry.py`: generalized provider/delay/evidence detection.
  - `contract_repair/containers.py`: mutated record field derived from member
    usage instead of hardcoded `tags`.
  - `harness/analysis.py`: generic prefix/suffix/name matching and inferred
    oracle tag attribute instead of literal `register_`/`Adapter`/`Error`/
    `capabilities`.
  - Prompts/context/files/editing/attempts/GUI label/comments/docstrings
    generalized; fixer metadata/order (`attempt_key`, `log_label`,
    `phase_scope`, `phase_applied_fixers()`) moved to
    `contract_repair/registry.py`, replacing duplicate explicit fixer chains in
    `harness/phase/executor.py`.
  - Added regression tests with custom registrar keywords/classes, telemetry
    providers/delay parameters, table-level PK constraints, and arbitrary record
    fields.
- Added canonical `docs/CODE_QUALITY.md` and `AGENTS.md`, and updated root/subsystem
  docs (`README.md`, `docs/ARCHITECTURE.md`, `docs/HARNESS_DECOUPLING.md`,
  `docs/HARNESS_IMPROVEMENT.md`, `docs/HARNESS_MISTAKES.md`, this plan, review/hardening
  guides, buildchain guides, `docs/tools/REPO_INDEX_SKILL.md`, `docs/tools/README.md`) so
  new agents inherit the generic-harness, compatibility, test, guardrail, and
  documentation standards.

Verification (2026-12-25, code commit `33dd6e2` before doc-only update):

```powershell
& '..\whack-26\.venv\Scripts\python.exe' tools\run_cpu_checks.py
# 642 passed in 59.54s; CPU checks finished in 60.3s rc=0

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_audit_core_safety.py tools\test_audit_runtime_pipeline.py `
  tools\test_audit_twoagent.py -q --no-header -p no:cacheprovider
# 91 passed in 3.08s

& '..\whack-26\.venv\Scripts\python.exe' -m pytest `
  tools\test_probe_scripts.py tools\test_model_failures_aux.py `
  tools\test_model_failures_design.py tools\test_model_failures_proxy.py `
  tools\test_model_failures_twoagent.py -q --no-header -p no:cacheprovider
# 569 passed in 27.73s

& buildchain\gui-venv\Scripts\python.exe -m pytest `
  tools\test_gui.py tools\test_gui_flows.py `
  -q --no-header -p no:cacheprovider -k "config or label or deterministic"
# 1 passed, 65 deselected in 5.29s

& '..\whack-26\.venv\Scripts\python.exe' -c `
  "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations'])"
# True 215 []
```

## Implementation log addendum (2026-12-25, recovery fixes + module-size ratchet)

- Added module-size enforcement to `harness/quality_ratchet.py`:
  `MODULE_LINE_CAP = 1000` applies to new/under-cap harness and facade modules;
  `MODULE_LINE_BASELINE` freezes legacy oversized modules at their recorded
  physical line counts so they cannot grow (only intentionally shrink). Any
  fix that would grow a frozen module must extract helpers into a new focused
  module. `check_ratchet()` now reports `line_counts`, `line_violations`,
  `line_cap`, and `line_baseline` alongside broad-exception counts.
- Recovery hardening implemented and regression-tested:
  - task phase gates collect full failed node sets (`pytest -q -rf
    --no-header`, thread-local context) while direct `run_phase_gate` keeps
    legacy `-q -x`; `batch_regression_reason` compares explicit failed sets;
  - granular repair rollback restores only retry edits and re-gates before
    full attempt rollback, recording sub-batch rollback;
  - find/replace is disabled on paths with find0 from earlier repair attempts
    (`forbid_find_paths`), while immediate corrected retries remain allowed;
  - full-context repair retries plus targeted failure-location excerpts,
    directive/method excerpts for truncated/stalled repairs, and actionable
    rejection hints;
  - planner prompt states supplied phase count/ids and normalized plans are
    aligned to supplied task phases;
  - broad gate/contract fixers require `deterministic_fixers_enabled` via
    registry `gate_scope="opt_in"` / `gate_fixers(opt_in=True)`; offline
    failure replay enables deterministic fixers explicitly;
  - `seed_workspace` atomically reserves run directories and cleans partial
    copies; missing task repo in attempts returns a structured setup failure;
  - task-bundle lint escalates unowned new required targets to errors while
    keeping existing repo files as warnings;
  - `run_phase_gate` narrows its broad exception catch; path grammar default
    and declared-target priority/cap are aligned.
- Frozen legacy oversized modules (documented refactor debt; staged follow-up
  should lower baselines): `harness/phase/executor.py`,
  `harness/analysis.py`, `harness/editing.py`, `harness/gui/widgets.py`,
  `harness/gui/config.py`, `harness/design/stage.py`,
  `harness/prompting/files.py`, `longscope_twoagent.py`, `oracle.py`.
- Second recovery hardening pass (check_plan/find0/fix 4):
  - extracted rejection accounting/strategy state into new small
    `harness/phase/rejection.py` and rollback/safe-preflight helpers into
    `harness/phase/recovery.py` (executor stayed below its frozen baseline);
  - `check_plan` accepts supplied 2-phase tasks while keeping legacy no-phase
    `need >= 3` validation;
  - find0 policy split: policy-disabled rejections never consume the find0
    limit or abort; real anchor misses beyond the limit keep attempts alive and
    keep symbol/whole-file/line-range guidance (including stalled repairs);
  - fixture-shaped/broad fixers are aggressive opt-in and absent from the
    default phase-applied chain; SQLite cache-contract synthesis removed;
  - `_closest_import_name` / `_symbol_match_score` use canonical spelling and
    bounded similarity without role-word or leading-token bonuses;
    `fix_unknown_self_mapping_attribute` is class-scoped and spelling-driven;
    self-attribute repair no longer rewrites constructor args/SQL row keys;
    function-local undefined repair no longer guesses from exception wording;
  - `_infer_default_literal` reads AST keyword calls and requires one unique
    literal; mypy interpreter fallback no longer hardcodes a user path;
  - config/env defaults for deterministic fixers agree (off by default), and
    purity tokens include failure-fixture symbols.

## Implementation log addendum (2026-12-26/27, feature additions + invariant port)

Post-refactor benchmark/design features added and documented before/alongside
the invariant-generator port:

- `harness/design/contract_question_check.py`: quick citation-checked
  check that resolves only clarifying questions explicitly answered by the
  planner's own initial contract; verbatim evidence validation; applies to D1C
  and supervisor questions; fail-closed (`test_contract_question_check.py`).
- `harness/design/semantic_lookup.py` + `buildchain/calibrate_semantic_lookup.py`:
  CPU-only static-embedding lookup for fixed-document clarification answers,
  calibrated cosine cutoff `0.32` on `buildchain/semantic_lookup_calibration.json`
  (41/52 TP, 0/28 FP; model `minishlab/potion-base-8M`), fail-closed fallback.
- `buildchain/design_heldout_answers/H13`–`H24` fixed-document answer oracles
  for ambiguous points; freeze manifest answer hashes updated.
- `harness/design/test_audit.py`: opt-in pre-freeze adversarial test
  audit/revision (`--test-audit` / `DESIGN_HELDOUT_TEST_AUDIT=1`); public
  spec/contract/invariants/generated tests only, citation-filtered findings,
  AST-guarded minimal patches, audit metadata; default off for baseline sweeps
  (`test_test_audit.py`).
- Non-callable contract signature validation in `contract_eval` /
  `design_contract` / benchmark `grade_contract`; prompt guidance against
  invented constant call signatures (`test_contract_signature_noncallable.py`);
  focused H4 repair rounds dropped 1 → 0 and design time 377.5s → 199.3s.
- Blind evaluation mode, test-blind planner/workspace isolation, one-shot
  invariant generation and fail-closed clarification stops (documented in
  `docs/plans/BLIND_EVALUATION_IMPLEMENTATION_PLAN.md`).

### Invariant-generator migration (2026-12-27)

- Split `tools/invariant_tests.py` (1,565 lines, 19 broad handlers) into
  `harness/invariant/`:
  - `config.py` (20 lines) — paths, defaults, timeouts, copy ignores;
  - `prompts.py` (759 lines) — normalization, API card, prompt construction,
    parsing, static AST guards, target file mapping;
  - `execution.py` (811 lines) — pytest/coverage runners, mutation edits,
    parallel generation/repair/validation, reporting, HTTP chat and CLI.
- Moved the 16 `tools/invariant_*.py` support modules into
  `harness/invariant/support/` (largest 696 lines); every moved module
  now has 0 broad `except Exception`/bare handlers.
- Kept legacy compatibility imports:
  - `tools/invariant_tests.py` is a 28-line facade re-exporting the package
    API (supports `import invariant_tests as it` and likely monkeypatch use);
  - each moved support import remains an 11-line shim re-exporting
    `harness.invariant.support.<name>`.
- Updated `tools/test_invariant_tests.py` meta-mutation check to mutate the
  isolated package copy rather than the facade source, preserving the guard.
- Verification:
  - all 38 invariant test modules (`tools/test_invariant*.py`): **179 passed**
    (includes the updated meta-mutation package-copy guard);
  - `tools/run_cpu_checks.py --with-invariants`: **776 passed**;
  - `test_harness_purity.py` + `test_oracle_free_hygiene.py`: **6 passed**;
  - `quality_ratchet.check_ratchet()`: **ok=True, 0 violations, 0 line
    violations**, all new `harness/invariant/**` modules comply with
    1,000-line cap and zero broad-exception baseline;
  - full 24-case blind CPU selftest: **24/24 strict 1.0**.

### Invariant-generator grounding, sizing and conformance (2026-12-28)

- Added source-blind prompt rules and deterministic public-contract API card
  (`harness/invariant/prompts.py`, `harness/invariant/support/contract_card.py`)
  and wired statement-only obligation cards with stable IDs
  (`harness/invariant/support/invariant_contract.py`).
- Added obligation-driven test sizing, AST deduplication and
  parameterized/looped consolidation checks
  (`harness/invariant/support/test_sizing.py`) with no fixed per-invariant cap.
- Added spec-only pre-freeze contract conformance checks
  (`harness/invariant/support/contract_conformance.py`) and fail-closed blind
  integration plus feature switches/report metadata in
  `buildchain/design_heldout_bench.py`.
- Added baseline failure-kind/mutation-basis/conformance/sizing report fields
  and backward-compatible summary aggregates in
  `harness/invariant/execution.py` and `buildchain/design_heldout_bench.py`.
- Added test-blind static-diagnostic recovery
  (`harness/invariant/support/static_recovery.py`) and `parametrize` row-shape
  validation, opt-in via `--invariant-recovery` /
  `DESIGN_HELDOUT_INVARIANT_RECOVERY`; bounded rounds use only public
  contract/AST/gate diagnostics, stop on repeated diagnostics, fail closed on
  exhaustion, and keep `generation_feedback_used=false`/`salvaged_tests=0`.
- Regression suites: `tools/test_invariant_blind_prompt.py`,
  `test_invariant_contract_card.py`, `test_invariant_contract_conformance.py`,
  `test_invariant_test_sizing.py`, `test_invariant_static_recovery.py`, plus
  extensions to contract, invariant, blind-evaluation, heldout-bench and
  hardening tests.
- Details and A/B validation notes live in
  `docs/plans/INVARIANT_GENERATOR_IMPROVEMENT_PLAN.md`.
- Follow-up hardening plan executed (`docs/plans/INVARIANT_RECOVERY_HARDENING_PLAN.md`):
  added pytest collection/schema validation, runtime/environment guards,
  test-quality contradiction/evidence checks, optional public contract
  formula/examples evaluation, protocol-fake conformance, structured
  parametrize rendering, safe contract import normalization, patch-only and
  fresh-regeneration recovery, generic rubric semantic expansion, collection
  failure taxonomy, and opt-in diagnostic-only exhausted evaluation
  (`--evaluate-exhausted-recovery`); reports add `diagnostic_only_*` fields.
  Verification: `run_cpu_checks.py --with-invariants` **856 passed**; blind
  design/evaluation suites **24 passed** including 24/24 blind selftest;
  purity/hygiene/onboarding **11 passed**; ratchet and task linter clean.
- Verification: targeted suite **247 passed**; `run_cpu_checks.py
  --with-invariants` **829 passed**; purity/oracle-hygiene **6 passed**; quality
  ratchet clean; task linter ok; 24/24 blind selftest strict 1.0. Offline gate
  replay on saved blind H1-H24 outputs blocked 4/19 cases (4 tests) with 3 true
  baseline-failing catches and 0 baseline-clean false blocks; live 3-case
  4-combo A/B (H1/H2/H14, jobs `job-8461f51a` + clean full rerun
  `job-fad2f4f6`) reached 0/3, 0/3, 1/3, 1/3 strict passes in order baseline,
  grounding, no_sizing, full; H1 passed strict under no_sizing and full while
  very small-sample planner variance/contract rubric misses dominated H2/H14.
  Live blind static-recovery check (`job-02d7a8f1`): 1/3 strict passes, 0/1
  triggered diagnostics recovered, 1 exhausted fail-closed (H14 malformed
  parametrize rows caught pre-freeze and still unfixable after two static
  (H14 malformed parametrize rows caught pre-freeze and still unfixable after
  two static turns; H2 semantic assertion failures had no static signal).
- Follow-up recovery hardening (`docs/plans/INVARIANT_RECOVERY_HARDENING_PLAN.md`):
  expanded pytest/runtime/test-quality/protocol/public-rule static checks,
  structured parametrize preprocessing, patch-only/fresh fallback recovery,
  generic rubric semantic normalization, collection-vs-import taxonomy, and
  diagnostic-only exhausted evaluation flag; CPU verification **856 passed**
  with **24 passed** blind/design suites and **251 passed** invariant/freeze/
  control suites (H2 focused recovery **1/1 strict** vs one-shot **0/1**). Saved recovery outputs re-scored:
  H14 contract/invariant and H2 invariant rubric now pass; H2 contract still
  fails genuine extra `TypeError` declaration.
- Frozen public rule/example metadata added for 9 deterministic held-out
  contracts (`buildchain/design_heldout_public_rules.py`), verified against
  gold implementations with zero mismatches, prompt guidance added, and
  `design_heldout_freeze.json` deliberately regenerated.
- Expanded live hardening GPU A/B: `job-731cfbb2` full 3-case one-shot
  **1/3 strict** vs recovery **0/3** (diagnostic-only exhausted eval 2; exposed
  stateful-method contradiction, stale-example/formula precedence and long-path
  coverage bugs, all fixed); focused H2 rerun `job-c74daa57` one-shot **0/1**
  vs static recovery **1/1 strict pass** (baseline 18/18, mutation/coverage 1.0,
  public formula/patch/fresh recovery). Final CPU verification **856 passed**.
