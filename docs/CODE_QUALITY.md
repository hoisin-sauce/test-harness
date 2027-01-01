# Code quality standard (required for all repository agents)

This is the canonical engineering-quality contract for `test-harness`. Read
`docs/ONBOARDING.md` first for the quickstart and documentation map, then this file
before changing code, tests, task bundles, prompts, GUI/design code, or docs.
`AGENTS.md` is the short entrypoint checklist; this file defines the standard
and the exact quality gates.

## 1. Non-negotiable rules

1. **The harness is generic.** Core harness code under repository-root
   `harness/` and maintained `tools/` modules must never contain task/scenario
   ids, repository/package names, domain symbols, SQL table/column names,
   prompt examples, default strings, comments, or near-task-specific heuristics
   tied to a benchmark scenario. Task data lives only under
   `buildchain/longscope/<task>/`.
   - Task-side `harness_plugin.py` hooks or `harness_plugin` metadata are
     forbidden.
   - Deterministic repair code must derive names, columns, keywords, fields,
     and targets from visible tests, preflight/oracle evidence, or workspace
     AST/SQL. It must not hardcode a scenario's nouns.
   - "Near-specific" matters: generic-named functions with hardcoded literals
     such as a particular class suffix, keyword name, column name, table name,
     default invariant, or prompt example still violate the standard. Add
     regression tests using deliberately different names/kinds so the generic
     behavior is proven.
2. **Preserve external contracts unless the task explicitly changes them.**
   Keep CLI flags/exit codes, `HARNESS_*` env names/defaults/precedence,
   result/summary/events/journal schemas, task bundle layout, legacy import
   names, monkeypatch points, and compatibility facades working. Prefer thin
   facades over breaking callers.
3. **All tests must stay green; failures require regression tests.**
   Every observed bug/failure gets a focused regression test that fails before
   the fix and passes after. Do not delete/skip/weaken tests, security checks,
   hidden-test isolation, or assertions to make a run pass.
4. **No new broad exception handlers or module growth in maintained harness
   code.** Catch specific exception types. The maintainability ratchet in
   `harness/quality_ratchet.py` must stay green: per-module broad
   `except Exception` / `BaseException` / bare-handler counts may only fall
   (new harness modules start at zero), and physical module line counts are
   enforced separately (see rule 5). Only lower baseline numbers when
   intentionally refactoring.
5. **Keep architecture modular and layered.**
   - New harness code belongs in the appropriate `harness/` package
     (`runtime`, `prompting`, `editing`, `analysis`, `repair`, `phase`,
     `runner`, `gui`, `design`) or `tools/contract_repair/`.
   - Legacy top-level modules (`tools/longscope_twoagent.py`,
     `tools/longscope_task.py`, `tools/design.py`, `tools/harness_gui.py`,
     `tools/gui_config.py`, `contract_repair`) are compatibility facades, not a
     home for new monoliths.
   - Avoid adding functions/modules that recreate multi-thousand-line
     orchestration blocks; target new modules <= ~1,000 lines and
     orchestration functions <= ~200 lines.
   - Module-size enforcement is automatic in `quality_ratchet.py`: new or
     under-cap modules may not exceed `MODULE_LINE_CAP` (1,000 physical lines),
     and legacy modules recorded in `MODULE_LINE_BASELINE` are frozen (they may
     shrink, never grow). If a fix would grow a frozen/over-cap module, extract
     the new logic into a new focused module. Staged refactoring of the
     remaining legacy monoliths should lower the frozen baselines over time.
   - Configuration reads belong in `harness/config.py`; pass explicit
     state through `RunContext` / `RunState` / `PhaseContext` instead of new
     scattered globals or hardcoded machine roots.
   - GUI widgets stay separated from controller/config/service logic; core
     modules stay importable without PySide6.
6. **Centralize fixer metadata and ordering.** Add fixers to
   `tools/contract_repair/` concern modules and register them in
   `tools/contract_repair/registry.py`. Phase preflight ordering, attempt
   record keys, and log labels live in registry metadata
   (`phase_applied_fixers()`); do not hardcode per-fixer call chains in
   `harness/phase/executor.py`. Preserve legacy exports and `run_named_fixers`
   parameter binding.
7. **Fail closed and keep provenance honest.** Missing/empty tests, hidden
   leakage, path escapes, tamper, unverified results, oracle/corpus errors, and
   unavailable tools must fail or surface as structured failures, never as
   silent success. Record `harness_authored` provenance for every
   harness-authored edit/stub and keep outcome/`ok` consistent.
8. **Respect concurrency and GPU rules.**
   - One writer per shared file; never overwrite unrelated work.
   - Do not modify the task set while a full sweep is queued/running.
   - Do GPU/model/serving work only through the local `gpuq` scheduler; CPU
     tests and red/reference checks do not need the GPU.
9. **Documentation is part of done.** Behavior, architecture, workflow, and
   guardrail changes must update the relevant docs in the same change. Log
   recurring design mistakes/lessons in `docs/HARNESS_MISTAKES.md`. Never let docs
   drift stale or imply task-specific workarounds are acceptable.

## 2. Architecture and modularity map

```text
repository root/
├─ docs/ONBOARDING.md, AGENTS.md, docs/CODE_QUALITY.md, docs/TASK_RUN_CLI.md
├─ harness/                      # maintained package implementation
│  ├─ config.py, context.py, compat.py, editing.py, analysis.py
│  ├─ runtime/                   # server, slots, concurrency, transport
│  ├─ prompting/                 # context, files, prompts, protocol, parsing
│  ├─ repair/                    # strategies, prompts, prefetch, stubs
│  ├─ phase/                     # runner.py, executor.py, stage loop
│  ├─ runner/                    # task_loader, process, gates, attempts, cli,
│  │                             # task_lint, central run/restore modules
│  ├─ design/, gui/, invariant/
│  └─ quality_ratchet.py         # broad-exception + module-size ratchet
├─ tools/
│  ├─ run_tasks.py               # central task/kernel/restore CLI
│  ├─ longscope_task.py          # lower-level CLI/task runner facade
│  ├─ longscope_twoagent.py      # compatibility facade over harness packages
│  ├─ contract_repair/           # generic repair fixers + registry metadata
│  ├─ test_*.py                  # regression/contract/integration tests
│  └─ failure_fixtures/          # replayable failure fixtures
└─ buildchain/longscope/<task>/  # task data only: task.json, tests, relations, corpus
```

Rules for changes:

- **Prompts and examples:** generic wording only. Do not embed a scenario's
  adapter names, SQL schema names, or example classes. Describe the general
  contract and let repo context supply specifics.
- **Heuristics:** derive from AST/SQL/evidence/visible-test declarations.
  Examples: infer a registrar's keyword parameter from its signature, infer a
  model's field from usage, infer table columns from DDL + primary keys, infer
  target class from public method structure — never assume a scenario word.
- **Compatibility:** when extracting code from a facade, keep the old import
  names and monkeypatch behavior via `harness/compat.py` proxies/facades and add
  a refactor regression test. Do not remove legacy aliases without migrating all
  callers and documenting it.
- **Task bundles:** new task data belongs under `buildchain/longscope/<task>/`
  (or staging per current sweep policy) and must pass
  `harness/runner/task_lint.py`. No task-specific code in core harness or
  maintained `tools/` modules.
- **Running tasks/kernels/restores:** use `tools/run_tasks.py` (see
  `docs/TASK_RUN_CLI.md`); do not add one-off scripts with hardcoded kernel paths or
  env combinations. Legacy wrappers remain compatibility surfaces only.
- **Legacy facades:** `docs/HARNESS_ADAPTER_REMOVAL.md` tracks what still needs
  migrating out of `tools/` before adapters can be removed.
- **Invariant generator:** migrated 2026-12-27 into
  `harness/invariant/` (`config.py`, `prompts.py`, `execution.py`) with
  `harness/invariant/support/` for the 16 support helpers; legacy
  `tools/invariant*.py` imports remain thin compatibility facades. Follow the
  same quality, facade, purity, ratchet, and regression-test rules for future
  changes.

## 3. Required quality gates

Run from the repository root:
`Z:\ivy-harness\research\bench\whack-arch`.

CPU Python (used for the fast quality gate):

```powershell
$py = '..\whack-26\.venv\Scripts\python.exe'
```

Model-free orientation commands:

```powershell
& $py tools\run_tasks.py list
& $py tools\run_tasks.py run --kernel <build-name|path> --tasks <task-id> --dry-run
```

### 3.1 Mandatory fast gate (run before finishing any code/doc change)

```powershell
& $py tools\run_cpu_checks.py
```

This runs the core model-free CPU suite, including purity, hardening, edit
guards, gates, failure replay, oracle, contract repair, task runner, harness
repairs/core, support modules, CLI scripts, and refactor/ratchet/task-linter
tests. A green run is the minimum acceptance gate for harness changes.

Individual guardrails (run these directly when focusing/debugging, and always
keep them green):

```powershell
# Core purity: no scenario ids/symbols in the harness import graph, no task plugins
& $py -m pytest tools\test_harness_purity.py -q

# Maintainability ratchet (broad-exception counts + module size; must be ok)
& $py -c "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations'], r['line_violations'], r['line_cap']); assert r['ok']"

# Task bundle schema/asset/relation/corpus linter
& $py harness\runner\task_lint.py
```

### 3.2 Additional suites for relevant changes

Run the closest relevant audit/probe/model-failure suites after touching the
runner, phase executor, analysis, prompting, runtime, or repair code:

```powershell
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

GUI changes require the GUI venv (never run PySide6 tests from the CPU venv):

```powershell
& buildchain\gui-venv\Scripts\python.exe -m pytest `
  tools\test_gui.py tools\test_gui_flows.py tools\test_docs_gui_extra.py `
  tools\test_audit_design_gui.py tools\test_design_oracle_gui_extra.py `
  -q --no-header -p no:cacheprovider
```

For task-bundle changes, also run model-free red/reference verification for the
touched bundle(s) using the task's configured repo/Python, and confirm no
running/queued sweep can be altered. For model/live behavior, use the `gpuq`
scheduler and follow the offline replay / checkpoint-resume workflow before a
full sweep.

### 3.3 Expected status / ratchet discipline

- `tools/run_cpu_checks.py` must pass `rc=0` with no collection errors. Do not
  add new failures to the suite; if a new test file is added for a core guard,
  register it in `tools/run_cpu_checks.py`.
- `test_harness_purity.py` must pass; note it catches explicit scenario tokens,
  not every near-specific heuristic. Review diffs for hardcoded domain words,
  defaults, prompt examples, and comments too.
- `quality_ratchet.py` violations must be empty. Existing baseline entries may
  only be lowered (update `BROAD_EXCEPT_BASELINE` when intentionally lowering);
  never raise a baseline or add a new broad handler. New modules start at 0.
- `task_lint.py` must report all existing bundles ok (`ok: true`, `errors: []`).
- Docs-only changes should still keep code/doc references valid; run the fast
  CPU gate when practical so stale assertions are caught.

## 4. Change-type checklists

### Adding or changing a generic fixer

1. Define it in the appropriate `tools/contract_repair/` concern module.
2. Keep it evidence-driven; no task names/columns/keywords/defaults.
3. Register it with `FixerSpec` metadata in `registry.py` (params, group,
   `attempt_key`, `log_label`, and `phase_scope` when it runs over applied phase
   paths); use `phase_applied_fixers()` ordering rather than hardcoded executor
   chains.
4. Preserve legacy exports in `contract_repair/__init__.py` and existing
   action/report schemas unless intentionally changed with tests/docs.
5. Add a focused regression test that uses non-scenario names/kinds and proves
   idempotency, compile validity, and (when practical) runtime behavior.
6. Update docs (`docs/HARNESS_DECOUPLING.md`, `docs/HARNESS_IMPROVEMENT.md`,
   `docs/HARNESS_MISTAKES.md`) when the rule or workflow changes.

### Changing prompts/context/analysis heuristics

- Remove/avoid task-shaped examples and literal domain nouns; describe the
  general contract and let the workspace provide specifics.
- Add regression tests that run against arbitrary/generic names, not only the
  fixture that originally triggered the change.
- Keep compatibility behavior for existing tests and monkeypatches.
- Run `run_cpu_checks.py` plus relevant audit/probe suites.

### Changing architecture / refactoring

- Preserve behavior and legacy API facades; add characterization/refactor
  tests.
- Keep functions and modules bounded; avoid moving complexity into another
  monolith.
- Update `docs/ARCHITECTURE.md`, `README.md`, `docs/plans/HARNESS_REFACTOR_PLAN.md`, and
  `docs/CODE_QUALITY.md` if layout/rules changed.
- Run fast CPU gate + relevant audit/probe/GUI suites and record exact results.

### Documentation-only changes

- Keep historical logs/log addendums accurate; do not rewrite prior evidence.
- Ensure new-agent guidance points to `docs/ONBOARDING.md` + `AGENTS.md` +
  `docs/CODE_QUALITY.md` and the exact current commands.
- Check links/paths and remove stale claims about layout/verification commands.
- Prefer updating the canonical doc and linking it from companion docs rather
  than duplicating contradictory rules.

## 5. Review checklist (author and reviewer)

- [ ] Is the change generic, with no task/scenario specifics in core code,
      prompts, defaults, comments, docstrings, or tests intended for core?
- [ ] Does it preserve CLI/env/result/journal/task schemas and compatibility
      facades/monkeypatch behavior?
- [ ] Are new code paths covered by regression tests that fail before/pass after?
- [ ] No new broad exception handlers; ratchet still green?
- [ ] New fixers registered with metadata/order, not hardcoded in executor?
- [ ] Config/state passed through `HarnessConfig` / `RunContext` / `PhaseContext`
      rather than new global/hardcoded root?
- [ ] Fail-closed/provenance/security behavior preserved and tested?
- [ ] Docs and `docs/HARNESS_MISTAKES.md` updated when behavior/workflow/lesson changes?
- [ ] Required quality gates run and results recorded?
- [ ] Unrelated working-tree changes left untouched and not committed?

## 6. Definition of done

A change is done only when:

1. Behavior is correct and generic, with focused regression coverage.
2. `tools/run_cpu_checks.py` passes (plus relevant audit/probe/GUI suites and
   task-bundle lint/red/reference checks where applicable).
3. Purity and broad-exception ratchet guardrails are green.
4. Compatibility facades and external contracts remain intact.
5. Documentation is updated (including this standard or `docs/HARNESS_MISTAKES.md`
   when the standard/lesson changes).
6. Verification commands/results and changed files are reported.

## 7. Canonical reading order for new agents

1. `docs/ONBOARDING.md` — quickstart, environment, workflow, documentation map.
2. `AGENTS.md` — short entrypoint checklist and operating rules.
3. `docs/CODE_QUALITY.md` — this standard and exact quality gates.
4. `docs/TASK_RUN_CLI.md` — central task/kernel/restore CLI and output layout.
5. `docs/HARNESS_DECOUPLING.md` — purity/generic-harness rule.
6. `docs/HARNESS_IMPROVEMENT.md` — failure classification, offline replay, workflow.
7. `docs/HARNESS_MISTAKES.md` — past mistakes and derived rules.
8. `docs/HARNESS_ADAPTER_REMOVAL.md` — legacy adapter inventory and cleanup plan.
9. `README.md`, `docs/ARCHITECTURE.md`, `docs/plans/HARNESS_REFACTOR_PLAN.md`, `docs/tools/README.md`
   — system context, layout history, and tool index (background; rules in this
   file win).
10. `docs/plans/LONG_SCOPE_PLANNING.md`, `docs/GS_TASKS_DESIGN.md`,
    `docs/DESIGN_CONTRACT_CODESIGN.md`, `docs/GUI_DESIGN.md`,
    `docs/GUI_TEST_SUITE.md`, `docs/tools/REPO_INDEX_SKILL.md` — subsystem
    authoring notes; all inherit the rules above.
11. Historical/research-only docs (`docs/plans/HARNESS_HARDENING_PLAN.md`,
    `docs/plans/HARNESS_REVIEW_AGENT_INSTRUCTIONS.md`, `docs/plans/PROFILE.md`, `docs/plans/MODELS.md`,
    `docs/plans/RESULTS.md`, `docs/plans/PLAN.md`, `docs/plans/STQ_PORT.md`, `docs/plans/ADVICE_VALIDATION.md`, Hadrian
    reviews) — evidence/background, not current operating instructions.
