# AGENTS.md — agent instructions for whack-arch

**Read this first, then `CODE_QUALITY.md` (canonical quality standard and
exact commands) before editing anything.**

Repository root: `Z:\ivy-harness\research\bench\whack-arch`

## Required quality bar for every agent

1. **Keep the harness generic.** Never put task/scenario ids, repo/package
   names, domain symbols, table/column names, prompt examples, default strings,
   near-task-specific heuristics, or comments in core `tools/` code. Generic
   repair must derive specifics from visible tests, preflight/oracle evidence,
   or workspace AST/SQL. Task data stays under `buildchain/longscope/<task>/`;
   task-side `harness_plugin.py` hooks/metadata are forbidden.
2. **Preserve compatibility and contracts.** Keep CLI flags, `HARNESS_*`
   env names/defaults, result/events/journal schemas, task bundle layout,
   legacy import names, facades, and monkeypatch behavior working.
3. **Add regression tests for every bug/failure.** Tests must fail before and
   pass after; don't weaken/delete/skip assertions, security checks, hidden-test
   isolation, or provenance to get green.
4. **Don't add broad exception handlers (`except Exception`/bare) or grow
   oversized modules.** `harness/quality_ratchet.py` enforces per-module
   exception baselines and module size (new/under-cap modules <= 1,000 physical
   lines; frozen legacy over-cap modules may not grow). Catch specific
   exceptions and extract new helpers into small modules; update a baseline
   only when intentionally lowering it.
5. **Follow the package architecture.** New code goes into `harness/<area>/`
   or `tools/contract_repair/`; top-level modules are compatibility facades.
   Avoid new monoliths/functions >~200 lines, keep config in
   `harness/config.py`, pass state via `RunContext`/`PhaseContext`, and keep GUI
   widgets separate from controller/config logic.
6. **Register fixers centrally.** Fixer metadata/ordering/log labels live in
   `contract_repair/registry.py` (`phase_applied_fixers()`), not hardcoded
   chains in `harness/phase/executor.py`. Preserve legacy exports.
7. **Fail closed and keep provenance.** Missing tests, hidden leakage, path
   escapes, tamper, unverified outcomes, oracle/corpus errors must fail or be
   surfaced clearly; record `harness_authored` edits/stubs and keep `ok`/outcome
   consistent.
8. **GPU/concurrency discipline.** Use `gpuq` for any GPU/model/serving work;
   CPU tests and red/reference checks are model-free. One writer per shared
   file; don't overwrite unrelated work; don't change the task set during a
   queued/running sweep.
9. **Documentation is part of done.** Update the relevant docs when behavior,
   architecture, workflow, or guardrails change; append lessons to
   `HARNESS_MISTAKES.md`. Keep docs examples generic and commands current.

## Required verification before finishing

From the repository root using the task venv:

```powershell
$py = '..\whack-26\.venv\Scripts\python.exe'
& $py tools\run_cpu_checks.py
```

Also keep these green:

```powershell
& $py -m pytest tools\test_harness_purity.py -q
& $py -c "import sys; sys.path.insert(0,'tools'); from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations']); assert r['ok']"
& $py harness\runner\task_lint.py
```

For runner/phase/analysis/prompting/runtime/repair changes, run the audit and
probe/model-failure suites listed in `CODE_QUALITY.md` §3.2. GUI changes must
use `buildchain\gui-venv\Scripts\python.exe` and the GUI suites. Task-bundle
changes need `task_lint.py` plus model-free red/reference checks. Live
GPU/model work must go through `gpuq`.

## Operating rules

- Read current files/docs before editing; never overwrite unrelated work or
  commit concurrent changes you did not make.
- Check `HARNESS_REFACTOR_PLAN.md` for the current package layout and deferred
  work (the invariant-generator port is intentionally deferred until user
  requests it).
- Single-writer files: `tools/longscope_task.py` and
  `tools/longscope_twoagent.py`; serialize edits and use read-only reviewers.
- Every observed failure needs a focused regression test; reproduce offline on
  CPU before GPU/checkpoint-resume work; record mistakes in
  `HARNESS_MISTAKES.md`.
- Never bypass the shared GPU scheduler; check `gpuq status`, use
  `gpuq run/submit` and notifications rather than polling or squatting on a GPU.
- Update docs with code changes; if a doc and the code disagree, fix the doc
  (or code) in the same change.

## Where to read next

1. `CODE_QUALITY.md` — canonical standard, architecture map, quality gates,
   checklists, definition of done.
2. `HARNESS_DECOUPLING.md` — purity/generic harness rule.
3. `HARNESS_IMPROVEMENT.md` — failure classes, offline replay, repair workflow.
4. `HARNESS_MISTAKES.md` — past mistakes and derived rules.
5. `HARNESS_REFACTOR_PLAN.md` — layout, completed phases, verification history.
6. `ARCHITECTURE.md` / `README.md` — system context and doc map.
7. `buildchain/LONG_SCOPE_PLANNING.md`, `buildchain/GS_TASKS_DESIGN.md`,
   `buildchain/DESIGN_CONTRACT_CODESIGN.md`, `buildchain/GUI_TEST_SUITE.md`,
   `tools/REPO_INDEX_SKILL.md` — subsystem/task authoring notes.
8. `TASK_RUN_CLI.md` — central task/kernel/restore CLI usage and output layout.
9. `HARNESS_ADAPTER_REMOVAL.md` — legacy adapter inventory and removal plan.
