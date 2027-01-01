# AGENTS.md — agent instructions for test-harness

**Read `docs/ONBOARDING.md` first for the quickstart and documentation map, then
`docs/CODE_QUALITY.md` (canonical quality standard and exact commands) before editing
anything.**

Repository root (local checkout): `Z:\ivy-harness\research\bench\whack-arch`  
GitHub repository: `https://github.com/hoisin-sauce/test-harness`

## Required quality bar for every agent

1. **Keep the harness generic.** Never put task/scenario ids, repo/package
   names, domain symbols, table/column names, prompt examples, default strings,
   near-task-specific heuristics, or comments in core `harness/` or maintained
   `tools/` code. Generic repair must derive specifics from visible tests,
   preflight/oracle evidence, or workspace AST/SQL. Task data stays under
   `buildchain/longscope/<task>/`; task-side `harness_plugin.py` hooks/metadata
   are forbidden.
2. **Never introduce fixes tailored to the shape of a specific evaluation
   example.** Generic harness changes must derive obligations, predicates,
   partitions, prompts, and witnesses from explicit public contract fields,
   AST/semantic structure, or general mathematical/programming properties. Do
   not hardcode held-out IDs, package/symbol names, fixture wording, sample
   values, observed test snippets, or required witness shapes/counts (for
   example a specific graph fan-in, normalization-axis list, cancellation
   shape, separator pattern, or lambda/raises snippet) unless that exact
   requirement is explicitly stated by the public contract/structured rule.
   Treat unparseable or ambiguous prose as advisory/unmodeled rather than
   inventing a hard blocker. Every new heuristic needs rename/paraphrase
   invariance tests and negative controls proving unrelated generic clauses do
   not trigger it; audit PRs for fixture-shaped tailoring before running A/B
   sweeps.
3. **Preserve compatibility and contracts.** Keep CLI flags, `HARNESS_*`
   env names/defaults, result/events/journal schemas, task bundle layout,
   legacy import names, facades, and monkeypatch behavior working.
4. **Add regression tests for every bug/failure.** Tests must fail before and
   pass after; don't weaken/delete/skip assertions, security checks, hidden-test
   isolation, or provenance to get green.
5. **Don't add broad exception handlers (`except Exception`/bare) or grow
   oversized modules.** `harness/quality_ratchet.py` enforces per-module
   exception baselines and module size (new/under-cap modules <= 1,000 physical
   lines; frozen legacy over-cap modules may not grow). Catch specific
   exceptions and extract new helpers into small modules; update a baseline
   only when intentionally lowering it.
6. **Follow the package architecture.** New code goes into `harness/<area>/`
   or `tools/contract_repair/`; top-level modules are compatibility facades.
   Avoid new monoliths/functions >~200 lines, keep config in
   `harness/config.py`, pass state via `RunContext`/`PhaseContext`, and keep GUI
   widgets separate from controller/config logic.
7. **Register fixers centrally.** Fixer metadata/ordering/log labels live in
   `contract_repair/registry.py` (`phase_applied_fixers()`), not hardcoded
   chains in `harness/phase/executor.py`. Preserve legacy exports.
8. **Fail closed and keep provenance.** Missing tests, hidden leakage, path
   escapes, tamper, unverified outcomes, oracle/corpus errors must fail or be
   surfaced clearly; record `harness_authored` edits/stubs and keep `ok`/outcome
   consistent.
9. **GPU/concurrency discipline.** Use `gpuq` for any GPU/model/serving work;
   CPU tests and red/reference checks are model-free. One writer per shared
   file; don't overwrite unrelated work; don't change the task set during a
   queued/running sweep.
10. **Commit before GPU work.** Before submitting or launching any GPU/model
    work (`gpuq run/submit`), inspect `git status`, commit the current runnable
    repository version (including all intended code, prompt, fixture, and doc
    changes; preserve unrelated dirty work rather than blindly sweeping it into
    a commit), and record the resulting commit hash with the job/run notes or
    name. Never start GPU work from an uncommitted/dirty working tree without
    an explicit recorded reason; do not modify committed inputs while a sweep
    is queued or running. If the repository cannot be committed cleanly, stop
    and report the blocker instead of running an ambiguous version.
11. **Documentation is part of done.** Update the relevant docs when behavior,
    architecture, workflow, or guardrails change; append lessons to
    `docs/HARNESS_MISTAKES.md`. Keep docs examples generic and commands current.

## Required verification before finishing

From the repository root using the task venv:

```powershell
$py = '..\whack-26\.venv\Scripts\python.exe'
& $py tools\run_cpu_checks.py
```

Also keep these green:

```powershell
& $py -m pytest tools\test_harness_purity.py -q
& $py -c "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations'], r['line_violations']); assert r['ok']"
& $py harness\runner\task_lint.py
```

For runner/phase/analysis/prompting/runtime/repair changes, run the audit and
probe/model-failure suites listed in `docs/CODE_QUALITY.md` §3.2. GUI changes must
use `buildchain\gui-venv\Scripts\python.exe` and the GUI suites. Task-bundle
changes need `task_lint.py` plus model-free red/reference checks. Live
GPU/model work must go through `gpuq`.

## Operating rules

- Read current files/docs and inspect `git status` before editing; never
  overwrite unrelated work or commit concurrent changes you did not make.
- Start new work from `docs/ONBOARDING.md` / `docs/CODE_QUALITY.md`. Treat
  `docs/plans/` and the hardening/review plans as history/background, not as
  permission to reintroduce old one-off scripts or stale paths.
- Use `tools/run_tasks.py` for fresh task/kernel runs and historical restores
  (see `docs/TASK_RUN_CLI.md`); top-level `tools/` facades remain compatibility
  surfaces, with remaining cleanup tracked in `docs/HARNESS_ADAPTER_REMOVAL.md`.
- Single-writer files: `tools/longscope_task.py` and
  `tools/longscope_twoagent.py`; serialize edits and use read-only reviewers.
- Every observed failure needs a focused regression test; reproduce offline on
  CPU before GPU/checkpoint-resume work; record mistakes in
  `docs/HARNESS_MISTAKES.md`.
- Never bypass the shared GPU scheduler; check `gpuq status`, use
  `gpuq run/submit` and notifications rather than polling or squatting on a GPU.
- Before any GPU/model submission, commit the current runnable repo version and
  record its commit hash with the job notes; review `git status` first so
  unrelated work is handled deliberately rather than silently committed or lost.
- Update docs with code changes; if a doc and the code disagree, fix the doc
  (or code) in the same change.

## Where to read next

1. `docs/ONBOARDING.md` — quickstart, environment, workflow, documentation map.
2. `docs/CODE_QUALITY.md` — canonical standard, architecture map, quality gates,
   checklists, definition of done.
3. `docs/TASK_RUN_CLI.md` — central task/kernel/restore CLI usage and output layout.
4. `docs/HARNESS_DECOUPLING.md` — purity/generic harness rule.
5. `docs/HARNESS_IMPROVEMENT.md` — failure classes, offline replay, repair workflow.
6. `docs/HARNESS_MISTAKES.md` — past mistakes and derived rules.
7. `docs/HARNESS_ADAPTER_REMOVAL.md` — legacy adapter inventory and removal plan.
8. `docs/plans/HARNESS_REFACTOR_PLAN.md`, `docs/ARCHITECTURE.md`, `README.md`,
   `docs/tools/README.md` — layout/history/context (not rules).
9. `docs/plans/` — grouped planning, remediation, hardening, kernel, and
   research archive, including `docs/plans/LONG_SCOPE_PLANNING.md`; plus
   subsystem authoring notes at `docs/GS_TASKS_DESIGN.md`,
   `docs/DESIGN_CONTRACT_CODESIGN.md`, `docs/GUI_DESIGN.md`,
   `docs/GUI_TEST_SUITE.md`, and `docs/tools/REPO_INDEX_SKILL.md`.
