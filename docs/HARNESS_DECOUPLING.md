# Harness decoupling rule

**Start with `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` for the
quickstart, full engineering standard, and required quality gates.** See
`docs/HARNESS_MISTAKES.md` for past mistakes and derived rules,
`docs/HARNESS_IMPROVEMENT.md` for the failure classification/replay/verification
workflow, `docs/TASK_RUN_CLI.md` for running/restoring tasks, and
`docs/plans/HARNESS_REFACTOR_PLAN.md` for layout history.

## Rule

Core harness modules (the maintained implementation under repository-root
`harness/`, plus relevant `tools/` entrypoints and support/facade modules they
import, including `contract_repair/`, `longscope_task.py`,
`longscope_twoagent.py`, `gui_config.py`, `harness_gui.py`, `design.py`,
`oracle.py`, `mutation.py`, `run_all_e2e_tasks.py`, `workspace_guard.py`, etc.)
must stay generic and must not contain:

- task/scenario ids (`buildchain/longscope/<task>` directory names),
- scenario-specific repository/package names,
- scenario-specific domain symbols/classes/tables/test names,
- scenario-specific deterministic repair rules,
- near-task-specific heuristics, literals, defaults, comments, docstrings, or
  prompt examples that encode a particular scenario's nouns (for example a
  particular class suffix, keyword parameter name, SQL table/column name,
  default invariant, or adapter/retry example),
- hardcoded per-fixer call chains or scenario ordering in phase/runner code
  (centralize fixer metadata/order in `contract_repair/registry.py`).

Only generic harness changes are allowed; task-specific fixes are not permitted
anywhere in the harness or as task-side plugins.

### Generic repair requirements

Deterministic repair/fixers must derive specifics from the workspace and
evidence, not from benchmark memory:

- infer names/keywords/fields/columns/targets from AST, SQL/DDL, visible tests,
  preflight errors, or oracle evidence;
- keep report/action schemas and legacy exports compatible unless an explicit
  tested change requires otherwise;
- register fixers in `tools/contract_repair/registry.py` with parameter names,
  attempt keys, log labels, and phase ordering (`phase_applied_fixers()`);
- add regression tests using deliberately different names/kinds so a fixer is
  proven generic, not only matched to one fixture.

Task data under `buildchain/longscope/<task>/` (metadata, visible/hidden tests,
relations, corpus, reference implementation) is input to the harness, not a
place for harness fixes. In particular there must be no per-task
`harness_plugin.py` hooks or `harness_plugin` metadata; deterministic repair
logic must be generic and live in the maintained harness/tools packages (for
fixers, `tools/contract_repair/`).

Benchmark/dev probe scripts and tests may reference scenarios; they are not
part of the core harness import graph. Prompt/example text in core modules must
also stay scenario-free.

## Enforcement

`tools/test_harness_purity.py` discovers the core harness modules from the
runtime entrypoints and fails if any of them mentions a task id or
scenario-specific symbol. It also fails if any task directory configures or
ships a task-specific `harness_plugin`. The legacy task-plugin loader was
removed from `longscope_twoagent.py` in the phase 7 refactor cleanup. Also run
the broad-exception ratchet, task-bundle linter, and full CPU gate:

```powershell
$py = '..\whack-26\.venv\Scripts\python.exe'

# core purity + generic-harness guard
& $py -m pytest tools\test_harness_purity.py -q

# broad-exception ratchet (must report ok=True, no violations)
& $py -c "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations']); assert r['ok']"

# task bundle lint (all bundles must be ok with no errors)
& $py harness\runner\task_lint.py

# required fast CPU suite
& $py tools\run_cpu_checks.py
```

Additional review (because the purity test catches explicit tokens, not every
near-specific heuristic): inspect every diff to core prompt/analysis/fixer code
for hardcoded scenario nouns, defaults, comments, and examples; prefer a
workspace-derived parameter or evidence lookup. Record new lessons in
`docs/HARNESS_MISTAKES.md` and update `docs/CODE_QUALITY.md` when the standard changes.
