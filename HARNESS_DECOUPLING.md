# Harness decoupling rule

See `HARNESS_MISTAKES.md` for a running log of past harness design mistakes and
the rules derived from them, and `HARNESS_IMPROVEMENT.md` for the failure
classification/replay/verification workflow.

Core harness code must stay generic and must not reference benchmark/test
scenarios directly. Only generic harness changes are allowed; task-specific
fixes are not permitted anywhere in the harness or as task-side plugins.

## Rule

Core harness modules (the runtime/GUI entrypoints under `tools/` and the local
modules they import, including `tools/harness/` subpackages, `longscope_task.py`,
`longscope_twoagent.py`, `gui_config.py`, `harness_gui.py`, `design.py`,
`oracle.py`, `mutation.py`, `run_all_e2e_tasks.py`, `workspace_guard.py`, etc.)
must not contain:

- task/scenario ids (`buildchain/longscope/<task>` directory names),
- scenario-specific repository/package names,
- scenario-specific domain symbols/classes/tables/test names,
- scenario-specific deterministic repair rules.

Task data under `buildchain/longscope/<task>/` (metadata, visible/hidden tests,
relations, corpus, reference implementation) is input to the harness, not a
place for harness fixes. In particular there must be no per-task
`harness_plugin.py` hooks or `harness_plugin` metadata; deterministic repair
logic must be generic and live in `tools/`.

Benchmark/dev probe scripts and tests may reference scenarios; they are not
part of the core harness import graph.

## Enforcement

`tools/test_harness_purity.py` discovers the core harness modules from the
runtime entrypoints and fails if any of them mentions a task id or
scenario-specific symbol. It also fails if any task directory configures or
ships a task-specific `harness_plugin`. The legacy task-plugin loader was
removed from `longscope_twoagent.py` in the phase 7 refactor cleanup. Run it
with the normal tools test suite:

```powershell
python -m pytest tools/test_harness_purity.py -q
```
