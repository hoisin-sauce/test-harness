# `tools/` — entrypoints, compatibility facades, fixers, and tests

Read `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md` from the
repository root before editing anything here. They are the canonical onboarding and engineering
standard; this file is only a layout/command index.

## Layout

- `run_tasks.py`: central CLI for listing kernels/tasks, running task/kernel
  matrices, and restoring checkpoints (see `../TASK_RUN_CLI.md`).
- `longscope_task.py`, `longscope_twoagent.py`, `design.py`, `harness_gui.py`,
  `gui_config.py`, `contract_repair/`: public entrypoints and compatibility
  facades. Preserve legacy import names, monkeypatch points, CLI/env/result
  contracts.
- Repository-root `../../harness/`: maintained package implementation:
  - `config.py`, `context.py`, `compat.py`
  - `runtime/` (server, slots, concurrency, transport)
  - `prompting/` (context, files, prompts, protocol, parsing)
  - `editing.py`, `analysis.py`, `repair/`
  - `phase/` (`runner.py`, `executor.py`)
  - `runner/` (`task_loader.py`, `process.py`, `gates.py`, `attempts.py`,
    `cli.py`, `task_lint.py`, central run CLI/restore modules)
  - `design/`, `gui/` (`config.py`, `controller.py`, `widgets.py`)
  - `quality_ratchet.py` (broad-exception baseline/gate)
- `contract_repair/`: generic evidence-driven fixers by concern module plus
  `registry.py` metadata/order/legacy exports.
- `test_*.py`: regression, contract, integration, audit, probe, GUI, and model
  failure tests. `failure_fixtures/`: replayable failure snapshots.
- `tools/llama.cpp/` is vendored upstream; do not edit it as harness code.
- One-off probe/benchmark/record/write scripts are research artifacts; keep
  task/scenario specifics out of core modules.

## Quality commands (run from repository root)

```powershell
$py = '..\whack-26\.venv\Scripts\python.exe'

# mandatory fast CPU gate (includes purity, ratchet, task linter, etc.)
& $py tools\run_cpu_checks.py

# invariant-generator CPU tests through the central runner CLI
& $py tools\run_tasks.py invariants
& $py tools\run_tasks.py invariants --with-core -k guard

# focused guardrails
& $py -m pytest tools\test_harness_purity.py -q
& $py -m pytest tools\test_onboarding_docs.py -q
& $py -c "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations']); assert r['ok']"
& $py harness\runner\task_lint.py

# model-free task/kernel orientation (see ../TASK_RUN_CLI.md)
& $py tools\run_tasks.py list
& $py tools\run_tasks.py run --kernel <build-name|path> --tasks <task-id> --dry-run
```

Additional audit/probe/model-failure suites and PySide6 GUI suites (via
`buildchain\gui-venv\Scripts\python.exe`) are listed in `docs/CODE_QUALITY.md` §3.2.
Use `gpuq` for any GPU/model/serving work. Every observed failure needs a
focused regression test, and docs must be updated when behavior, architecture,
workflow, or guardrails change.
