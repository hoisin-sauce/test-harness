# Central task-run CLI

`tools/run_tasks.py` is the single entrypoint for running, listing, and
restoring longscope task runs with an explicit kernel build. Start onboarding
with `docs/ONBOARDING.md`, `AGENTS.md`, and `docs/CODE_QUALITY.md`; this page is the task
run/restore reference. It wraps the backend in
`harness/runner/{batch,batch_cli,kernels,profiles,restore_points}.py`.

## Commands

```text
python tools/run_tasks.py list
python tools/run_tasks.py list --restore-from <run-dir-or-journal>
python tools/run_tasks.py invariants
python tools/run_tasks.py invariants --with-core -k guard
python tools/run_tasks.py run --kernel <build-name|path> --tasks <ids|glob|all>
python tools/run_tasks.py resume --restore-from <run-dir|journal|result> \
    --tasks <id> --restore-at phase:<id>:gate --kernel <build-name|path>
```

### Invariant CPU tests

`tools/run_tasks.py invariants` runs the invariant-generator CPU test suite
(no kernel or GPU needed) through `tools/run_cpu_checks.py --invariants-only`.
It supports:

- `--with-core` — include the required core CPU checks too
  (`run_cpu_checks.py --with-invariants`);
- `-k EXPR` — pytest keyword filter;
- `--collect-only` — collect tests without running them;
- `--pytest-arg ARG` — extra argument forwarded to pytest (repeatable);
- `--python PATH` — Python executable for the check runner.

The subcommand fails closed if `tools/run_cpu_checks.py` is missing.

### Kernel selection

- `--kernel NAME` resolves a build directory under `buildchain/` by name.
- `--kernel PATH` accepts a build directory or a `llama-server` executable.
- `--kernels A,B` runs a matrix over multiple kernel builds sequentially.
- If omitted, the CLI falls back to `HARNESS_EXE`; otherwise it fails closed.
- Discovered builds can be listed with `python tools/run_tasks.py list`.
- Optional `<build>/kernel.json` metadata (`label`, `commit`, `features`, ...)
  is recorded when present. Every run manifest also records the resolved
  executable path, SHA-256, size, mtime, and `llama-server --version` probe.

### Task selection and validation

- `--tasks` accepts a comma list, repeatable values, globs such as `'task-*'`,
  and `all` (the default when no task selector is supplied).
- Task bundles are validated with `harness.runner.task_lint` before any child
  run starts.
- `--fail-fast` stops at the first failed task; the default is to run every
  selected task/kernel combination and report all outcomes.

### Environment hygiene

- The default `e2e` profile matches the established full-run settings. The
  `bare` profile adds no runtime defaults.
- By default all ambient `HARNESS_*` and `GGML_KVC_*` variables are stripped
  before applying the profile, so shell state cannot silently change a run.
- `--env KEY=VALUE` and `--unset KEY` apply explicit overrides. `HARNESS_EXE`
  is controlled only by `--kernel`.
- `--inherit-env` disables ambient stripping for a deliberate one-off run.
- The manifest records the effective harness/kernel environment, overrides,
  unsets, and the exact names of stripped ambient variables.

### Output layout

By default each invocation writes a unique directory under
`results/task_runs/<timestamp>_<kernels>_<tasks>/`:

```text
<run-dir>/
  manifest.json             # argv, git state, kernels, tasks, env, restore lineage
  summary.json              # per-task records, failures, stopped_at, ok
  <kernel-slug>/
    <task>.json             # existing result schema (or resume summary)
    <task>.stdout.log
    <task>.jsonl sidecars   # journal/events/agent log for fresh runs
    <task>.workspace/       # restored workspace for resume runs
```

`--out-dir PATH` accepts a new or empty explicit directory.

### gpuq integration

- Inside a gpuq job (`GPUQ_JOB_ID` set), the CLI runs in place and publishes
  task progress with `gpuq progress`.
- `--queue` re-submits the run through `gpuq submit`; `--notify` registers a
  completion notification. `--job-name` and `--job-timeout` control the queue
  entry. A queued job never recursively re-queues itself.

## Restore and continue

`resume` restores a historical run from its journal and baseline snapshot
using the shared journal replay machinery, then continues with the current
harness code and the selected current kernel.

Sources accepted by `--restore-from`:

- a run directory containing `<task>.journal.jsonl` files
- a journal file directly
- a result JSON file with a sibling `<task>.journal.jsonl`

The CLI resolves a baseline snapshot from `--baseline`, the journal's
`baseline_snapshot`, or the sibling `<task>.journal.baseline` directory.
Missing or non-verified baselines fail before model work starts.

Selectors:

- `--restore-at phase:<id>:start` — workspace at phase start, resume that
  phase and later.
- `--restore-at phase:<id>:gate` — workspace after that phase's edits, resume
  at the gate/repair loop (`--repair-only` is passed automatically).
- `--restore-at action:<seq>` — exact action-sequence restore.
- Low-level `--stop-before`, `--stop-after`, `--phase`, `--repair-only`,
  `--skip-final-gates`, and `--force` are preserved for compatibility.

Action-level selectors require one task; phase selectors can be applied across
multiple task journals in a run directory. Resume manifests record source
journal/baseline paths, selected restore point, current kernel provenance, and
each task record includes its restore lineage.

## Legacy compatibility

`tools/run_all_e2e_tasks.py` remains as a compatibility wrapper over the same
batch engine, preserving its helper functions, `--tasks` CLI, and
`buildchain/all_tasks_e2e_test_*` output layout. New work should use
`tools/run_tasks.py` instead of adding one-off scripts or hardcoded kernel paths.
