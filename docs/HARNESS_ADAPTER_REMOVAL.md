# Removing the legacy adapters

**Start here:** `docs/ONBOARDING.md` is the new-agent quickstart, with `AGENTS.md` /
`docs/CODE_QUALITY.md` as canonical rules and `docs/TASK_RUN_CLI.md` for the current
task/kernel/restore CLI. This page is the legacy-facade inventory and removal
plan, not the current harness layout guide.

Status after moving the package out of `tools/` to the repository-root
`harness/` directory.

## Current state

- `harness/` now contains the real implementation. `harness/config.py` and
  `harness/quality_ratchet.py` resolve the repository root from
  `Path(__file__).resolve().parents[1]`; ratchet baseline keys for package
  modules are root-relative (`harness/...`).
- `tools/` still contains entrypoints, flat service modules, contract fixers,
  tests, research scripts, and compatibility facades.
- Compatibility bridges keep both import roots working while the migration is
  in progress:
  - `harness/__init__.py` prepends `<repo>/tools` to `sys.path` so core modules
    can continue importing legacy flat service modules such as
    `workspace_guard`, `events`, and `harness_paths`.
  - `tools/conftest.py` and the remaining entrypoints prepend both `<repo>` and
    `<repo>/tools` when run as scripts.
  - `tests` and `tools` modules may still do their own `sys.path` edits.

These bridges are temporary. They should disappear when the remaining real
implementations and services move into `harness/`.

## Why legacy adapters still exist

### 1. Late-bound monkeypatch/sync bridges

The refactor preserved module-level monkeypatch compatibility by keeping
legacy facade modules as the mutable public namespace:

- `harness/compat.py` (`CallProxy`, `ExternalProxy`, `legacy_value`,
  `legacy_callable`) resolves calls through
  `sys.modules["longscope_twoagent"]`.
- `harness/phase/executor.py` and `harness/phase/runner.py` copy/refresh
  globals from `tools/longscope_twoagent.py`.
- `harness/design/stage.py` syncs from `tools/design.py`.
- `harness/gui/config.py` syncs from `tools/gui_config.py`.
- `harness/gui/widgets.py` syncs from `tools/harness_gui.py`.
- `harness/runner/{attempts,gates,process,cli}.py` sync from
  `tools/longscope_task.py`.

The current tests still patch legacy names heavily (`ta.*` and `lt.*` in
particular, with smaller groups on `design.*`, `gc.*`, and `hg.*`). Removing
the sync/proxy layer without replacing that indirection would break those
behaviors.

### 2. Real implementations still living in `tools/`

These are not pure facades yet:

- `tools/longscope_twoagent.py`: still holds deterministic fixers,
  gate-convergence helpers, `apply_edits`, `repair_once`, and preflight/
  rejection helpers, plus ~100 facade aliases.
- `tools/design_contract.py`: still holds most contract validation and
  standard-answer persistence logic; only selected helpers delegate to
  `harness/design/contract_eval.py`.
- `tools/design.py`: still owns design prompt constants before facade aliases.
- `tools/gui_config.py`: still owns `FIELDS`, `FIELDS_BY_KEY`, path/model
  defaults, and command metadata that `harness/gui/config.py` reads through
  globals sync.
- `tools/longscope_task.py`: still owns runner constants/state (`TASKS`,
  `RUNS`, `PY`, gate caches, phase locals) and loader wrappers around
  `harness.runner.*`.
- `tools/invariant_tests.py` and `tools/invariant_*.py` are already thin
  compatibility shims over `harness/invariant/`; `tools/harness_gui.py` is a
  thin launcher.

### 3. Flat service modules outside `harness/`

Core harness modules still import these top-level `tools/` modules directly:

- Journal/log and events: `agent_log`, `events`, `run_journal`
- Workspace/edit/test safety: `workspace_guard`, `edit_verifier`,
  `generated_tests`, `mutation`
- Paths/context/index: `harness_paths`, `repo_index`, `prompt_context`,
  `docs_builder`
- Runner/oracle/outcome: `oracle`, `outcome`, `integrity`, `failure_replay`,
  `gate_workspace`, `model_policy`, `longscope_model`, `attempts`
- Fixers: `contract_repair/`
- GUI helpers: `gui_editor`, `gui_highlight`, `gui_prefs`, `gui_theme`,
  `command_palette`, and GUI state/constants still in `gui_config`
- Legacy aggregate modules imported during transition: `design`,
  `longscope_task`, `longscope_twoagent`

### 4. Entrypoint/path bootstrapping

Every direct script currently has to recompute repository/tools paths and add
them to `sys.path`. This is duplicated across package modules, facades, tests,
and scripts.

## Prerequisites before removing adapters

1. **Lock the compatibility contract with tests.**
   - Enumerate public legacy import names and monkeypatch targets used by the
     suites.
   - Record expected CLI flags, env vars, result/journal fields, facade
     identity/monkeypatch behavior, and import-from-tools compatibility.
   - Decide which legacy names are intentionally public (kept behind minimal
     shims if necessary) versus internal migration scaffolding (removed).

2. **Avoid editing overlapping dirty files.**
   - The invariant migration, design helpers, runtime transport/server work,
     and related tests have uncommitted changes. Finish or isolate those first
     so adapter removal does not mix unrelated work.

## Removal plan

### Step 1: Move remaining real logic into `harness/`

- Extract `apply_edits`, `repair_once`, deterministic fixers, gate convergence,
  and preflight helpers from `tools/longscope_twoagent.py` into
  `harness/editing.py`, `harness/analysis.py`, `harness/repair/`, or new
  focused modules. Respect frozen caps: `analysis.py`, `gui/config.py`,
  `gui/widgets.py`, `design/stage.py`, `longscope_twoagent.py`, and `oracle.py`
  must not grow; add new modules <= 1,000 lines or reduce baselines only via
  refactoring.
- Move contract validation and answer persistence from
  `tools/design_contract.py` into `harness/design/` (extend
  `contract_eval.py` or add focused modules).
- Move design prompt constants out of `tools/design.py` into
  `harness/design/stage.py` (or a new prompts/constants module if the stage
  file is at its cap).
- Move GUI `FIELDS`/`FIELDS_BY_KEY`/path and command defaults from
  `tools/gui_config.py` into `harness/gui/config.py` or a new
  `harness/gui/config_fields.py` module (keeping `gui/config.py` under its
  frozen size), and move the Qt launcher to `harness/gui/__main__.py`.
- Move runner constants, gate caches, and phase-local state from
  `tools/longscope_task.py` into `harness/runner/` (prefer a new runner-state
  module over growing capped modules such as `runner.py`).

Once this is done, `tools/longscope_twoagent.py`, `tools/design.py`,
`tools/design_contract.py`, `tools/gui_config.py`, and
`tools/longscope_task.py` can become thin lazy/re-export shims or be retired.

### Step 2: Move flat service modules into `harness/` packages

Suggested homes (names can follow existing areas):

- `harness/journal/` or `harness/runtime/`: `agent_log`, `events`,
  `run_journal`
- `harness/workspace/` or `harness/editing.py` helpers:
  `workspace_guard`, `edit_verifier`, `generated_tests`, `mutation`
- `harness/config.py` + `harness/prompting/`: `harness_paths`, `repo_index`,
  `prompt_context`, `docs_builder`
- `harness/runner/`: `oracle`, `outcome`, `integrity`, `failure_replay`,
  `gate_workspace`, `model_policy`, `longscope_model`, `attempts`
- `harness/contract_repair/` (or keep a package under `harness/`):
  `contract_repair/`
- `harness/gui/`: GUI helper modules

Update harness imports to `from harness...` and preserve old flat import
names only where required by an explicit compatibility contract. Then remove
the `tools` `sys.path` bridge from `harness/__init__.py`.

### Step 3: Replace global-sync and proxy indirection

- Move mutable configuration/state ownership to `harness` modules; pass state
  via `HarnessConfig`/`RunContext`/`PhaseContext` per architecture rules.
- Replace `_sync_*_globals` dict-copying with explicit parameter/state passing.
- Keep a narrow compatibility layer only for public monkeypatch names if
  required, for example a documented dispatch shim that updates the canonical
  `harness.*` attribute when a legacy module attribute is assigned. Retire
  `CallProxy`/`ExternalProxy` lookups through `sys.modules["longscope_twoagent"]`
  once tests and callers target harness modules directly (or the narrow shim is
  the only remaining compatibility surface).

### Step 4: Simplify entrypoints and path setup

- Provide canonical package entrypoints, e.g. `python -m harness.runner` (task
  runner CLI), `python -m harness.gui`, and module CLIs for task lint/oracle
  helpers.
- If existing script paths must be preserved, keep `tools/*.py` entrypoints as
  tiny deterministic wrappers with no implementation/state. They should not
  need per-file `sys.path` logic once the repo root/package layout is
  canonical (or use one shared bootstrap during the transition).
- Remove `tools/conftest.py` root/tools path injection and per-test `sys.path`
  edits once both package resolution and test configuration are settled.
- Keep `harness/runner/task_lint.py` directly runnable from repository root and
  update docs/commands to the new package paths.

### Step 5: Verify and retire bridges

- Run the full CPU gate, purity, ratchet, task lint, probe/CLI, GUI, invariant,
  and audit suites.
- Verify `import harness` works with only the repository root on `sys.path`,
  and entrypoints work from outside the repository cwd or from the repo root
  without hidden tool paths.
- Confirm no `harness/**` module imports a flat `tools` top-level module (the
  purity/discovery test should fail if one remains).
- Confirm ratchet remains green with root-relative baseline keys and no frozen
  module growth.

## Completion signals

- `harness/` is self-contained: imports only stdlib, third-party deps, and
  `harness.*`; no `tools/` path bridge required.
- Real implementations and mutable configuration/state live in `harness/`.
- Any remaining `tools/` adapter is a small, documented public-compatibility
  shim (or removed if breaking legacy import names is intended).
- Entry points are obvious (`python -m harness...` or thin wrappers) and do not
  duplicate `sys.path` bootstrapping.
