# New-agent onboarding

Read this page first. It gives the shortest path from a fresh checkout to a
safe first change and a live task run. The mandatory rules are in
`AGENTS.md`; the canonical engineering standard and exact gates are in
`docs/CODE_QUALITY.md`.

## 1. What this repository is

`test-harness` is the local-model harness workspace for the `whack-26`-scale
project. The local checkout directory is
`Z:\ivy-harness\research\bench\whack-arch`; the GitHub repository is
`hoisin-sauce/test-harness`.

- **Root `harness/`** — maintained harness implementation:
  `config`, `context`, `compat`, `runtime/`, `prompting/`, `editing.py`,
  `analysis.py`, `repair/`, `phase/`, `runner/`, `design/`, `gui/`,
  `invariant/`, `quality_ratchet.py`.
- **`tools/`** — task-run entrypoints, compatibility facades/services, generic
  fixers, tests, and historical probe/benchmark scripts. New core code belongs
  in `harness/<area>/` (or `tools/contract_repair/` for fixers), not in new
  top-level monoliths.
- **`buildchain/longscope/<task>/`** — task data only: `task.json`, visible and
  hidden tests, relation/corpus metadata, and reference material.
- **`buildchain/`** — local kernel builds, task artifacts, and historical
  experiment outputs. Kernel builds are discovered through
  `tools/run_tasks.py list`.
- **Docs** — all project documentation lives under `docs/`: canonical rules and
  current workflows, subsystem/reference notes, `docs/tools/`, and the grouped
  planning/kernel/research archive under `docs/plans/`. Historical
  plans/evidence are explicitly marked as background. Only `README.md` and
  `AGENTS.md` stay at the repository root as entrypoints.

The harness must remain generic: no task IDs, package names, domain symbols,
task-shaped literals, or task-specific heuristics in core code, prompts,
comments, or docstrings.

## 2. Local prerequisites

These are already provisioned on the current Windows workstation:

| Item | Path / command |
|---|---|
| Repository root | `Z:\ivy-harness\research\bench\whack-arch` |
| Task/CPU venv | `..\whack-26\.venv\Scripts\python.exe` |
| GUI venv | `buildchain\gui-venv\Scripts\python.exe` |
| Target repo clone | `..\whack-26` |
| GPU scheduler CLI | `gpuq` or `Z:\gpu-schedule\bin\gpuq.cmd` |
| Shared queue API | `http://127.0.0.1:8765` |

Set `$py` once for Powershell commands in this document:

```powershell
$py = '..\whack-26\.venv\Scripts\python.exe'
```

Do not launch GPU/model work directly. Check the queue with:

```powershell
gpuq status
# or: & 'Z:\gpu-schedule\bin\gpuq.cmd' status
```

## 3. First 15 minutes

1. **Inspect the working tree before touching files.**
   ```powershell
   git status --short
   ```
   Other agents may have uncommitted work in the tree. Never overwrite or stage
   unrelated changes; stage only the files you changed.

2. **Confirm the task bundles and kernel builds are visible.**
   ```powershell
   & $py harness\runner\task_lint.py
   & $py tools\run_tasks.py list
   ```

3. **Learn the current task-run CLI.** Do not write a new one-off script to
   test a kernel or task. Use:
   ```powershell
   & $py tools\run_tasks.py list
   & $py tools\run_tasks.py run --kernel <build-name|path> --tasks <task-id> --dry-run
   ```
   See `docs/TASK_RUN_CLI.md` for profiles, env overrides, kernel matrices,
   `--queue/--notify`, manifests, and historical `resume` restore points.

4. **Run the fast CPU guardrails before changing behavior.**
   ```powershell
   & $py -m pytest tools\test_harness_purity.py -q
   & $py -c "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations'], r['line_violations']); assert r['ok']"
   & $py harness\runner\task_lint.py
   & $py tools\run_cpu_checks.py
   ```

## 4. Repository map

```text
test-harness/                    # local checkout dir: whack-arch
├─ README.md                      # project overview + doc index
├─ AGENTS.md                      # required agent checklist
├─ docs/                         # all project documentation
│  ├─ ONBOARDING.md               # start here
│  ├─ CODE_QUALITY.md             # canonical standard + gates
│  ├─ TASK_RUN_CLI.md             # canonical task/kernel/restore CLI
│  ├─ HARNESS_DECOUPLING.md       # generic-harness purity rule
│  ├─ HARNESS_IMPROVEMENT.md      # failure classification/replay workflow
│  ├─ HARNESS_MISTAKES.md         # lessons log
│  ├─ HARNESS_ADAPTER_REMOVAL.md  # legacy facade cleanup plan
│  ├─ ARCHITECTURE.md, subsystem/reference notes
│  ├─ tools/                      # tools README + symbol index skill
│  ├─ adaptive_plan_probe/        # probe methodology notes
│  └─ plans/                      # planning, kernel, research archive
├─ harness/                      # maintained implementation
│  ├─ config.py, context.py, compat.py, editing.py, analysis.py
│  ├─ runtime/, prompting/, repair/, phase/, runner/, design/, gui/, invariant/
│  └─ quality_ratchet.py
├─ tools/
│  ├─ run_tasks.py               # central task-run CLI
│  ├─ contract_repair/           # generic fixers + registry metadata
│  ├─ test_*.py                  # model-free/audit/probe/GUI tests
│  └─ longscope_*.py, design*.py # compatibility facades/entrypoints
├─ buildchain/longscope/<task>/  # task bundles (data only)
└─ buildchain/                   # local kernel builds and run artifacts
```

Legacy top-level modules under `tools/` remain for import/monkeypatch/CLI
compatibility. `docs/HARNESS_ADAPTER_REMOVAL.md` explains what still needs migrating
before those adapters can be removed; do not add new implementation logic there.

## 5. How to make a change

1. **Classify the change** — core harness, runner/phase/analysis/prompting/
   repair, fixer, GUI, task bundle, or docs.
2. **Read the closest code and tests first.** Preserve existing CLI flags,
   `HARNESS_*` env names/defaults, result/journal/event schemas, task bundle
   layout, legacy imports, facades, and monkeypatch behavior.
3. **Write a focused regression test first** (generic names/data for core
   fixes). The test should fail before the fix and pass after. Do not weaken,
   delete, or skip existing assertions.
4. **Implement in the right layer.**
   - New harness code: `harness/<area>/`.
   - New generic fixer: `tools/contract_repair/`, registered with metadata/order
     in `registry.py` (`phase_applied_fixers()`), not hardcoded in executor.
   - Config/state: `harness/config.py` plus `RunContext`/`RunState`/
     `PhaseContext`, not new globals or machine-specific roots.
5. **Mind the maintainability ratchet.** No new `except Exception`/bare handlers.
   New/under-cap modules must stay <= 1,000 physical lines; frozen legacy
   modules may shrink but never grow. Extract small focused helpers instead.
6. **Verify with the relevant gates.**
   ```powershell
   & $py tools\run_cpu_checks.py
   & $py -m pytest tools\test_harness_purity.py -q
   & $py -c "from harness.quality_ratchet import check_ratchet; r=check_ratchet(); print(r['ok'], r['total'], r['violations'], r['line_violations']); assert r['ok']"
   & $py harness\runner\task_lint.py
   ```
   If you changed runner/phase/analysis/prompting/runtime/repair, run the
   audit/probe/model-failure suites listed in `docs/CODE_QUALITY.md` §3.2. GUI changes
   must use `buildchain\gui-venv\Scripts\python.exe` and the GUI suites in that
   section.
7. **Update docs and lessons.** Update the affected docs in the same change and
   append recurring lessons to `docs/HARNESS_MISTAKES.md`.
8. **Report evidence.** Include the exact commands run, tests passed/failed,
   and any remaining risk or unrelated dirty files.

## 6. Running tasks, kernels, and historical restores

Use `tools/run_tasks.py`; its full reference is `docs/TASK_RUN_CLI.md`.

```powershell
# Discover tasks and kernel builds
& $py tools\run_tasks.py list

# Validate a fresh run without starting a model
& $py tools\run_tasks.py run --kernel <build-name> --tasks <task-id> --dry-run

# Queue a live run on the shared GPU queue
& $py tools\run_tasks.py run --kernel <build-name> --tasks <task-id> --queue --notify

# Resume a historical journal/run with the current harness and kernel
& $py tools\run_tasks.py resume --restore-from <run-dir-or-journal> \
  --tasks <task-id> --restore-at phase:<id>:gate --kernel <build-name> --dry-run
```

The CLI records kernel binary provenance (path, SHA-256, version probe),
effective env/overrides, task lint results, and git state in `manifest.json`.
Ambient `HARNESS_*`/`GGML_KVC_*` variables are stripped by default; use
explicit `--env KEY=VALUE`, `--unset KEY`, or `--inherit-env` for deliberate
overrides.

`tools/run_all_e2e_tasks.py` and `tools/longscope_task.py` remain compatibility
entrypoints. Prefer `run_tasks.py` for new experiments and avoid adding more
one-off scripts with hardcoded kernel paths or environment combinations.

## 7. GPU/model work

- Check `gpuq status` before submitting work.
- Submit long/live work with `gpuq submit --notify ...` or via
  `tools/run_tasks.py ... --queue --notify`; do not poll or hold an exclusive GPU
  inactive.
- Use `gpuq progress` for measurable task sweeps and follow scheduler yield/
  overheat rules. Do not bypass the queue.
- CPU tests, lint, purity, ratchet, and `run_tasks.py --dry-run` need no GPU.

## 8. Documentation map

**Start here (canonical rules):**
- `docs/ONBOARDING.md` — this page
- `AGENTS.md` — short required checklist and operating rules
- `docs/CODE_QUALITY.md` — canonical engineering standard, gates, checklists
- `docs/TASK_RUN_CLI.md` — how to run/restore tasks and kernels

**Workflow and guardrails:**
- `docs/HARNESS_DECOUPLING.md` — generic/purity rule
- `docs/HARNESS_IMPROVEMENT.md` — failure classification and replay workflow
- `docs/HARNESS_MISTAKES.md` — lessons and derived rules
- `docs/HARNESS_ADAPTER_REMOVAL.md` — legacy adapter inventory and removal plan
- `docs/tools/README.md` — tools layout and commands
- `docs/tools/REPO_INDEX_SKILL.md` — symbol index skill

**Layout and subsystem references:**
- `README.md` — project overview and doc index
- `docs/ARCHITECTURE.md` — background product architecture (not current harness rules)
- `docs/plans/HARNESS_REFACTOR_PLAN.md` — layout/refactor history
- `docs/plans/LONG_SCOPE_PLANNING.md`, `docs/GS_TASKS_DESIGN.md`,
  `docs/DESIGN_CONTRACT_CODESIGN.md`, `docs/GUI_DESIGN.md`,
  `docs/GUI_TEST_SUITE.md` — subsystem/task authoring notes
- `docs/plans/` — grouped planning, remediation, hardening, kernel, and
  research/evidence documents (background; not operating rules)
- `docs/adaptive_plan_probe/` and `docs/` subsystem notes (`docs/AUTO_DOCS.md`,
  `docs/CUSTOMISATION.md`, `docs/HARNESS_REPO_INDEX.md`, `docs/POLICIES.md`,
  `docs/TESTDEV_TASK.md`) — subsystem/research references

**Background research/evidence (not operating rules):**
- `docs/RESEARCH_CONTEXT.md` — historical product/research context, earlier
  task fixtures, fine-tune adapters, and artifact provenance
- `docs/plans/HARNESS_HARDENING_PLAN.md`, `docs/plans/HARNESS_REVIEW_AGENT_INSTRUCTIONS.md` —
  historical hardening plans/review streams
- `docs/plans/PROFILE.md`, `docs/plans/MODELS.md`, `docs/plans/RESULTS.md`, `docs/plans/PLAN.md`, `docs/plans/STQ_PORT.md`,
  `docs/plans/ADVICE_VALIDATION.md`, `docs/plans/HADRIAN_KERNELS_REVIEW.md`,
  `docs/plans/HADRIAN_LABS_REVIEW.md`

When documentation conflicts, follow `docs/ONBOARDING.md`, `AGENTS.md`, and
`docs/CODE_QUALITY.md`; fix the stale document in the same change.

## 9. Common onboarding mistakes

- **Writing a new one-off runner script.** Use `tools/run_tasks.py` instead.
- **Hardcoding a kernel build path or env combination.** Pass `--kernel` and
  explicit `--env`; let the CLI record provenance.
- **Adding task-specific behavior to core harness/prompt/fixer code.** Put task
  data under `buildchain/longscope/<task>/` and derive generic behavior from
  evidence.
- **Growing a frozen module.** Extract a new focused module under `harness/`.
- **Editing without checking `git status`.** Concurrent changes exist; never
  overwrite or commit unrelated work.
- **Skipping regression tests or docs.** Both are part of definition of done.
- **Running model/server work directly on the GPU.** Use `gpuq`.
