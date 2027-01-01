# test-harness

`test-harness` is the local-model harness workspace for the `whack-26`-scale
project: task bundles, the longscope phase/repair harness, local model/kernel
builds, and supporting tests and research artifacts. The GitHub repository is
[hoisin-sauce/test-harness](https://github.com/hoisin-sauce/test-harness); the
local checkout directory is `Z:\ivy-harness\research\bench\whack-arch`. No cloud
LLM or embedding inference is used.

## Start here

**New agents:** read `docs/ONBOARDING.md` first for the quickstart, environment,
workflow, and documentation map. Then read `AGENTS.md` (required checklist) and
`docs/CODE_QUALITY.md` (canonical engineering standard and exact quality gates).

Core expectations:

- keep `harness/` and maintained `tools/` code generic; task data belongs under
  `buildchain/longscope/<task>/`
- preserve CLI/env/result/journal/task-bundle contracts and compatibility facades
- add a regression test for every failure; never weaken/skip existing tests
- keep `tools/run_cpu_checks.py`, purity, the quality ratchet, and task lint green
- use `tools/run_tasks.py` for fresh task/kernel runs and historical restores
- use `gpuq` for any GPU/model/serving work
- inspect `git status` before editing and never commit concurrent unrelated work

## Current layout

- **`harness/`** — maintained package implementation:
  `config`, `context`, `compat`, `runtime/`, `prompting/`, `editing.py`,
  `analysis.py`, `repair/`, `phase/`, `runner/`, `design/`, `gui/`,
  `invariant/`, and `quality_ratchet.py`.
- **`tools/`** — task-run entrypoints, compatibility facades/services, generic
  fixers under `contract_repair/`, tests, and historical probe/benchmark scripts.
  `tools/run_tasks.py` is the central task/kernel/restore CLI; legacy
  `longscope_task.py` / `longscope_twoagent.py` / `run_all_e2e_tasks.py` remain
  compatibility surfaces.
- **`docs/`** — all project documentation: canonical rules and workflow docs,
  subsystem references, `docs/tools/`, `docs/adaptive_plan_probe/`, and the
  grouped planning/kernel/research archive under `docs/plans/`.
- **`buildchain/longscope/<task>/`** — task bundles (metadata, visible/hidden
  tests, relations, corpus, reference material).
- **`buildchain/`** — local kernel builds and run artifacts.
- **`results/`**, **`models/`**, **`agent/`**, **`finetune/`** — local
  experiment outputs, model weights, run workspaces, and fine-tune adapters.

## Documentation index

**Canonical rules and workflow:**
- `docs/ONBOARDING.md` — start here; environment, first checks, change workflow, doc map
- `AGENTS.md` — required agent checklist and operating rules
- `docs/CODE_QUALITY.md` — canonical standard, gates, checklists, definition of done
- `docs/TASK_RUN_CLI.md` — central task/kernel/restore CLI and run output layout
- `docs/HARNESS_DECOUPLING.md` — generic-harness/purity rule
- `docs/HARNESS_IMPROVEMENT.md` — failure classification, replay, verification workflow
- `docs/HARNESS_MISTAKES.md` — recurring mistakes and derived rules
- `docs/HARNESS_ADAPTER_REMOVAL.md` — legacy adapter inventory and removal plan
- `docs/tools/README.md` — tools layout and commands
- `docs/tools/REPO_INDEX_SKILL.md` — symbol index skill

**Layout and subsystem notes:**
- `docs/ARCHITECTURE.md` — earlier product architecture and background provenance
- `docs/plans/HARNESS_REFACTOR_PLAN.md` — layout/refactor history and completed phases
- `docs/plans/LONG_SCOPE_PLANNING.md`, `docs/GS_TASKS_DESIGN.md`,
  `docs/DESIGN_CONTRACT_CODESIGN.md`, `docs/GUI_DESIGN.md`,
  `docs/GUI_TEST_SUITE.md` — subsystem/task authoring notes
- `docs/plans/` — grouped planning, remediation, hardening, kernel, and
  research/evidence documents (e.g.
  `docs/plans/H_TASK_EVALUATION_EXPANSION_PLAN.md`,
  `docs/plans/TAILORING_REMEDIATION_PLAN.md`,
  `docs/plans/DECODE_LEVERS.md`, `docs/plans/HADRIAN_KERNELS_REVIEW.md`);
  historical/background context, not operating rules
- [`docs/RESEARCH_CONTEXT.md`](docs/RESEARCH_CONTEXT.md) — historical
  product/research context, earlier task fixtures, fine-tune adapters, and
  artifact provenance (background; not operating rules)
