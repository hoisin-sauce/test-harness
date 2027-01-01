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

**Historical research/evidence (not operating rules):**
- `docs/plans/PROFILE.md`, `docs/plans/MODELS.md`, `docs/plans/RESULTS.md`,
  `docs/plans/PLAN.md`, `docs/plans/STQ_PORT.md`,
  `docs/plans/ADVICE_VALIDATION.md`, `docs/plans/HADRIAN_KERNELS_REVIEW.md`,
  `docs/plans/HADRIAN_LABS_REVIEW.md`, `docs/plans/HARNESS_HARDENING_PLAN.md`,
  `docs/plans/HARNESS_REVIEW_AGENT_INSTRUCTIONS.md`

## Research context (historical)

The material below describes earlier product/research work and artifacts. It is
kept for provenance; current operating rules are in `docs/ONBOARDING.md`,
`AGENTS.md`, and `docs/CODE_QUALITY.md`.

- `agent/` — context patcher, repo QA retriever, task fixtures:
  - `tasks/t1_infer_target_boundary` — single-function patch.
  - `tasks/t3_research_top_k` — two-file feature.
  - `tasks/t7_repo_qa` — 12-question navigation.
  - `tasks/t8_research_sources`, `tasks/t8_open` — 8-file exact and open-ended.
  - `tasks/t6_research_top_k_stack` — 6-file stack feature.
  - `tasks/t20_logging` — 20-file cross-cutting logging sweep (open-ended).
  - `tasks/t20_errors` — 21-file typed source-error taxonomy (real behavior,
    full-suite gate).
  - `tasks/t20_errors_simple` — 20-file open behavior task (model-authored
    plan + full-file TDD), 5/5 on 35B/9B, full 1,411 gate.
  - `tasks/t40_errors` — 40-file open behavior task, 3/3 on 35B/9B, 106/106,
    full 1,411 gate.
  - `tasks/t100_errors` — 99-module / 100-file full source tree, 234 contracts;
    both 35B and 9B-full resolve and pass the 1,411 gate.
  - `tasks/t240_semantic` — 240-file typed-error integration: 99 source
    modules + all 139 test files + schema, 239 model steps, 247 contracts.
    35B **494/494, 2 cleanups, zero fallbacks**, 4,546 s, full 1,411 gate;
    Qwen4 IQ2_XXS **494/494, 0 cleanups**, 5,498 s, 1,411 gate;
    9B 226/247 model-authored, 21 dedupe cleanups, 247/247, 1,411 gate.
  - `tasks/t240_semantic_fast` - Qwen4-optimized profile of the same 240
    files/247 contracts: compact targets, no plan calls, exact targeted tests,
    skipped plan/index for test-file steps, async targeted tests. **494/494,
    0 cleanups, 2,088 s** (2.63× faster than the 5,498 s baseline; model
    busy 93.6%), 1,411 gate; see `FAST_PROFILE.md`.
  - `tasks/t322_provenance` — 322-file project-wide provenance sweep (257 .py
    including all 139 tests, docs, config, schema), 325 contracts, full 1,411
    gate.
  - `repo_index.py` — SQLite + tree-sitter symbol index (4,492 symbols), exact
    snippet retrieval, `index_first` for open-ended patching.
- `finetune/` — role adapters:
  - `train_router.py`, `route.py` — Qwen3-0.6B LoRA router (0→68.1%).
  - `build_patcher_data2.py`, `patcher_train_v2.jsonl`, `patcher_heldout_v2.jsonl`
    — 1,192 verified mutation repairs.
  - `train_patcher.py`, `patcher_adapter/` — Qwen3-4B bf16 LoRA patcher
    (121 steps, 17.1 min, 81→88% held-out).
  - `train_patcher_qlora.py`, `patcher7b_adapter/` —
    Qwen2.5-Coder-7B 4-bit QLoRA patcher (121 steps, 55.4 min, 11.35 GiB;
    T8 exact 0/5 base → 4/5 adapter).
  - `patcher9b_adapter/`, `patcher9b_lora.gguf` — Qwen3.5-9B 4-bit QLoRA probe
    (7 steps; T8 1/5 vs base 3/5; full ~4 h run not completed).
  - `qwen4b_base_q4_k_m.gguf`, `patcher_merged_q4_k_m.gguf` — 2.33 GiB serving
    GGUFs; `qwen7b_base_q4_k_m.gguf`, `patcher7b_q4_k_m.gguf` — 4.36 GiB.
  - `merge_patcher.py`, `merge_patcher7b.py`, `export_gguf.ps1` — regenerate the
    merged HF model, F16 GGUF, then Q4_K_M from the base weights + adapter.
    The large merged-HF/F16 intermediates are deleted after quantization.
  - `eval_patcher_server.py` — execution-graded base-vs-adapter eval.
- `docs/plans/ADVICE_VALIDATION.md` — validation of external local-LLM setup advice:
  corrected V2 OpenCode config, 14B measured 25.9 tok/s, 30B Q4 hybrid
  0.58–1.1 tok/s, Inkling 2 Mini runtime/KV analysis.
- `tools/llama.cpp` — conversion scripts for the local GGUF export.
- `local_smoke.py` — local JSON provider smoke.
- `models/` — downloaded GGUF/HF weights (Qwen3.5-9B, Qwen3.6-35B, Qwen3.8-27B,
  Qwen3-0.6B).
- `../hillclimb/` — adapted benchmark/config/queue harness.
- `../whack-26/` — target clone with the local provider patch and tests.
