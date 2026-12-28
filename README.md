# whack-26 local-model architecture

Artifacts for designing and validating a fully local multi-model agent stack
for a 322-file / 1,506-test Python repo. No cloud LLM or embedding inference.

> **New agents start here:** read `AGENTS.md` for the entrypoint checklist and
> `CODE_QUALITY.md` for the canonical engineering standard and required quality
> gates. All harness changes must stay generic, preserve compatibility facades,
> pass `tools/run_cpu_checks.py`, keep the purity test and broad-exception
> ratchet green, and update docs with behavior changes.

> **Harness code layout (2026-12-27 refactor):** the longscope harness is
> implemented under `harness/` (`config`, `context`, `compat`, `runtime/`,
> `prompting/`, `analysis`, `editing`, `repair/`, `phase/`, `runner/`, `gui/`,
> `design/`, `invariant/`), with legacy top-level modules (`longscope_twoagent.py`,
> `longscope_task.py`, `design.py`, `harness_gui.py`, `gui_config.py`,
> `contract_repair`, `invariant_tests.py`) kept as compatibility facades. See
> `HARNESS_REFACTOR_PLAN.md` for the layout, completed phases, and verification
> commands (`tools/run_cpu_checks.py`). Quality gates and agent standards are in
> `CODE_QUALITY.md` / `AGENTS.md`; the invariant generator package and its 16
> support modules are now migrated into `harness/invariant/`.

- `AGENTS.md` — agent entrypoint rules and required verification commands.
- `CODE_QUALITY.md` — canonical quality standard, architecture map, quality
  gates, review checklist, and definition of done.
- `HARNESS_DECOUPLING.md` — generic-harness/purity rule and enforcement.
- `HARNESS_IMPROVEMENT.md` — failure classification, offline replay, and
  verification workflow.
- `HARNESS_MISTAKES.md` — running log of harness mistakes and derived rules.
- `HARNESS_REFACTOR_PLAN.md` — package layout, completed phases, verification
  history.
- `PROFILE.md` — target repo scale, cloud baseline, constraints.
- `ARCHITECTURE.md` — roles, routing, context/indexing, patch/test loop,
  orchestration, swapping, fine-tuning, acceptance, and current-harness pointer.
- `MODELS.md` — measured model/quant matrix, serving configs, fine-tune
  feasibility, checked-but-rejected candidates.
- `RESULTS.md` — commands and measured evidence.
- `PLAN.md` — batch status and next experiments.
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
- `ADVICE_VALIDATION.md` — validation of external local-LLM setup advice:
  corrected V2 OpenCode config, 14B measured 25.9 tok/s, 30B Q4 hybrid
  0.58–1.1 tok/s, Inkling 2 Mini runtime/KV analysis.
- `tools/llama.cpp` — conversion scripts for the local GGUF export.
- `local_smoke.py` — local JSON provider smoke.
- `models/` — downloaded GGUF/HF weights (Qwen3.5-9B, Qwen3.6-35B, Qwen3.8-27B,
  Qwen3-0.6B).
- `../hillclimb/` — adapted benchmark/config/queue harness.
- `../whack-26/` — target clone with the local provider patch and tests.
