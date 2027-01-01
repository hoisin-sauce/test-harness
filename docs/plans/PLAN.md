# Local-model architecture for whack-26-scale work — plan and status

> **Status:** historical research plan/status, not onboarding or current
> operating rules. Start with `docs/ONBOARDING.md`, `AGENTS.md`, and
> `docs/CODE_QUALITY.md`; use `docs/TASK_RUN_CLI.md` for current task/kernel/restore runs.
> Harness work follows those standards (generic-only core,
> compatibility/CLI/env/result-contract preservation, regression tests, no new
> broad exception handlers, green CPU/purity/ratchet/task-lint gates; live
> GPU/model work goes through `gpuq`).

Goal: a local multi-model agent stack for a 322-file / 1,506-test Python repo,
with high code accuracy and acceptable speed; models swapped by role; all
inference local; validate and tune every choice; fine-tune where it helps.

**Local-only policy:** no cloud LLM or embedding inference. The product uses a
local OpenAI-compatible llama.cpp server and local `model2vec` embeddings. The
DeepSeek build is only a capability reference.

## Batches

### 0. Target profile and environment — done
- [x] 322 files; 43,666 lines in `whack26`; 32,418 test lines; 139 test files.
- [x] `pytest --collect-only`: 1,411 tests (UI skipped); config: 24 passed.
- [x] Python 3.12 venv with core + model-search deps.
- [x] Full non-UI/live suite: **1,411 passed, 10 skipped, 6 xfailed, 386.93 s**.
- [x] Provider seam identified: `LLMClient.generate_json`; local embeddings exist.
- [x] Cloud baseline: 34 commits / 16 h 14 min / 115,663 insertions with
      DeepSeek; reference only, no cloud dependency.

### 1. Model bake-off — done
- [x] gpt-oss-20b MXFP4: 85.1 c1, 12.04 GiB; T1 11/11.
- [x] Qwen3.6-35B-A3B IQ2: 79.96 c1, 11.98 GiB; T1 11/11 8.8 s; T3 6/6 224 s.
- [x] Qwen3.5-9B Q4: 44.54 c1, 6.79 GiB; T1 11/11 14.9 s; T3 6/6 254 s.
- [x] Qwen3.8-27B Q2: 5.36 c1, 10.77 GiB; T1 passes but too slow for coder.
- [x] Qwen3.6 MTP absent; ngram hurts; FA auto bad; ub1024 best.

### 2. Repo task suite — partly done
- [x] T1 single-function boundary bug: 11/11 hidden, all four models.
- [x] T3 two-file `research_top_k` feature: 6/6 hidden, 35B and 9B.
- [x] T7 12-question repo QA: **12/12 with targeted retrieval + 9B, 10.8 s**.
- [x] T8 8-file research-source allowlist fixture validated: acceptance suite
      fails before (missing sources.py), **32 passed** (16 visible + 16 hidden)
      after the reference patch, 93 regression tests pass; 8 files touched.
- [x] T8 one-pass step DAG built: per-file excerpts, JSON exact-anchor edits,
      transactional syntax + import validation, self-check, targeted repair.
- [x] T8 open-ended stress test: free-form loop 0/22; step DAG 13/22 (35B),
      6/22 (gpt-oss); TDD 14/32 (35B). Open-ended 8 files remains partial.
- [x] T8 exact-reference step DAG: gpt-oss **5/5** (371 s, 0.6 fallbacks/29);
      35B **4/5** (473 s, 10.6); 9B **3/5** (1,025 s, 20.8); 4B **5/5**
      (696 s, 27.2 fallbacks — harness-driven).
- [x] T3 5 seeds: **35B 3/5, 9B 3/5, 4B adapter 0/5**.
- [x] T1 5 seeds: **35B 5/5, 9B 5/5, 4B adapter 5/5**.
- [x] T6 fixture validated (6 files, 30/30 after reference, 93 regression).
- [x] T6 5-seed matrix: **all 5/5** (35B 285 s, 9B 362 s, 4B 507 s,
      gpt-oss 299 s). Mean fallbacks/21 = 4.4, 12.0, 19.0, 1.2.
- [x] T6 true autonomy (no fallbacks), gpt-oss: **2/5**, mean 415 s.

### 3. Architecture MVP — done
- [x] Context-packed function patcher (`patch_agent.py`).
- [x] Repo QA targeted retriever (`repo_map.py`, `run_qa_map.py`).
- [x] Read-only tests, exact patching, hidden tests, anti-tamper.
- [x] Local `LLMClient` provider + local embeddings; doctor PASS; 43 tests.
- [ ] SQLite/tree-sitter symbol index, PageRank repo map, worktree/DAG.

### 4. Role tuning — done
- [x] Qwen3.6 32K q8, FA on, `--fit off`, `-ub 1024 -b 4096`: 79.96 c1,
      1,862/2,048 prefill, 58.22 long, 11.98 GiB.
- [x] Qwen3.5 9B 44.54 c1, 6.79 GiB.
- [x] gpt-oss 85.1 c1, 12.04 GiB; use as independent reviewer/planner.
- [x] Rejected: 27B Q2 coder, ngram, MTP, EAGLE-3, FA auto.

### 5. Fine-tuning — first adapter done
- [x] Qwen3-0.6B LoRA router: 1,320 examples, 329 steps, 120 s; base 0.0 →
      adapter 68.1% on 270 held-out phrasings; 0.71 s/query.
- [x] Patcher dataset: 1,192 verified mutation rows (971 train / 221 held-out,
      394 HumanEval/MBPP tasks); buggy fails, canonical answer passes.
- [x] Qwen3-4B bf16 LoRA patcher: 121 steps, 17.1 min, 11.35 GiB peak;
      held-out execution **81% → 88%**; merged and quantized Q4_K_M 2.33 GiB.
- [x] 4B adapter T1 **11/11 (9.2 s)**; T3 **0/6** (single-function role only).
- [x] 20B/35B weight tuning ruled out on 16 GB; inference tuning used instead.
- [x] 7B QLoRA path validated on gfx1200: bitsandbytes 0.50.2 4-bit NF4,
      Qwen2.5-Coder-7B-Instruct, **10.5 GiB peak**, ~4.2 s/micro-batch.
- [x] 7B QLoRA full run: 121 steps, 55.4 min, loss 0.0043, 11.35 GiB;
      Q4_K_M 4.36 GiB.
- [x] 7B base-vs-adapter: T1 5/5 both; T3 0/4 vs 0/5; T6 3/5 vs 2/5;
      T8 0/5 vs **4/5** (fallbacks 6.0 vs 10.4).
- [x] Open-ended iteration (model anchors + 3 TDD rounds): 9B full **12/32**
      (2,702 s), 35B **12/32** (1,916 s); the same 10 contracts fail.
      5 seeds not run (30–45 min/seed, both plateau).
- [x] Symbol index (SQLite + tree-sitter): 4,492 symbols, exact snippets,
      source-over-test ranking; wired as `index_first`.
- [x] t8_open 9B full + index: **14/32** (from 12/32), 2,363 s; still unresolved.
- [x] t20_logging: 20-file cross-cutting logging task; **35B 5/5, 9B full
      5/5**, 42/42 tests per seed, 93 regression; no fallbacks.
- [x] t20 post-hoc full suite: **1,453 passed, 10 skipped, 6 xfailed**
      (reference 180.9 s; 35B seed 4 231.2 s).
- [x] t20_errors: real 21-file source-error taxonomy; reference **1,411**
      full suite; exact-plan **35B 5/5, 9B full 5/5** (102/102).
- [x] t20_errors open-ended: best **38/102** (35B, errors.py provided);
      9B full 16/102; import hint 18/102. Unresolved; exact plan required.
- [x] t20_errors_simple (redesigned open 20-file behavior): **35B 5/5,
      9B full 5/5**, 90/90 each; full gate **1,411 passed**.
- [x] Model-authored per-file plan + full-file deep TDD + module-path test
      mapping; fixed the 86/90 pilot to 90/90.
- [x] Both resolving t20_errors_simple workspaces (35B, 9B full) pass the
      split 1,411 gate.
- [x] t40_errors: **40-file semantic behavior**, 5 seeds: **35B 5/5** (1,049 s
      mean), **9B full 4/5** (1,137 s; only `pitfalls/extract` on seed 4),
      106/106 per resolved seed; zero fallbacks; 1,411 gate on fresh seeds.
- [x] AST node-preservation gate (pure insertions only) + insertion contract
      + generic `whack26.*` test mapping; fixed the 104/106 and HF regression.
- [x] t100_errors: **99 modules / 100 files** full source tree, 117 tests;
      reference 234/234, full 1,411 gate, exactly 100 files.
- [x] T100 resolved by both: **35B 234/234** (2 harness fixes, 16 modules
      resumed after the old 3,600 s cap) and **9B full 234/234** (all model
      authored). Both workspaces pass the split **1,411** gate.
- [x] T100 fresh 100-file semantic 5 seeds: **35B 2/5** (mean 1,913 s),
      **9B 3/5** (mean 3,114 s; clean seeds ~1,950 s), zero fallbacks.
      Resolving-seed full gates: 35B seed 0, 9B seeds 0 and 4 = **1,411**.
      Failure cluster dominated by `common` + 1–2 random modules; 40-file
      matrix remains the zero-fallback reliability result.
- [x] Robust common fallback (3 conditional steps): 35B **3/5** (mean
      1,904 s; steps applied on 3 seeds), 9B seed 0 **234/234** in 1,906 s.
- [x] Marker-completion pass + 100-file rerun: **35B 5/5** (4 one-line
      completions, 99.2% model-authored) and **9B 5/5** (0 completions,
      100% model-authored), 234/234 each; seed-4 full gates **1,411**.
      Mean 1,841 s / 1,022,602 tokens (35B), 1,770 s / 723,103 (9B).
- [x] Validated external local-LLM advice (`docs/plans/ADVICE_VALIDATION.md`):
      OpenCode V1 config invalid, V2 config validated; 14B Q4 measured
      **25.9 tok/s**; 30B Q4 hybrid **0.58–1.10 tok/s** (not viable);
      Inkling 2 Mini needs a newer llama.cpp (b12128 lacks `inkling2_loop`).
- [x] Seed runner timeout raised to 7,200 s for full-tree runs.
- [x] Authoritative 35B/gpt-oss memory budget: 35B 4-bit **16.30 GiB alone**,
      full ~50+ GiB; gpt-oss ~30+ GiB (`results/hardware_block.txt`).
- [x] t322_provenance: **322 files** (311 existing text-safe + 11 new docs;
      257 .py including 139 tests), 325 tests, full 1,411 gate; exactly 322
      files. 9B-full **650/650**, 12,101 s, 4.17M/135K tokens; 286/322
      model-authored, 36 deterministic fallback markers.
- [x] t240_semantic fixture: 240 files / 239 model steps = 99 typed-error
      source modules + all 139 tracked test files + the artifact schema; 247
      hidden/visible contracts. Before **246 failed / 1 passed**, after **247
      passed**, visible+hidden **494**, split gate **1,411**, exact hash audit.
- [x] t240_semantic live 9B seed 0: **452/494** (226/247 unique,
      **91.5% model-authored**) in **6,439.5 s**, 3,179,562 / 86,081 tokens;
      the 21 remaining failures were duplicate/eager marker nodes from TDD
      retries. One `dedupe_markers` pass (21 files, no logic edits) took it to
      **247/247**, and the split gate reconciled to **1,411 passed, 10
      skipped, 6 xfailed**. This is a resolving 240-file semantic seed.
- [x] t240_semantic 35B seed 0: **494/494**, **zero fallbacks**, only **2**
      duplicate-marker cleanups in 240 files, **4,545.8 s**, 2,203,565 /
      57,804 tokens; full split gate **1,411**. The 35B is both faster and
      cleaner than the 9B at this scale (9B: 6,439.5 s, 21 cleanups).
- [x] t240_semantic Qwen4 IQ2_XXS seed 0: **494/494**, **zero cleanups and
      zero fallbacks**, **5,497.8 s**, 1,937,040 / 75,011 tokens; full split
      gate **1,411**. Efficacy ties the 35B; Qwen4 is fully model-authored
      but ~21% slower. Both are one-seed results.
- [x] t240_semantic_fast Qwen4 profile: compact targets, `ub2048`, no
      plans, skipped plan/index for test steps, exact targeted tests,
      `--cache-ram 0`, async verification. T20 **278.7 s, 90/90**; T3
      **24.5 s, 6/6**; **T240 494/494, 0 cleanups, 0 fallbacks, 0 async
      failures, 2,088.0 s, 722,263/50,442 tokens, 1,411 gate** — **2.63×
      faster** than the 5,497.8 s baseline; model busy **93.6%** of wall.
      Two-worker/2-slot concurrency was tested and rejected: 436.6 s and
      88/90 on T20 vs 278.7 s, 90/90 single-worker; PLE/SSD contention and
      cross-file races.
- [ ] `test_scrape_fetch` Windows port flake (WinError 10013) affects one-run
      gates; passes 34/34 in isolation.
- [x] Full 9B QLoRA: 610 rows, 153 steps, 66.4 min, 13.72 GiB; LoRA GGUF.
- [x] 9B full: T1 5/5, **T3 5/5 (base 3/5)**, T6 5/5, **T8 4/5 (base 3/5)**.
- [x] 9B 7-step probe: no gain; kept as a comparison.
- [x] Open-ended T8 variant created (`t8_open`): 8 per-file requirements,
      **no exact anchors, no fallbacks**, visible tests as TDD feedback.

### 6. End-to-end and report — done for the MVP
- [x] T1/T3/QA evidence; local-provider tests; doctor; full suite.
- [x] `docs/ARCHITECTURE.md`, `docs/plans/MODELS.md`, `docs/plans/RESULTS.md`.
- [x] Model swap: qwen9 14–18 s, qwen35b 27–34 s (idle).
- [x] Router live: patch/qa/test/plan correct; 0.85–3.2 s warm.
- [x] 5-seed distributions on T1/T3; T8 8-file stress test; 4B adapter.
- [x] 7B/9B QLoRA adapters; [ ] SQLite/tree-sitter index; 10-file task.

## Acceptance used
- Single-file patch: **5/5 seeds** for 35B, 9B, and 4B adapter; warm 8.8?23 s.
- Two-file feature: **3/5 seeds** for 35B and 9B; 4B adapter 0/5.
- Eight-file feature: partial; 35B 13?14 of 22?32 contracts, gpt-oss 6/22.
- Repo QA: **12/12** with targeted retrieval + 9B (10.8 s); naive was 7/12.
- Held-out mutation repair: 4B base 81% -> adapter 88% (100 rows).
- No test tampering; tests read-only.
- Local-only: doctor PASS local LLM/embeddings; no cloud keys.
