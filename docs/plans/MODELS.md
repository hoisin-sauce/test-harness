# Model and quantization matrix (measured on this machine)

> **Status:** historical measured model evidence, not onboarding or current
> operating rules. Start with `docs/ONBOARDING.md`, `AGENTS.md`, and
> `docs/CODE_QUALITY.md`. Any harness/code change follows those standards
> (generic-only core, compatibility preservation, regression tests for
> failures, no new broad exception handlers, green CPU/purity/ratchet/task-lint
> gates; `gpuq` for live GPU/model runs and honest provenance).

Hardware: RX 9060 XT 16 GB, 265 GB/s measured, 40 TFLOPS FP16, 9800X3D,
32 GB RAM, Windows, llama.cpp HIP b12128. All models local; no cloud calls.

## Tested

| Model / quant | Size | c1 tok/s | Prefill 4K/16K | 4K-needle decode | Peak | T1 patch | T3 two-file |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-oss-20b MXFP4 | 11.28 | **85.1** | 2,351/2,490 | 57.8 | 12.04 | 11/11, 49.9 s | not run (tool loop weak) |
| Qwen3.6-35B-A3B UD-IQ2_M | 10.73 | **79.96** | 1,862/2,048 | 58.2 | 11.98 | **11/11, 8.8 s** | **6/6, 224 s** |
| Qwen3.5-9B UD-Q4_K_XL | 5.56 | 44.54 | 1,846/1,782 | 39.6 | 6.79 | 11/11, 14.9 s | 6/6, 254 s |
| Qwen3-4B base Q4_K_M | 2.33 | not benched | — | — | — | 11/11, 8.6 s | 0/6 (full-file loop) |
| **Qwen3-4B patcher LoRA Q4_K_M** | 2.33 | **72.85** | **2,592/2,029** | 23.1 | **5.79** | **11/11, 9.2 s** | 0/6 (degenerate edit) |
| Qwen3.8-27B UD-Q2_K_XL | 9.27 | 5.36* | 560/546 | 22.1 | 10.77 | 11/11, 58.9–146.5 s | not run |
| Bonsai-27B Q1_0 (reference) | 3.54 | 45–47 | 642/594 | — | 8.58 | not tested | not tested |
| Bonsai Q1 q8/128K (reference) | 3.54 | 46.75 | 640/586 | 24.4 @32K | 10.0 | not tested | not tested |

\* Qwen3.8-27B samples were 19.8 / 5.4 / 3.1 tok/s; it fits but is not a viable
coder on this card. gpt-oss T1 used the single-shot patch path; its tool-loop
attempt failed by looping on `list_files`/`search`.

## Serving configs

Common: 32K context, q8 KV, FA on, `--fit off`, `-np 1`, `--jinja`.

| Model | Extra flags | c1 |
|---|---|---:|
| Qwen3.6-35B IQ2 | `-ub 1024 -b 4096` | 79.96 |
| Qwen3.6-35B IQ2 | baseline ub512 | 77.81 |
| Qwen3.6-35B IQ2 | `--spec-type ngram-mod` | 53.88 (acceptance 6–9%) |
| Qwen3.6-35B IQ2 | `--spec-type draft-mtp` | fails: model has no MTP layers |
| Qwen3.6-35B IQ2 | FA auto | 8.78 |
| Qwen3.5-9B | default | 44.54 |
| gpt-oss-20b | default | 85.14 |

## Role mapping

- **Planner / multi-file coder:** Qwen3.6-35B-A3B IQ2. 80 tok/s, 12 GiB;
  T1 5/5, T3 3/5, T6 6-file 5/5, T8 8-file 4/5 (10.6/29 fallbacks).
  **T240 240-file seed 0: 494/494, zero fallbacks, only 2 duplicate-marker
  cleanups in 240 files, 4,545.8 s / 2.20M tokens; full 1,411 gate.** It is
  both faster and cleaner than the 9B at this scale.
- **Inkling 2 Mini (candidate):** 26.4B total / 3.4B active / 5.4B effective,
  looped MoE, 1M context, Apache 2.0. Q3_K_XL 12.7 GiB + q8 KV fits 64K on
  16 GB; Q4_K_M 15.47 GiB does not. **Not runnable on current llama.cpp
  b12128** (no `inkling2`); latest 2026-11-27 supports `inkling2_loop`. AMD
  HIP unverified. Test after a runtime rebuild; potential heavy coder/planner
  upgrade if ≥20 tok/s and task quality hold.
- **Cheap coder / test writer:** Qwen3.5-9B Q4. 45 tok/s, 6.8 GiB. Full 9B
  QLoRA: T1 5/5, **T3 5/5 (base 3/5)**, **T8 4/5 (base 3/5)**, T6 5/5.
  Training 66 min, 13.7 GiB; adapter served as a GGUF LoRA on the base Q4.
  Use `-ub 512 -b 2048` for this model: at 4K context it measured 1,911 tok/s
  prefill / 23.4 tok/s decode vs 1,846 / 21.5 with the 35B's 1024/4096.
  **T240 240-file seed 0:** 226/247 unique contracts model-authored (91.5%)
  in 6,439.5 s, 3.18M/86K tokens; 21 duplicate/eager marker nodes were
  removed by one dedupe pass, then 247/247 and the full **1,411** gate.
- **Independent reviewer / long-context planner:** gpt-oss-20b MXFP4.
  85 tok/s, 32K/64K; T6 5/5; T8 **5/5 with 0.6/29 fallbacks** — the
  low-fallback 8-file executor.
- **Repo QA:** targeted symbol retriever + Qwen3.5-9B. **12/12 in 10.8 s**;
  naive map/retrieval was 7/12. Exact symbols remain index-driven; the model
  selects among candidates.
- **Do not use:** Qwen3.8-27B Q2 as coder (5 tok/s); Bonsai 1-bit as coder
  (agentic/IF quality gap).
- **Resident router:** Qwen3-0.6B LoRA, 68.1% held-out role accuracy, 0.71 s.
- **4B patcher adapter:** held-out mutation repair 81->88%, T1 5/5; T6 5/5 but
  19/21 fallbacks; T8 5/5 but 27.2/29 fallbacks. It is a single-function
  patcher, not an autonomous multi-file executor.
- **7B QLoRA patcher:** Qwen2.5-Coder-7B-Instruct, Q4_K_M 4.36 GiB; T1 5/5,
  **T8 exact 4/5 (base 0/5)**, T6 2/5 (base 3/5), T3 0/5. A larger exact-patch
  specialist; it does not fix the open-ended tool loop.
- **20-file repo sweep:** t20_logging (20 modules, no exact anchors, index
  retrieval + TDD) is **5/5 seeds for 35B and 9B full**, 42/42 tests per seed,
  no fallbacks. 35B 264 s mean; 9B full 378 s mean.
- **21-file behavior task:** t20_errors exact plan is **5/5 for 35B and 9B
  full** (102/102); reference full suite 1,411. Open-ended best is **38/102**
  (35B, errors.py provided); 9B full 16/102.
- **20-file open behavior:** t20_errors_simple (`SOURCE_NAME` +
  `source_error`) is **5/5 for 35B (372 s) and 9B full (625 s)**, 90/90 each,
  with model-authored plans and **no fallbacks**; resolving 35B passes the
  full 1,411 gate.
- **40-file semantic behavior:** t40_errors (`MODULE_ID` + `module_error`) is
  **35B 5/5 (1,049 s mean)** and **9B full 4/5 (1,137 s; seed 4 misses only
  `pitfalls/extract`)**, 106/106 per resolved seed, zero fallbacks; fresh
  resolving seeds pass the full 1,411 gate.
- **Full source tree:** t100_errors is 99 modules / 100 files / 234 contracts.
  After the marker-completion pass, the 5-seed rerun is **35B 5/5** (4 one-line
  completions, 99.2% model-authored) and **9B 5/5** (0 completions, 100%
  model-authored), 234/234 each; fresh seed-4 gates pass **1,411**. The
  40-file matrix remains the zero-completion result (35B 5/5, 9B 4/5).
- **322-file provenance:** t322_provenance spans 257 .py (all 139 tests),
  36 docs, config and schema, 322 files / 325 contracts. 9B-full resolved
  **650/650** and the full 1,411 gate in 3.36 h; **286/322 markers were
  model-authored, 36 deterministic (11.2%)**. The 35B was not re-run at this
  scale.

## Qwen4 and next quant candidates (2026-12)

Qwen4-35B-A3B is now measured on this machine. The 2-bit build fits and runs;
the advertised 3-bit build does not fit the 16 GB card.

| Candidate | Weights / PLE | Fit on 16 GB | Measured / why |
|---|---:|---|---|
| **Qwen4-35B-A3B UD-IQ2_XXS** | 11.06 / 10.73 GiB | **yes**, PLE offloaded | **73.9 tok/s** real code, 119.5 tok/s repetitive, MTP 1.24-1.28×; T1 11/11, T3 6/6; **T240 494/494, 0 cleanups in 2,088 s with async fast profile** (2.63× vs 5,498 s; 93.6% model-busy); 1,411 gate |
| Qwen4-35B-A3B UD-IQ3_XXS | 16.03 / 10.73 GiB | **no** (weights alone > 15.9) | Strata/expert offload only; published RX 9060 XT 4.5-bpw result 61 tok/s at 64K |
| Qwen3.6-35B-A3B UD-IQ3_XXS | ~12.3 GB | ~13.6 GiB | one quant step above IQ2_M; queued for speed/quality A/B |
| Qwen3.8-27B UD-Q3_K_XL | 12.24 GiB | ~13.3 GiB | higher quality than Q2 (5.36 tok/s) but likely still too slow for coder |
| Devstral Small 2 24B Q3_K_M | 10.69 GiB | ~13.4 GiB | agentic-coding specialist; 32K only, untested |
| Gemma 4 12B QAT Q4_0 | 6.50 GiB | ~7.3 GiB | long-context auxiliary; coding below 27B/35B class |

The 3-bit Qwen4 route needs Strata or another expert-streaming engine; the
100-120 tok/s claim is a high-MTP-acceptance ceiling, not realistic code speed
on the RX 9060 XT. The 2-bit Qwen4 **resolved the 240-file task 494/494 with
zero cleanups**, versus the 35B's 494/494 with 2 cleanups, but took 5,498 s
versus 4,546 s. It is a clean-authoring quality upgrade at ~21% wall-time
cost; the 35B remains the throughput choice. Both are one-seed results.

## Checked but not downloaded / not recommended

| Candidate | Fit on 16 GB | Why skip |
|---|---|---|
| Qwen3.8-27B UD-IQ3_XXS (10.9 GB) | 32K q8 only | Q2_K_XL already measures **5.36 tok/s**; IQ3 is slower, reviewer-only |
| Qwen3.6-35B Q2_K_XL (12.3 GB) | 32K q8, tight | IQ2_M already passes T1/T3; Q2 is an optional quality A/B |
| Qwen3-Coder-30B-A3B Q2 (11.8 GB) | 32K only | 96 KiB/token KV; superseded by Qwen3.6 agentic |
| GLM-4.7-Flash Q2 (11.9 GB) | 32K q8 only | 53 KiB/token KV; tool use strong but Q2-only |
| Qwen2.5-Coder-14B Q4 (8.4 GiB) | 32K q8 | measured **25.9 tok/s**, slower than the 9B Q4 (44.5); not the best fast tier |
| Qwen3-Coder-30B-A3B Q4 (17.3 GiB) | hybrid only | `--n-cpu-moe` 24/12 measured **0.58/1.10 tok/s**; unusable in build 12128 |
| Inkling 2 Mini Q3_K_XL (12.7 GiB) | 64K q8 | 26.4B/3.4B-active looped MoE; current llama.cpp b12128 lacks `inkling2`; latest (2026-11-27) supports it; AMD HIP unverified |
| Qwen2.5-Coder-7B Q4 (4.7 GB) | 32K | legacy; 9B Qwen3.5 is stronger |
| Codestral 22B Q3 (10.8 GB) | 8K only | 3.7 GiB KV at 16K; legacy |
| DeepSeek-Coder-V2-Lite Q4 (9.65 GB) | 8K/q8 | 15.4 GiB at 16K in practice |
| Gemma 4 31B IQ3 (11.8 GB) | 32K q8 | slower, behind Qwen3.8 at coding |
| Nemotron 3 Nano 30B-A3B (18 GB) | no | exceeds 16 GB |

## Fine-tuned specialist: 4B patcher LoRA

- Base: Qwen3-4B-Instruct-2507, bf16, LoRA r16/alpha32 all-linear, 33.03M
  trainable (0.81%), max_len 1536, batch 1, grad-accum 8.
- Data: 1,192 verified mutation repairs (971 train / 221 held-out, 394 tasks);
  kept only rows where the mutant fails its tests and the canonical answer passes.
- Training: **121 optimizer steps, 1,025 s (17 min), final loss 0.0092,
  11.35 GiB peak** on the 16 GB card.
- Held-out execution accuracy (100 rows, greedy, deployed Q4_K_M GGUF):
  **base 81.0% → adapter 88.0%** (+7 points; paired 15 adapter-only vs 8
  base-only wins, McNemar exact p=0.21). Mean row latency 6.94 s → 6.57 s;
  output tokens 22,694 → 19,759.
- Serving: c1 **72.85 tok/s**, prefill 2,592/2,029 tok/s at 4K/16K,
  4K-needle decode 23.1 tok/s, peak **5.79 GiB**.
- Scope: strong single-function patcher (T1 11/11). It does **not** replace the
  35B for multi-file tool work: T3 0/6, and it produced a degenerate
  `RESEARCH_TOP_K = 10^…` edit instead of a bounded change.

## Fine-tuning feasibility

| Role/model | Method | VRAM | Time | Status |
|---|---|---|---:|---|
| Router Qwen3-0.6B | LoRA r8 all-linear | ~3 GB | 120 s | **done**, 0→68.1% |
| Patcher Qwen3-4B | bf16 LoRA r16 (no bnb) | 10.4-11.4 GB | 17 min | **done**, held-out 81->88% |
| Patcher Qwen2.5-Coder-7B | 4-bit NF4 QLoRA r16 | **11.35 GB** | **55 min** | **done**, T1 5/5; T8 0/5 → 4/5 |
| 9B | 4-bit QLoRA | 13.7 GB | **66 min** | **full done**: T3 3/5→5/5, T8 3/5→4/5, T6 5/5, T1 5/5 |
| gpt-oss-20b | QLoRA | 13–15 GB | 15–30 h | not stable on gfx1200 |
| Qwen3.6-35B | any | 19–22+ GB | — | not feasible |

**Hardware block for 35B / gpt-oss weight tuning (measured/known):**
- **Qwen3.6-35B-A3B:** 4-bit weights are **16.30 GiB alone**, before bf16
  embeddings, LoRA state or activations; the measured 9B activation basis
  scaled to 35B gives 50+ GiB total. There is no QLoRA configuration that
  fits; it stays inference-tuned (quant/context/prompts).
- **gpt-oss-20b:** 4-bit weights 9.78 GiB + embeddings 1.08 + scaled
  activations ~18.4 = **30+ GiB**, and the Unsloth/gfx1200 fused kernels are
  unstable on this Windows ROCm stack. Not a reliable training target.
- The practical weight-tuning ceiling is **9B** (full QLoRA, 13.72 GiB peak,
  66 min); 7B (11.35 GiB) and 4B (11.35 GiB) are comfortable.
- Calculation: `finetune/memory_budget.py`; output `results/hardware_block.txt`.

## Sources

- [gpt-oss model card](https://openai.com/index/gpt-oss-model-card/)
- [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- [Unsloth Qwen3.6 GGUFs](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)
- [llama.cpp speculative docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
