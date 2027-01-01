# whack-26 target profile

> **Status:** historical target-profile background, not onboarding or current
> operating rules. Start with `docs/ONBOARDING.md`, `AGENTS.md`, and
> `docs/CODE_QUALITY.md`. Any harness/code change follows those standards
> (generic-only core, compatibility/contract preservation, regression tests for
> failures, no new broad exception handlers, green
> `tools/run_cpu_checks.py`/purity/ratchet/task lint; `gpuq` for live
> GPU/model runs).

Measured from the local clone at `research/bench/whack-26` (2026-11-25).

## Scale

| Metric | Value |
|---|---:|
| Files (excluding `.git`) | 322 |
| Python package `whack26/` | 112 files, 43,666 lines |
| Tests `tests/` | 139 files, 32,418 lines |
| Docs | 30 files, 7,600 lines |
| Full suite (README) | 1,506 tests, 1,488 passed, 18 xfail, 638 s |
| Disk free | ~707 GB |

Largest modules:

| File | Lines |
|---|---:|
| `eval/model_search.py` | 2,280 |
| `stats_engine.py` | 1,926 |
| `whack26/store.py` | 1,742 |
| `whack26/hypotheses/agent_loop.py` | 1,438 |
| `eval/field_hierarchy.py` | 1,424 |
| `eval/field_classification.py` | 1,347 |
| `UI_frontEnd.py` | 1,175 |
| `whack26/model_search/fit.py` | 1,164 |
| `whack26/validation/statistical.py` | 1,162 |
| `whack26/cli.py` | 1,119 |
| `whack26/hypotheses/context.py` | 1,062 |
| `whack26/run.py` | 1,044 |
| `whack26/validation/generation.py` | 1,033 |

The test suite is split by markers: `optional`, `ui`, `integration`, `slow`,
`live`. The core suite excludes the PyQt6 UI; UI tests are optional.

## Cloud baseline

The repo was built in **34 commits over 16 h 14 min** (2026-11-07 18:24 →
2026-11-08 10:38 UTC) using the DeepSeek API: 322 files, 115,663 insertions,
1,506 tests. That is the capability bar the local stack is being compared to.
A local 16 GB stack is not expected to reproduce a 76K-line build in 16 hours;
the realistic target is scoped, test-driven tickets with a multi-model router,
then measure how much of the project can be covered per day. The architecture
must compensate with retrieval, narrow roles, hidden tests, and fine-tuning,
not by pretending a 20B local model matches a frontier API model.

## What the repo is

A Python 3.12 research pipeline: dataset profiling → dynamic field hierarchy →
research retrieval → factors → three runnable statistical hypotheses → method
critic → optional model search/scraping/variants/pitfalls → statistical
validation → advisory final judge → JSON/Markdown/HTML artifact. The default
LLM is DeepSeek and embeddings are Gemini/local `model2vec`; mock mode runs
without keys. Core dependencies include pandas 3.1, numpy 2.5, scipy, pydantic,
httpx, scikit-learn, pysindy, pytest, hypothesis, flask.

## Why this is a "large project" for local agents

- No single model can hold 76K lines. Even 32K context covers only a file
  cluster plus tests.
- A change often crosses `whack26/<stage>/`, `schemas/`, `docs/spec/`, and
  `tests/test_<stage>.py`; the agent must find and keep those contracts aligned.
- The suite is long (638 s) and has integration/optional/UI/live markers;
  targeted test selection and mock/offline paths are mandatory.
- The repo has an existing `LLMClient.generate_json` seam. A local provider can
  replace DeepSeek for the product's own critic/hypothesis/judge stages, but it
  must produce schema-valid JSON under a 32K context.

## Task classes to evaluate

1. Single-function bug fix in a pure module (`stats_engine.py` or a pipeline
   helper) with a focused pytest subset.
2. Multi-file bug with a regression test.
3. Small feature/flag across 2–4 files with hidden tests.
4. Test-writing task for an untested edge case.
5. Schema/artifact change with backward compatibility.
6. Refactor with API compatibility.
7. Repo QA/navigation (exact file/function answers).
8. Larger 6–10 file feature with hidden tests and a time budget.

## Local-model constraints

- 16 GB VRAM, 32 GB RAM, 265 GB/s, 40 TFLOPS FP16.
- 32K context is comfortable; 64K possible with q8 KV; 128K+ is not practical.
- Model swap costs 10–30 s and ~12 GB reload; roles must be batched.
- gpt-oss-20b is already measured at 85 tok/s c1 / 58 tok/s at 15K on this box;
  it is the current baseline for repo work.
