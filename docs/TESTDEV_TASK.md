# Test-development task (cache-optimised, realistic)

> **Onboarding/rules:** start with `docs/ONBOARDING.md` (quickstart), `AGENTS.md` and `docs/CODE_QUALITY.md` (canonical rules); use `docs/TASK_RUN_CLI.md` for task/kernel/restore runs. This page is a subsystem/research/evidence note, not the canonical onboarding or operating rules.

> **Engineering standard:** task/benchmark data stays under task/benchmark
> artifacts; any shared harness code touched while supporting this experiment
> must follow `AGENTS.md` / `docs/CODE_QUALITY.md` (generic-only core, compatibility
> contracts preserved, regression tests for failures, no new broad exception
> handlers, green `tools/run_cpu_checks.py` + purity/ratchet/task lint; `gpuq`
> for live GPU/model runs).

Goal: a *real* dev task whose workload is dominated by a stable context can
benefit. The 20-file patch loop cannot: it is decode-heavy (7,457 output tokens
vs 64 s of prefill), so 17% prefill reuse is ~7% of model time and the cache
overhead eats it. Writing a test suite for an existing module is the opposite
shape — many short outputs against one large, unchanging context.

## Task

Add focused pytest tests to `whack26/research/pipeline.py` for the helpers that
currently have thin or no coverage. This is ordinary work a developer does, and
every step is verifiable.

| Target symbol | Kind |
|---|---|
| `_dedupe_queries` | pure helper |
| `_valid_query` | validation |
| `_short_query` | string helper |
| `_fallback_queries` | builder |
| `_parse_queries` | parser (malformed input paths) |
| `_meets_constraints` | policy check |
| `_query_cache_key` | hashing/stability |
| `generate_queries` | public, async |
| `_build_adapters`, `build_adapters` | wiring |

12 steps, one symbol per step, 1–3 tests each.

## Why this exercises the cache

The stable prefix is everything except the target name:

```
[system: project conventions]
[pipeline.py source]            ~5.0K tok
[base.py source]                ~3.4K tok
[normalize.py source]           ~3.6K tok
[tests/conftest.py]             ~1.5K tok
[2 example tests + style rules] ~1.5K tok
                                 ≈ 15K tok
[TARGET SYMBOL: _short_query]   ~20 tok   <- the only variable part
```

15K stable against ~20 tokens of delta. Without caching every step re-prefills
15K; with caching only the first call does.

## Expected numbers (from measured rates)

| | No cache | Cached |
|---|---:|---:|
| Prefill tokens processed | 12 × 15K = 180K | 15K + 11 × ~50 = ~15.6K |
| Prefill time @1,250 tok/s | ~144 s | ~12.5 s |
| Decode (12 × ~300 tok @ ~103 tok/s) | ~35 s | ~35 s |
| **Model total** | **~179 s** | **~48 s** |
| Speedup | — | **~3.7×** |

Also worth measuring: per-step `prompt eval` tokens, which should collapse from
~15,000 to <100 after the first call. That is the direct evidence the cache is
doing its job, independent of wall time.

## Protocol

1. Server: `-c 32768 -ctk f16 -ctv f16 -ub 256 -b 512 --cache-ram 4096`,
   MTP depth 3, single slot. (f16 because the prefix is >30K chars and q8 KV
   costs ~2.4× prefill at that length; `-b 512` because decode is +14% at 29K.)
2. One `/completion` per symbol with `cache_prompt=true`, `max_tokens=350`,
   temperature 0.2. Same preamble bytes for every call; only the target line
   changes.
3. Append the returned test functions to `tests/test_generated_pipeline.py`,
   then run `pytest -q tests/test_generated_pipeline.py`.
4. On failure: one retry with the failure text appended **after** the target
   line (prefix still cached).

## Verification (this is what makes it a real task)

Every claim must be testable, not just "tests pass":

1. **Pass**: the generated file passes pytest.
2. **Non-vacuous**: for each generated test, monkeypatch the target symbol to
   raise `AssertionError` and re-run; at least one test must fail. A test that
   still passes is vacuous and is counted as a failure. This is the metric that
   stops the model writing `assert True`.
3. **Targeted**: the file references each symbol it was asked for.
4. **Non-invasive**: `git diff` shows changes only under `tests/`.
5. **Coverage delta**: `pytest --cov=whack26.research.pipeline` before/after,
   reported per symbol.

## Metrics recorded per step

`prompt_n` (processed), `wall_s`, tests added, pytest result, vacuous count,
retries. Aggregate: pass@1, vacuous rate, wall, tokens, and the ratio
`processed_tokens / prompt_tokens` (should fall to ~0.01 after step 1).

## Implementation sketch

- `agent/tasks/tdev_pipeline/task.json`: module list, target symbols, prefix
  file list, caps.
- `tools/testdev_agent.py`: builds the prefix once, loops symbols, calls
  `/completion` with `cache_prompt`, appends tests, runs pytest, does the
  monkeypatch validity pass, writes a JSON row per step.
- Reuses `qwen4_task.py`-style server management; no changes to the patching
  harness.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Model writes trivial/duplicate tests | mutation check (2) counts them as failures |
| Tests reach into implementation details and break on refactor | allow private helpers (they are the target here); note it in the report |
| Prefix too large for 32K ctx with f16 | 15K prefix + 4K working set is comfortable |
| Retry loop invalidates the prefix | failure text appended **last**, prefix unchanged |
| Cache appears to work but wall doesn't move | report `prompt_n` per step, not just wall |

## What it would prove

If per-step `prompt_n` collapses and wall lands near ~50 s for 12 verified test
steps, then the caching restructure has a real, repeatable use — and the
planner/skill-tree designs gain an evidence-backed cost model. If it does not,
the conclusion is that caching only pays when the prefix dwarfs the output,
which is exactly the planner case and not the patch loop — a boundary worth
knowing either way.
