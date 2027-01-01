from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\DECODE_LEVERS.md")
s = p.read_text(encoding="utf-8")
s += """

## Harness-context expert slope: k=4 wins (2026-12-14)

7K prompt, 512-token generations, MTP-5, q8 KV, `--override-kv
qwen4exp.expert_used_count`, 2 reps:

| experts (k) | prefill tok/s | decode tok/s | wall s |
|---:|---:|---:|---:|
| 8 | 1021.2 | 126.9 | 10.8 |
| **4** | **1254.8** | **139.5** | **9.1** |
| 2 | 1359.5 | 125.8 | 9.2 |

At the harness's context (unlike the earlier 99K measurement, which q8 KV
swamped) the expert path is **not** flat: k=4 is +10 % decode over k=8 and
+13 % prefill. k=2 is *slower* than k=4, so the non-monotonicity is draft
acceptance, not expert cost - fewer experts change the output distribution and
therefore the MTP accept rate.

Consequence: per-expert cost is real at this context, so a fused/persistent
expert kernel has a genuine target of up to ~10 %, and top-k 4 is a cheaper way
to the same 10 % **if** quality holds (it halves expert capacity, so it is a
model-quality trade, not a free win).

## v13: visible and hidden still fail on the same two tests

| gate | result |
|---|---|
| plan_valid | true (model-driven, 9B planner) |
| final visible | exit 1 - `test_prefix_invalidation_removes_source_rows` |
| final hidden | exit 1 - `test_prefix_invalidation_scope` |
| phase 1 | `test_cache_api`: "ResearchCache.invalidate missing" |

Root cause: the task's **visible test file was never in the cached prefix**
(`required_files` lists only `cache.py` and `pipeline.py`), so the executor never
saw the contract line `invalidate(prefix) must match the stored source`. It wrote
an `invalidate` from the method name alone and got the semantics wrong, phase
after phase.

Fixes applied:

1. `pack_list()` now appends the task's visible tests to the cached prefix
   (+~900 tokens, once per phase; `prompt_n` 7,136 -> ~8,000 on the first call,
   every later call still ~200-450).
2. the per-phase repair hint now quotes the failing visible test's source, with
   an allowlist (`VISIBLE_TESTS`) so hidden tests can never leak;
3. `repair_once` now starts the server with MTP (it ran at 58.3 tok/s instead of
   ~128 because `mtp` was never passed).

## Residency, measured with the planner co-resident

`harness-residency.json`, 7K prompt, 512 tokens, MTP-5, q8, 2 reps:

| arm | decode tok/s |
|---|---:|
| executor alone, depth 5 | 128.1 |

(remaining arms recorded as they land.)
"""
p.write_text(s, encoding="utf-8")
print("recorded k-slope + v13 root cause")
