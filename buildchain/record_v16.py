from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## v16: first model-driven run with both gates green (2026-12-14)

    results/ls3_twoagent_v16.json
    ok True | plan_valid True | planner self | n_parallel 2

| gate | exit | result |
|---|---:|---|
| visible | 0 | 1414 passed, 10 skipped, 6 xfailed in 147.98 s |
| hidden | 0 | 1417 passed, 10 skipped, 6 xfailed in 148.75 s |

No final repair pass was needed: both gates were green on the first post-phase
run. Configuration: `HARNESS_PLANNER=self HARNESS_NP=2`, one Qwen4 copy with
`--slot-prompt-similarity 0.5`, MTP-5, q8 KV, 9B planner not loaded at all.

### The model's own plan (validated, 4 phases, 3 executed)

| phase | goal | phase gate | edits |
|---|---|---:|---|
| 1 | Add schema namespace to ResearchCache constructor | 0 (after 1 repair) | 4 applied, 2 rejected |
| 2 | Apply schema in get/put and add TTL expiry | 0 | 1 applied, 6 rejected |
| 3 | Add invalidate(prefix=None) method | 0 | 1 applied, 0 rejected |
| 4 | Wire pipeline to pass schema version | (not run, `--max-phases 3`) | - |

### Cached-context evidence (prompt_n per call)

| phase | survey | retry | repair | act |
|---|---:|---:|---:|---:|
| 1 | 7812 | 65 | 233 | 300 |
| 2 | 8024 | 95 | - | 345 |
| 3 | 8137 | - | - | 331 |

One full prefill per phase (~8.0-8.1k tokens, which now includes the visible
test), then 65-345 tokens per call. That is the cached full context working as
designed, with each phase re-snapshotting after its own edits.

### What actually made it pass

1. The visible test is in the cached prefix (contract: "invalidate(prefix) must
    match the stored source").
2. Phase 1's per-phase gate failed and the repair turn quoted the failing
    visible test's source; that repair applied the fix (gate 0 afterwards).
3. `--slot-prompt-similarity 0.5` keeps the planner out of the executor's slot,
    so the ~8k prefix is not discarded between roles.
4. `HARNESS_PLANNER=self` removed the 9B (co-residency costs 53 % decode), so
    the run finishes in minutes: ~86-97 tok/s instead of 45.

Per-phase gates from the runner: 4 recorded, all exit 0.
"""
p.write_text(s, encoding="utf-8")
print("recorded v16 green result with per-phase gates and prompt_n")
