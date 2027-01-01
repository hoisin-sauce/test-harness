from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## v18: draft depth 8 failed the task; speed does not outrank correctness

v18 was v16's configuration with one change: `HARNESS_DRAFT_N=8` (the 3-rep
bench measured 133.7 vs 128.4 tok/s, +4.1 %). Result:

    ok False | plan_valid True
    visible 1  1 failed, 509 passed  (test_prefix_invalidation_removes_source_rows)
    hidden  1  1 failed, 509 passed  (test_prefix_invalidation_scope)
    all 3 phase gates 1, final repair 1

Every phase degraded, and the per-call record shows why it is not just bad luck:

| stage | v16 (depth 5) | v18 (depth 8) |
|---|---|---|
| phase1-retry | rejected 1 | rejected 20 |
| phase1-repair1 | applied 1, gate 0 | applied 2, gate 1 |
| phase2-retry | rejected 20 | rejected 20 |
| phase3-repair1 | (none) | prompt_n 718, applied 0, gate 1 |
| final | no repair needed | repair applied, still 1 |

The edit streams are different, which means depth 8 changes the generated
tokens. Speculative decoding verifies greedily and must be exact, so a deeper
draft changing output is either an implementation limit in the MTP path at
depth > 5 or acceptance interacting with the draft window. It is not a
throughput/quality trade that can be accepted.

Action: `HARNESS_DRAFT_N` default reverted to **5**, which has two green runs
(v16, v17). The 4 % is not banked.

A determinism test is queued to settle it directly: the same 96-token greedy
generation at depth 5, depth 8 and no speculation, comparing content hashes
(`mtp-determinism`). If the depth-8 hash equals the no-spec hash, the failure
was model variance and depth 8 can be reconsidered. If it differs, depth 8 is
unsafe and stays off.
"""
p.write_text(s, encoding="utf-8")
print("recorded v18 failure and the depth revert")
