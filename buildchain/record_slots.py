from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\docs\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Slot routing: the planner was evicting the executor's cached prefix (v14)

With `HARNESS_PLANNER=self HARNESS_NP=2` the server runs one Qwen4 copy with two
slots, which is the right shape (see docs/plans/DECODE_LEVERS.md: co-resident 9B costs 53 %
of decode). But the server's slot scheduler is similarity based and its default
threshold is 0.1:

    {"-sps", "--slot-prompt-similarity"}, "SIMILARITY",  // default 0.1

Measured in v14's executor log:

    select: id 1 | f_sim_best = 0.101 (> 0.100 thold), f_keep = 0.074
    prompt processing, n_tokens = 6939, 13.39 s / 518 tokens per second

A ~150-token planner prompt scored exactly 10.1 % similarity against the
executor's 7.1k-token slot, won the slot, and discarded 93 % of the cached
prefix. The next executor call had to re-prefill 6,939 tokens (13.4 s).

Executor calls themselves measure 0.94-1.00 similarity, so the roles separate
cleanly at 0.5. `start()` now passes `--slot-prompt-similarity 0.5` whenever
`npar > 1` (`HARNESS_SPS` overrides). This is worth ~30-60 s per run and, more
importantly, it makes the cached-context claim true again for the executor.

## Executor prompt: the visible tests are the contract

`pack_list()` puts the task's visible tests in the cached prefix, but the model
still wrote `invalidate` against the hashed `cache_key` instead of the `source`
column in v14's first act. `EXECUTOR_SYS` now states that the visible tests are
the acceptance contract and that the edit must satisfy the exact columns and
method names they assert on, which is generic to every task in the family.
"""
p.write_text(s, encoding="utf-8")
print("recorded slot routing + contract prompt findings")
