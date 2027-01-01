from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## The proven configuration is now the default

A bare environment (no `HARNESS_*` variables) produces exactly the v16/v17
configuration. Verified by intercepting the server command:

    servers started: 1            (one model for both roles)
    -np                      2
    -c                       40960   (20,480 per slot)
    --slot-prompt-similarity 0.5
    --spec-draft-n-max       8

| knob | default | why |
|---|---|---|
| `HARNESS_PLANNER` | `self` | co-resident 9B costs 53 % decode and added no quality |
| `HARNESS_NP` | `2` | one weight copy, one cached prefix per role |
| `HARNESS_SPS` | `0.5` | stops the planner discarding the executor's 8k prefix |
| `HARNESS_DRAFT_N` | `8` | 133.7 vs 128.4 tok/s in a 3-rep sweep |
| `HARNESS_EXE` | QSA bundle | override to A/B a kernel build |

`HARNESS_PLANNER=model` still selects the two-model design, and
`HARNESS_PLANNER_UNLOAD=1` or `HARNESS_PLANNER_NGL` remain available for it, but
neither is needed for the result.

Iteration cost note: a green run takes ~19 min, of which ~5 min is the two full
suites at the final gate (~148 s each) and the rest is model work plus the
narrow per-phase gates (`tests/test_ls_visible_test_ls3_api.py` and
`tests/test_research_base.py`).
"""
p.write_text(s, encoding="utf-8")
print("recorded default configuration")
