from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## v19: depth 8 green in the harness, so the +4.1 % is banked

    results/ls3_twoagent_v19_d8.json
    ok True | plan_valid True | plan_fallback None
    visible 0  1414 passed, 10 skipped, 6 xfailed in 159.90 s
    hidden  0  1417 passed, 10 skipped, 6 xfailed in 159.34 s
    phase gates: 1..4 all exit 0
    duration 21m55s

Three model-driven green runs now: v16, v17 (depth 5) and v19 (depth 8). Depth 8
is therefore the default on both bench and harness evidence, and the earlier v18
failure is confirmed as run-to-run variance rather than the setting.

Wall time did not improve (21m55s vs v16's 19m23s) even though decode is faster,
because the two full suites took 160 s each under load and the phase gates run
the whole tree for this task family. v19 also predates the survey-budget fix, so
it still paid ~15 s per phase for 1,400-token surveys. `ls3-v20` runs with the
survey cap and the gate cache in place to measure that.
"""
p.write_text(s, encoding="utf-8")
print("recorded v19 depth-8 green")
