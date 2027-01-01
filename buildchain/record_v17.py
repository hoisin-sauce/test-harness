from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## v17: the green result reproduces, on the kernel-patched bundle

    results/ls3_twoagent_v17.json
    ok True | plan_valid True | planner self | n_parallel 2
    visible 0  1414 passed, 10 skipped, 6 xfailed in 148.26 s
    hidden  0  1417 passed, 10 skipped, 6 xfailed in 147.89 s
    phase gates: 4, all exit 0

v17 ran with `HARNESS_EXE` pointing at `build-hip-moefuse-bundle`, so the same
harness result holds with the rebuilt kernel in place. Two consecutive green
model-driven runs (v16, v17) is the reproducibility evidence for the capability
claim; v16 was the first run where the visible-test contract was actually in the
cached prefix.
"""
p.write_text(s, encoding="utf-8")
print("recorded v17 green")
