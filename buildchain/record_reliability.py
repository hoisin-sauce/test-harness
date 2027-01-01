from pathlib import Path

p = Path(r"Z:\ivy-harness\research\bench\whack-arch\buildchain\plans\LONG_SCOPE_PLANNING.md")
s = p.read_text(encoding="utf-8")
s += """

## Harness reliability: two blocking bugs found by watching a stuck run

v14 sat for 10+ minutes at 0.3 s of CPU with no child processes and no server.
Both plausible hangs are now removed:

1. **Pipes instead of files.** `run_pytest` and `run_phase_gate` used
   `subprocess.run(..., capture_output=True)`. If a grandchild inherits the pipe
   and outlives the direct child, `subprocess.run` waits for EOF on that pipe
   and the 900 s timeout never applies (the child already exited). Both now
   redirect stdout to a file (`.gate-phase.log`, `.gate-final.log`) and read the
   tail back, so there is no pipe to hold open.
2. **Print before write.** The result JSON was `print()`ed and only then written
   with `--out`. A blocked stdout therefore lost the whole run. The file is now
   written first.

Also hardened: `failing_test_source` now fails closed. It previously allowed any
file when the allowlist was empty, which would have quoted a hidden test if a
gate ran before `main()` populated `VISIBLE_TESTS`. Verified:

    empty allowlist -> ''
    hidden test     -> ''
    visible test    -> 966 bytes

v14 was cancelled inside its repair pass after the hang, so it has no result;
v15 runs the same configuration with these fixes.
"""
p.write_text(s, encoding="utf-8")
print("recorded harness reliability fixes")
